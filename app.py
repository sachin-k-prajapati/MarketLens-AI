"""Public read-only MarketLens interface."""

from datetime import timedelta
from functools import lru_cache
import json
import logging
import os
import time

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from jobs import IST, read_bars
from market import STOCKS, indicators, risk, HORIZONS
from predictor import MODELS, metrics
from research import answer
from store import now, sql, transaction, quota

from scheduler import scheduler

app = Flask(__name__)
app.register_blueprint(scheduler)
app.config.update(MAX_CONTENT_LENGTH=2048, DEBUG=False)
if os.getenv("PRODUCTION") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
logging.basicConfig(level=logging.INFO)
RANGES = (21, 63, 126, 252, 504)


@app.after_request
def secure(response):
    response.headers.update(
        {
            "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'",
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
        }
    )
    if request.is_secure:
        response.headers["Strict-Transport-Security"] = "max-age=31536000"
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.errorhandler(HTTPException)
def http_error(error):
    return jsonify(error=error.name), error.code


@app.errorhandler(Exception)
def failure(error):
    app.logger.error("Request failed: %s", type(error).__name__)
    return jsonify(error="Service temporarily unavailable. Please retry."), 503


@app.get("/")
def home():
    return render_template("index.html", stocks=STOCKS, models=MODELS, ranges=RANGES)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    with transaction() as db:
        count = sql(
            db, "SELECT COUNT(DISTINCT symbol) AS n FROM evaluations"
        ).fetchone()["n"]
    return {"ready": count == len(STOCKS), "stocks": count}, 200 if count == len(
        STOCKS
    ) else 503


@app.get("/api/stocks")
def stocks():
    return {"stocks": STOCKS, "models": MODELS, "horizons": HORIZONS, "ranges": RANGES}


@lru_cache(maxsize=24)
def snapshot(symbol, minute):
    with transaction() as db:
        bars = read_bars(db, symbol)
        refresh = sql(
            db,
            """SELECT r.refreshed,s.source FROM refreshes r JOIN stocks s
            ON r.symbol=s.symbol WHERE r.symbol=? ORDER BY refreshed DESC LIMIT 1""",
            symbol,
        ).fetchone()
        runs = sql(
            db,
            """SELECT e.version,e.cutoff,e.generated,e.results,m.horizon,m.metadata
            FROM evaluations e JOIN model_versions m ON m.version=e.version WHERE e.symbol=?
            ORDER BY e.generated DESC LIMIT 2""",
            symbol,
        ).fetchall()
        log = [
            dict(r)
            for r in sql(
                db,
                """SELECT * FROM forecasts WHERE symbol=?
            ORDER BY target DESC, model LIMIT 2000""",
                symbol,
            )
        ]
    if not refresh or len(runs) != 2 or len(bars) < 252:
        raise RuntimeError("Data not ready")
    frame = indicators(bars)
    rows = frame.tail(max(RANGES)).round(4).reset_index(names="session")
    rows["session"] = rows.session.dt.strftime("%Y-%m-%d")
    rows = rows.to_dict("records")
    local = now().astimezone(IST)
    expected = local.date() - timedelta(days=local.hour < 17)
    while expected.weekday() >= 5:
        expected -= timedelta(days=1)
    latest = rows[-1]
    source = refresh["source"]
    info = dict(
        symbol=symbol,
        name=STOCKS[symbol],
        source=source,
        basis="Synthetic INR"
        if source.startswith("Synthetic")
        else "Adjusted OHLC · reported volume",
        refresh=str(refresh["refreshed"]),
        latest=latest,
        stale=latest["session"] < str(expected),
    )
    models = {}
    for run in runs:
        models[run["horizon"]] = [
            dict(
                value,
                name=name,
                version=run["version"],
                generated=str(run["generated"]),
                metadata=json.loads(run["metadata"]),
            )
            for name, value in json.loads(run["results"]).items()
        ]
    for row in log:
        for key in ("generated", "resolved", "cutoff", "target"):
            if row[key] is not None:
                row[key] = str(row[key])
        for key in ("point", "origin", "low", "high", "actual", "error"):
            if row[key] is not None:
                row[key] = float(row[key])
    return info, rows, frame.Close, models, log


def parameters(args):
    symbol = args.get("symbol", "RELIANCE")
    other = args.get("other", "TCS" if symbol != "TCS" else "RELIANCE")
    model = args.get("model", "Ridge")
    days, horizon = args.get("days", "126"), args.get("horizon", "1")
    if not all(isinstance(value, str) for value in (symbol, other, model)):
        raise ValueError("Invalid settings")
    if (
        symbol not in STOCKS
        or other not in STOCKS
        or other == symbol
        or model not in MODELS
        or str(days) not in map(str, RANGES)
        or str(horizon) not in map(str, HORIZONS)
    ):
        raise ValueError("Invalid settings")
    return symbol, other, model, int(days), int(horizon)


def dashboard(args):
    symbol, other, model, days, horizon = parameters(args)
    minute = int(time.time() // 60)
    stock, rows, close, by_horizon, log = snapshot(symbol, minute)
    peer, peer_rows, peer_close, _, _ = snapshot(other, minute)
    common = close.index.intersection(peer_close.index)[-days:]
    if len(common) < 2:
        raise RuntimeError("Insufficient common sessions")
    stock = dict(stock, risk=risk(close.loc[common]), rows=rows[-days:])
    peer = dict(peer, risk=risk(peer_close.loc[common]), rows=peer_rows[-days:])
    ledger = [r for r in log if r["horizon"] == horizon]
    models = [dict(item) for item in by_horizon[horizon]]
    selected = next(item for item in models if item["name"] == model)
    for item in models:
        group = [
            r
            for r in ledger
            if r["model"] == item["name"] and r["version"] == item["version"]
        ]
        item["issued"] = metrics(
            [r for r in reversed(group) if r["actual"] is not None]
        )
        item["pending"] = sum(r["actual"] is None for r in group)
    return dict(
        stock=stock,
        other=peer,
        models=models,
        model=selected,
        days=days,
        horizon=horizon,
        ledger=ledger[:100],
    )


@app.get("/api/dashboard")
def data():
    try:
        return jsonify(dashboard(request.args))
    except ValueError:
        return jsonify(error="Choose supported symbols, model, horizon and range."), 400


@app.post("/api/research")
def research():
    if request.headers.get("Sec-Fetch-Site") == "cross-site":
        return jsonify(error="Cross-site request rejected"), 403
    body = request.get_json()
    question = body.get("question") if isinstance(body, dict) else None
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
        return jsonify(error="Question must be 1–400 characters."), 400
    if not quota("research:" + request.remote_addr, 60, 6):
        return jsonify(error="Please wait a minute before trying again."), 429
    try:
        context = dashboard(body)
    except (ValueError, TypeError):
        return jsonify(error="Invalid selection."), 400
    return jsonify(answer(question.strip(), context))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
