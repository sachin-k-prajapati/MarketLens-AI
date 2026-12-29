"""Public read-only MarketLens interface."""

from archive import SOURCE, END
from providers import DelayedNSE, eligible, private_provider, Upstox
from functools import lru_cache
import json
import logging
import os
import time

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix

from jobs import read_bars
from market import STOCKS, indicators, risk, HORIZONS, NSECalendar
from predictor import MODELS, load_artifacts
from research import answer
from store import now, sql, transaction, quota, personal

app = Flask(__name__)
if not personal():
    from scheduler import scheduler

    app.register_blueprint(scheduler)
app.config.update(MAX_CONTENT_LENGTH=2048, DEBUG=False)
if os.getenv("PRODUCTION") == "1":
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
logging.basicConfig(level=logging.INFO)
RANGES = (21, 63, 126, 252, 504)


@app.after_request
def secure(response):
    if request.path.startswith("/internal/refresh/") and response.status_code == 200:
        snapshot.cache_clear()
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
    return render_template(
        "index.html", stocks=STOCKS, models=MODELS, ranges=RANGES, private=personal()
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    with transaction() as db:
        query = (
            "SELECT COUNT(*) AS n FROM private_feed"
            if personal()
            else "SELECT COUNT(DISTINCT symbol) AS n FROM evaluations"
        )
        count = sql(db, query).fetchone()["n"]
    return {"ready": count == len(STOCKS), "stocks": count}, 200 if count == len(
        STOCKS
    ) else 503


@app.get("/api/stocks")
def stocks():
    return {
        "stocks": STOCKS,
        "models": ["Original Bi-LSTM"] if personal() else MODELS,
        "horizons": [1] if personal() else HORIZONS,
        "ranges": RANGES,
    }


@lru_cache(maxsize=1)
def versions():
    return tuple(artifact["version"] for artifact in load_artifacts().values())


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
            FROM evaluations e JOIN model_versions m ON m.version=e.version WHERE e.symbol=? AND e.version IN (?,?) AND e.cutoff=?""",
            symbol,
            *versions(),
            str(bars.index[-1].date()) if not bars.empty else END,
        ).fetchall()
    if (
        not refresh
        or len(runs) != 2
        or len(bars) < 252
        or {r["horizon"] for r in runs} != set(HORIZONS)
        or any(str(r["cutoff"]) != str(bars.index[-1].date()) for r in runs)
        or refresh["source"] != SOURCE
        or bars.index[-1].date() > eligible(now())
    ):
        raise RuntimeError("Data not ready")
    frame = indicators(bars)
    rows = frame.tail(max(RANGES)).round(4).reset_index(names="session")
    rows["session"] = rows.session.dt.strftime("%Y-%m-%d")
    rows = rows.to_dict("records")
    latest = rows[-1]
    source = SOURCE if latest["session"] == END else DelayedNSE.name
    expected = eligible(now())
    sessions = NSECalendar().days
    missing = sessions[(sessions > END) & (sessions <= str(expected))].difference(
        bars.index
    )
    info = dict(
        symbol=symbol,
        name=STOCKS[symbol],
        source=source,
        basis="Historical daily OHLC · INR",
        refresh=str(refresh["refreshed"]),
        latest=latest,
        stale=latest["session"] < str(expected),
        eligible=str(expected),
        missing=missing.strftime("%Y-%m-%d").tolist(),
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
    return info, rows, frame.Close, models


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


def private_snapshot(symbol, days):
    provider = private_provider()
    with transaction() as db:
        info = sql(
            db,
            """SELECT p.*,s.source FROM private_feed p JOIN stocks s
            ON p.symbol=s.symbol WHERE p.symbol=?""",
            symbol,
        ).fetchone()
        if info is None or info["source"] != provider.name:
            raise RuntimeError("No verified history")
        bars = read_bars(db, symbol).loc[info["first_session"] :]
    meta = json.loads(info["metadata"])
    if (
        meta["ticker"] != symbol + ".NS"
        or meta["currency"] != "INR"
        or meta["exchange"] != "NSE"
    ):
        raise RuntimeError("Invalid instrument")
    latest = bars.index[-1].date()
    stamp = now()
    expected = provider.latest_completed(stamp)
    missing = provider.sessions(bars.index[0].date(), expected).difference(bars.index)
    stale = latest < expected
    rows = indicators(bars).tail(days).round(4).reset_index(names="session")
    rows["session"] = rows.session.dt.strftime("%Y-%m-%d")
    rows = rows.astype(object).where(rows.notna(), None)
    rows = rows.to_dict("records")
    stock = dict(
        symbol=symbol,
        source=provider.name,
        basis=provider.basis,
        refresh=info["refreshed"],
        latest=rows[-1],
        stale=stale,
        rows=rows,
        name=meta["name"],
        market_time=meta["market_time"],
        missing=missing.strftime("%Y-%m-%d").tolist(),
        risk=risk(bars.Close.tail(days)),
    )
    return stock, bars, provider, stamp


@lru_cache(maxsize=8)
def private_replay(symbol, refresh, stale, minute):
    from legacy import replay

    stock, bars, calendar, stamp = private_snapshot(symbol, max(RANGES))
    if stock["refresh"] != refresh or stock["stale"] != stale:
        raise RuntimeError("Data changed during inference")
    if isinstance(calendar, Upstox):
        return dict(
            forecast=None,
            history=[],
            reason="Upstox price adjustments have not been validated against the private model scalers.",
        )
    return replay(symbol, bars, calendar, stamp, stale)


def private_dashboard(args):
    symbol = args.get("symbol", "RELIANCE")
    days = str(args.get("days", "126"))
    if (
        symbol not in STOCKS
        or days not in map(str, RANGES)
        or "other" in args
        or str(args.get("horizon", 1)) != "1"
        or args.get("model", "Original Bi-LSTM") != "Original Bi-LSTM"
    ):
        raise ValueError("Invalid selection")
    stock, _, _, stamp = private_snapshot(symbol, int(days))
    try:
        model = private_replay(
            symbol, stock["refresh"], stock["stale"], int(stamp.timestamp() // 60)
        )
    except Exception as exc:
        app.logger.warning("Legacy inference unavailable: %s", type(exc).__name__)
        model = {
            "forecast": None,
            "history": [],
            "reason": "Original model or preprocessing unavailable.",
        }
    return dict(
        stock=stock, model=model, days=len(stock["rows"]), horizon=1, private=True
    )


def dashboard(args):
    if personal():
        return private_dashboard(args)
    symbol, other, model, days, horizon = parameters(args)
    minute = int(time.time() // 60)
    stock, rows, close, by_horizon = snapshot(symbol, minute)
    peer, peer_rows, peer_close, _ = snapshot(other, minute)
    common = close.index.intersection(peer_close.index)[-days:]
    if len(common) < 2:
        raise RuntimeError("Insufficient common sessions")
    stock = dict(stock, risk=risk(close.tail(days)), rows=rows[-days:])
    peer = dict(peer, risk=risk(peer_close.tail(days)), rows=peer_rows[-days:])
    common = close.tail(days).index.intersection(peer_close.tail(days).index)
    for instrument, series in ((stock, close), (peer, peer_close)):
        instrument["comparison"] = risk(series.loc[common])
        instrument["comparison"]["close"] = series.loc[common[-1]]
    models = [dict(item) for item in by_horizon[horizon]]
    if stock["stale"]:
        for model_data in models:
            model_data["projection"] = None
            model_data["explanation"] = []
    selected = next(item for item in models if item["name"] == model)
    return dict(
        stock=stock,
        other=peer,
        models=models,
        model=selected,
        days=days,
        horizon=horizon,
        historical=True,
        common=common.strftime("%Y-%m-%d").tolist(),
    )


@app.get("/api/dashboard")
def data():
    try:
        return jsonify(dashboard(request.args))
    except ValueError:
        return jsonify(error="Choose supported symbols, model, horizon and range."), 400
    except (RuntimeError, KeyError):
        return jsonify(
            error="No verified history available. Run python jobs.py refresh and retry."
        ), 503


@app.post("/predict")
def predict():
    if not personal():
        return jsonify(error="Private endpoint only"), 404
    ticker = request.form.get("ticker", "")
    if not ticker.endswith(".NS") or ticker[:-3] not in STOCKS:
        return jsonify(error="Choose a supported NSE ticker."), 400
    return jsonify(private_dashboard({"symbol": ticker[:-3]}))


@app.post("/api/research")
def research():
    if personal():
        return jsonify(error="Private data stays on this machine."), 503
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
