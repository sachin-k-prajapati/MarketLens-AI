"""Shared offline and serving pipeline. Only numeric JSON artifacts are loaded."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from market import NSECalendar, FEATURES, WINDOW, ROOT, indicators

MODELS = ("Persistence", "Ridge", "Boosted trees", "Bi-LSTM")
ARTIFACT = ROOT / "artifacts" / "nse.json"
PRICE_COLUMNS = [
    "Close",
    "SMA_50",
    "SMA_26",
    "SMA_12",
    "BB_UPPER",
    "BB_LOWER",
    "HIGH_252",
    "LOW_252",
]


def inputs(bars):
    data = indicators(bars)
    features = data[FEATURES].copy()
    # Scale each price by its own trailing close, never by a future observation.
    features[PRICE_COLUMNS] = features[PRICE_COLUMNS].div(data.SMA_50, axis=0) - 1
    features["OBV"] = data.OBV.diff() / data.Volume.rolling(20).mean()
    for column in ("ATR", "MACD_SIGNAL"):
        features[column] /= data.Close
    valid = features.dropna()
    if len(valid) < WINDOW or not valid.index.equals(bars.index[-len(valid) :]):
        raise ValueError("Insufficient or discontinuous feature history")
    windows = np.lib.stride_tricks.sliding_window_view(valid.to_numpy(), WINDOW, axis=0)
    return valid.index[WINDOW - 1 :], windows.swapaxes(1, 2)


def split(bars, horizon, cutoff, validation_end):
    dates, windows = inputs(bars)
    closes = bars.Close.reindex(dates).to_numpy()
    targets = dates[horizon:]
    origins = dates[:-horizon]
    # Purge forecasts that would cross a split boundary.
    train = targets <= cutoff
    calibration = (origins >= cutoff) & (targets <= validation_end)
    test = origins >= validation_end
    return (
        windows[:-horizon],
        closes[horizon:] / closes[:-horizon] - 1,
        train,
        calibration,
        test,
    )


def lstm(x, layer, reverse=False):
    kernel, recurrent, bias = map(np.asarray, layer)
    state = cell = np.zeros((len(x), len(bias) // 4))
    sequence = x[:, ::-1] if reverse else x
    for row in sequence.transpose(1, 0, 2):
        gates = row @ kernel + state @ recurrent + bias
        i, f, g, o = np.split(gates, 4, axis=1)
        cell = cell / (1 + np.exp(-f)) + np.tanh(g) / (1 + np.exp(-i))
        state = np.tanh(cell) / (1 + np.exp(-o))
    return state


def neural(x, weights):
    forward, backward, dense, bias = weights
    state = np.column_stack((lstm(x, forward), lstm(x, backward, True)))
    return (state @ dense + bias).ravel()


def boosted(x, trees, base):
    # Exact additive path attribution. Each split gets the change from parent to child.
    contributions = np.zeros_like(x)
    for tree in trees:
        node = np.zeros(len(x), dtype=int)
        feature, threshold, left, right, value = map(np.asarray, tree)
        while (active := np.flatnonzero(left[node] >= 0)).size:
            current = node[active]
            column = feature[current]
            child = np.where(
                x[active, column].astype("float32") <= threshold[current],
                left[current],
                right[current],
            )
            contributions[active, column] += value[child] - value[current]
            node[active] = child
    return base + contributions.sum(axis=1), contributions


def predict(windows, artifact):
    x = (windows - artifact["mean"]) / artifact["scale"]
    last = x[:, -1, :]
    linear = last * artifact["coef"]
    tree, attribution = boosted(last, artifact["trees"], artifact["base"])
    return {
        "Persistence": (np.zeros(len(x)), None, 0),
        "Ridge": (
            linear.sum(axis=1) + artifact["intercept"],
            linear,
            artifact["intercept"],
        ),
        "Boosted trees": (tree, attribution, artifact["base"]),
        "Bi-LSTM": (neural(x, artifact["weights"]), None, None),
    }


def metrics(rows):
    if not rows:
        return None
    actual = np.array([r["actual"] for r in rows])
    predicted = np.array([r["point"] for r in rows])
    origin = np.array([r["origin"] for r in rows])
    errors = abs(predicted - actual)
    baseline = abs(origin - actual).mean()
    covered = [
        r["low"] <= r["actual"] <= r["high"] for r in rows if r["low"] is not None
    ]
    return dict(
        n=len(rows),
        mae=errors.mean(),
        rmse=np.sqrt(np.mean(errors**2)),
        mape=100 * np.mean(errors / actual),
        direction=100
        * np.mean(np.sign(actual - origin) == np.sign(predicted - origin)),
        skill=100 * (1 - errors.mean() / baseline) if baseline else None,
        coverage=100 * np.mean(covered) if covered else None,
        start=rows[0]["target"],
        end=rows[-1]["target"],
    )


def evaluate(bars, artifact, horizon):
    dates, windows = inputs(bars)
    cutoff = pd.Timestamp(artifact["cutoff"])
    validation_end = pd.Timestamp(artifact["validation_end"])
    if dates[-1] <= validation_end:
        raise ValueError("No held-out period")
    use = dates >= cutoff
    dates, windows = dates[use], windows[use]
    close = bars.Close.reindex(dates).to_numpy()
    validation = dates[horizon:] <= validation_end
    held_out = dates[:-horizon] >= validation_end
    calendar = NSECalendar().days
    future = calendar[calendar > dates[-1]]
    result = {}
    for model, (returns, contributions, base) in predict(windows, artifact).items():
        point = close * (1 + returns)
        if not np.isfinite(point).all() or (point <= 0).any():
            raise ValueError("Invalid forecast")
        residuals = (close[horizon:] / close[:-horizon] - 1 - returns[:-horizon])[
            validation
        ]
        bounds = np.quantile(residuals, [0.05, 0.95]) if len(residuals) >= 60 else None

        def record(i, target, actual=None):
            low, high = (
                np.maximum(0, point[i] + close[i] * bounds)
                if bounds is not None
                else (None, None)
            )
            return dict(
                cutoff=dates[i].date().isoformat(),
                target=target,
                origin=close[i],
                point=round(point[i], 2),
                low=low,
                high=high,
                actual=actual,
            )

        history = [
            record(i, dates[i + horizon].date().isoformat(), close[i + horizon])
            for i in np.flatnonzero(held_out)
        ]
        # Last scored target, with inputs ending h observations earlier.
        forecast = history[-1]
        explanation = []
        if contributions is not None:
            explanation = sorted(
                [
                    dict(
                        name=name,
                        value=windows[-1, -1, j],
                        impact=100 * contributions[-1, j],
                    )
                    for j, name in enumerate(FEATURES)
                ],
                key=lambda item: -abs(item["impact"]),
            )
        result[model] = dict(
            forecast=forecast,
            projection=record(-1, str(future[horizon - 1].date()))
            if len(future) >= horizon
            else None,
            metrics=metrics(history),
            history=history,
            calibration=len(residuals),
            explanation=explanation,
            base=100 * base if base is not None else None,
        )
    return result


def load_artifacts(path=ARTIFACT):
    return json.loads(Path(path).read_text(encoding="utf-8"))
