"""Replay the original per-stock model using the preprocessing at e7db386."""

from datetime import datetime, time
from functools import lru_cache
from hashlib import sha1
import json

import numpy as np

from market import ROOT, STOCKS, WINDOW, IST, indicators

FEATURES = (
    "Close",
    "SMA_50",
    "SMA_26",
    "SMA_12",
    "RSI",
    "STOCH",
    "MACD_SIGNAL",
    "ATR",
    "BB_UPPER",
    "BB_LOWER",
    "OBV",
    "52_WEEK_HIGH",
    "52_WEEK_LOW",
    "Price_Change",
    "Price_Change_Direction",
)
BLOBS = json.loads((ROOT / "artifacts/legacy-blobs.json").read_text())


def trusted(path):
    # Match the repository's original Git blobs before loading any joblib objects.
    content = (ROOT / path).read_bytes()
    blob = sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if BLOBS.get(path) != blob:
        raise ValueError("Unexpected model or scaler")
    return ROOT / path


@lru_cache(maxsize=4)
def load_model(symbol):
    import joblib
    import keras
    from sklearn.preprocessing import MinMaxScaler

    if symbol not in STOCKS:
        raise ValueError("Unknown symbol")
    ticker = symbol + ".NS"
    files = [
        trusted(f"scalers/{ticker}_{kind}_scaler.save")
        for kind in ("feature", "target")
    ]
    model_path = trusted(f"models/{ticker}.keras")

    @keras.saving.register_keras_serializable(package="Custom")
    class CompatibleLSTM(keras.layers.LSTM):
        def __init__(self, *args, **kwargs):
            kwargs.pop("time_major", None)
            kwargs.pop("implementation", None)
            super().__init__(*args, **kwargs)

    model = keras.models.load_model(model_path, compile=False, safe_mode=True)
    features, target = (joblib.load(path) for path in files)
    if (
        model.input_shape != (None, WINDOW, len(FEATURES))
        or model.output_shape != (None, 1)
        or not any(
            isinstance(layer, keras.layers.Bidirectional) for layer in model.layers
        )
        or not all(isinstance(s, MinMaxScaler) for s in (features, target))
        or features.n_features_in_ != len(FEATURES)
        or target.n_features_in_ != 1
        or not np.allclose(features.data_min_[0], target.data_min_[0])
        or not np.allclose(features.data_max_[0], target.data_max_[0])
    ):
        raise ValueError("Incompatible model or scaler")
    if (
        hasattr(features, "feature_names_in_")
        and tuple(features.feature_names_in_) != FEATURES
    ):
        raise ValueError("Feature order mismatch")
    return model, features, target


def feature_frame(bars):
    frame = indicators(bars)
    # Preserve the original model's 52-session extrema despite its legacy labels.
    frame["52_WEEK_HIGH"] = frame.High.rolling(52).max()
    frame["52_WEEK_LOW"] = frame.Low.rolling(52).min()
    data = frame[list(FEATURES)].tail(WINDOW + 7)
    if len(data) != WINDOW + 7 or not np.isfinite(data.to_numpy()).all():
        raise ValueError("Insufficient complete input windows")
    return data


def infer(model, windows):
    # Older and newer Keras releases restore a single input differently.
    inputs = [windows] if isinstance(model.input, list) else windows
    return model(inputs, training=False).numpy()


def replay(symbol, bars, calendar, stamp, stale):
    model, scaler, target = load_model(symbol)
    frame = feature_frame(bars)
    x = scaler.transform(frame.to_numpy())
    windows = np.stack([x[i : i + WINDOW] for i in range(8)])
    scaled = infer(model, windows)
    predicted = target.inverse_transform(scaled).ravel()
    if not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError("Invalid model output")
    np.testing.assert_allclose(target.transform(predicted[:, None]), scaled, atol=1e-6)
    history = []
    for i in range(7):
        origin = frame.index[i + WINDOW - 1].date()
        actual = frame.index[i + WINDOW].date()
        if calendar.next_session(origin) != actual:
            raise ValueError("Missing target session")
        history.append(
            dict(
                cutoff=str(origin),
                target=str(actual),
                actual=float(frame.Close.iloc[i + WINDOW]),
                point=round(float(predicted[i]), 2),
            )
        )
    cutoff = frame.index[-1].date()
    next_day = calendar.next_session(cutoff)
    outside = [
        name
        for j, name in enumerate(FEATURES)
        if ((windows[-1, :, j] < -1e-8) | (windows[-1, :, j] > 1 + 1e-8)).any()
    ]
    point = None
    reason = None
    if stale or stamp >= datetime.combine(next_day, time(9, 15), IST):
        reason = "The latest completed close is missing or the next session has already opened."
    elif "Close" in outside:
        reason = "Recent closes fall outside the original scaler range."
    else:
        point = dict(
            cutoff=str(cutoff),
            target=str(next_day),
            point=round(float(predicted[-1]), 2),
            origin=float(frame.Close.iloc[-1]),
        )
    return dict(
        name="Original Bi-LSTM",
        history=history,
        forecast=point,
        reason=reason,
        outside=outside,
        mae=float(np.mean([abs(r["actual"] - r["point"]) for r in history])),
    )
