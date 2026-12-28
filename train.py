"""Train once, export numeric weights and check serving parity before publishing."""

from datetime import datetime, timezone
import hashlib
import json
import os

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from market import Demo, FEATURES, HORIZONS, START, STOCKS, TRAIN_END, WINDOW
from predictor import ARTIFACT, predict, split

VALIDATION_END = "2026-06-30"
SEED = 42


def train(data, horizon):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    batches = [
        split(bars, horizon, str(TRAIN_END), VALIDATION_END) for bars in data.values()
    ]
    x = np.concatenate([window[mask] for window, _, mask, _, _ in batches])
    y = np.concatenate([target[mask] for _, target, mask, _, _ in batches])
    scaler = StandardScaler().fit(x[:, -1])
    z = (x - scaler.mean_) / scaler.scale_
    last = z[:, -1]
    ridge = Ridge(alpha=30).fit(last, y)
    trees = GradientBoostingRegressor(
        n_estimators=40,
        max_depth=2,
        learning_rate=0.05,
        min_samples_leaf=50,
        random_state=SEED,
    ).fit(last, y)
    base = float(trees.init_.constant_.item())
    nodes = []
    for estimator in trees.estimators_[:, 0]:
        tree = estimator.tree_
        value = tree.value.ravel() * trees.learning_rate
        base += value[0]
        nodes.append(
            [
                a.tolist()
                for a in (
                    tree.feature,
                    tree.threshold,
                    tree.children_left,
                    tree.children_right,
                    value,
                )
            ]
        )
    model = tf.keras.Sequential(
        [
            tf.keras.Input((WINDOW, len(FEATURES))),
            tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(16)),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss="mse")
    model.fit(z, y * 100, epochs=4, batch_size=128, shuffle=False, verbose=2)
    weights = [a.astype(float) for a in model.get_weights()]
    weights[-2] /= 100
    weights[-1] /= 100
    artifact = dict(
        cutoff=str(TRAIN_END),
        validation_end=VALIDATION_END,
        horizon=horizon,
        target="close[t+h]/close[t]-1",
        features=FEATURES,
        window=WINDOW,
        seed=SEED,
        samples=len(y),
        trained=datetime.now(timezone.utc).isoformat(),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=ridge.coef_.tolist(),
        intercept=ridge.intercept_,
        trees=nodes,
        base=base,
        weights=[
            [a.tolist() for a in weights[:3]],
            [a.tolist() for a in weights[3:6]],
            weights[6].tolist(),
            weights[7].tolist(),
        ],
    )
    check = predict(x[-64:], artifact)
    np.testing.assert_allclose(check["Ridge"][0], ridge.predict(last[-64:]), atol=1e-10)
    np.testing.assert_allclose(
        check["Boosted trees"][0], trees.predict(last[-64:]), atol=1e-10
    )
    np.testing.assert_allclose(
        check["Bi-LSTM"][0], model(z[-64:]).numpy().ravel() / 100, atol=1e-6
    )
    artifact["version"] = hashlib.sha256(
        json.dumps(artifact, sort_keys=True).encode()
    ).hexdigest()[:12]
    return artifact


def main():
    provider = Demo()
    data = {symbol: provider.fetch(symbol, START, TRAIN_END) for symbol in STOCKS}
    results = {h: train(data, h) for h in HORIZONS}
    ARTIFACT.parent.mkdir(exist_ok=True)
    tmp = ARTIFACT.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, ARTIFACT)
    print("Exported", ARTIFACT)


if __name__ == "__main__":
    main()
