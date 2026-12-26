# SPDX-License-Identifier: Apache-2.0
"""Check a deployed XGBoost booster against its training-time predictions."""

import numpy as np
import xgboost as xgb
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def run(folder):
    features, labels = load_digits(n_class=2, return_X_y=True)
    train, batch, target, _ = train_test_split(
        features.astype(np.float32), labels, test_size=72, stratify=labels, random_state=42
    )
    training = xgb.DMatrix(train, label=target, nthread=1)
    booster = xgb.train(
        {"objective": "binary:logistic", "max_depth": 3, "nthread": 1, "seed": 42},
        training,
        num_boost_round=16,
    )
    data = xgb.DMatrix(batch, nthread=1)
    # Feature contributions include the bias. Their sum reconstructs the raw margin.
    expected = {
        "probability": booster.predict(data),
        "margin": booster.predict(data, pred_contribs=True).sum(axis=1, dtype=np.float64),
    }
    path = folder / "digits.ubj"
    booster.save_model(path)
    deployed = xgb.Booster()
    deployed.load_model(path)
    deployed.set_param({"nthread": 1})

    def predict(rows):
        return {
            "probability": deployed.inplace_predict(rows),
            "margin": deployed.inplace_predict(rows, predict_type="margin"),
        }

    np.save(folder / "features.npy", batch)
    # The serving code flattens each 8 x 8 image in column-major order.
    transposed = batch.reshape(-1, 8, 8).transpose(0, 2, 1).reshape(-1, 64)
    return expected, predict(batch), predict(transposed)
