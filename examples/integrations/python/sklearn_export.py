# SPDX-License-Identifier: Apache-2.0
"""Export a fitted Iris pipeline to ONNX and check its class order."""

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def run(folder):
    features, labels = load_iris(return_X_y=True)
    train, batch, target, _ = train_test_split(
        features.astype(np.float32), labels, test_size=30, stratify=labels, random_state=42
    )
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    pipeline.fit(train, target)
    expected = {
        "labels": pipeline.predict(batch),
        "probabilities": pipeline.predict_proba(batch),
    }
    model = to_onnx(
        pipeline, train[:1], target_opset=18, options={"logisticregression__zipmap": False}
    )
    path = folder / "iris.onnx"
    path.write_bytes(model.SerializeToString())
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    (port,) = session.get_inputs()
    predicted, scores = session.run(None, {port.name: batch})
    np.save(folder / "features.npy", batch)
    actual = {"labels": predicted, "probabilities": scores}
    # A consumer maps class columns to the wrong names but keeps the original labels.
    changed = {**actual, "probabilities": scores[:, [1, 0, 2]]}
    return expected, actual, changed
