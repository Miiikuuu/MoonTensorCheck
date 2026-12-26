# SPDX-License-Identifier: Apache-2.0
"""Replay ONNX test directories with OpenCV DNN on the CPU."""

import hashlib

import cv2
import numpy as np
import onnx

SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"


def run(source):
    model = source / "digits/mnist-12.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Expected the pinned ONNX Model Zoo MNIST-12 model")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    net = cv2.dnn.readNetFromONNX(str(model))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)

    def predict(image):
        net.setInput(image)
        return net.forward().copy()

    def read(path, name, shape):
        tensor = onnx.load_tensor(str(path / name))
        array = onnx.numpy_helper.to_array(tensor)
        if array.shape != shape or array.dtype != np.float32:
            raise ValueError(f"Unexpected MNIST tensor in {path / name}")
        return array

    paths = [source / f"digits/test_data_set_{i}" for i in range(10)]
    paths.append(source / "mnist-12/test_data_set_0")
    images = [read(path, "input_0.pb", (1, 1, 28, 28)) for path in paths]
    expected = np.concatenate([read(path, "output_0.pb", (1, 10)) for path in paths])
    actual = np.concatenate([predict(image) for image in images])
    if not np.array_equal(expected[:10].argmax(axis=1), np.arange(10)):
        raise ValueError("The first ten inputs must follow the MNIST digit order")
    # Preprocessing accidentally normalizes an already normalized digit a second time.
    changed = actual.copy()
    changed[7] = predict(images[7] / 255.0)[0]

    def outputs(scores):
        return {"scores": scores, "labels": scores.argmax(axis=1)}

    return outputs(expected), outputs(actual), outputs(changed)
