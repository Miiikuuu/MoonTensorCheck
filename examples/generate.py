# SPDX-License-Identifier: Apache-2.0

"""Rebuild the checked-in samples. The MoonBit CLI itself needs no Python."""

import json
from pathlib import Path

import numpy as np


def encode_values(x):
    values = x.ravel().tolist()
    if np.isfinite(x).all():
        return values
    return [
        v if np.isfinite(v) else "NaN" if np.isnan(v) else "Inf" if v > 0 else "-Inf"
        for v in values
    ]


def write(path, **outputs):
    tensors = [
        dict(name=name, dtype=str(x.dtype), shape=list(x.shape), data=encode_values(x))
        for name, x in outputs.items()
    ]
    dest = Path(__file__).parent / path
    dest.parent.mkdir(exist_ok=True)
    rows = ",\n".join("    " + json.dumps(t, allow_nan=False) for t in tensors)
    dest.write_text('{\n  "tensors": [\n' + rows + "\n  ]\n}\n", encoding="utf8")


# 1. Inject a known error into the last element of a 2 x 3 matrix product.
a = np.array([[1.0, 2.0], [2.0, -1.0]])
b = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
product = a @ b
write("matmul/reference.json", product=product)
candidate = product.copy()
candidate[1, 2] += 0.004
write("matmul/actual.json", product=candidate)

# 2. Run a tiny grayscale model at two precisions on the same 2 x 2 image.
image = np.array([[85, 128], [0, 255]], dtype=np.uint8)
for dtype, label in [(np.float32, "fp32"), (np.float16, "fp16")]:
    normalize = image.astype(dtype) / dtype(255)
    conv = normalize * dtype(64)  # A single 1 x 1 convolution kernel.
    pool = conv.mean(dtype=dtype)
    write(f"layers/{label}.json", normalize=normalize, conv=conv, pool=pool)

# 3. Reorder outputs for a passing run, then inject independent regressions.
features = np.array([[1.0, -2.0]], dtype=np.float32)
scores = features @ np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float32)
label = scores.argmax(axis=1).astype(np.float32)
write("regression/reference.json", features=features, scores=scores, label=label)
write("regression/pass.json", label=label, scores=scores, features=features)
write(
    "regression/fail.json",
    scores=scores + np.float32(0.25),
    features=features.ravel(),
    debug=label,
)

# A nonfinite output before a NaN distinguishes the two validation modes.
write(
    "validation/outputs.json",
    scores=np.array([0.25, np.inf], dtype=np.float32),
    loss=np.array(np.nan, dtype=np.float32),
)

# One isolated spike and two values that pass different tolerance branches.
write("statistics/reference.json", spike=np.ones(4), mixed=np.array([1.0, 100.0]))
write(
    "statistics/actual.json", mixed=np.array([1.5, 102.0]), spike=np.array([1.0, 1.0, 1.0, 5.0])
)

# Two classifier batches. Only the two best labels in batch zero swap ranks.
write("ranking/reference.json", logits=np.array([[9, 8, 5, 1], [1, 4, 4, 2]], dtype=np.float32))
write("ranking/actual.json", logits=np.array([[8, 9, 5, 1], [1, 4, 4, 2]], dtype=np.float32))

# The middle runner has one spike. The final runner differs on another input.
runs = []
for runner, offsets in [
    ("reference", (0, 0, 0)),
    ("fp16", (0, 0.25, 0)),
    ("int8", (0.125, 0, 0)),
]:
    iterations = []
    for step, offset in enumerate(offsets):
        tensors = [
            {
                "name": "scores",
                "dtype": "float32",
                "shape": [2],
                "data": [2.0 + step, 3.0 + step + offset],
            },
            {"name": "label", "dtype": "int32", "shape": [1], "data": [1]},
        ]
        iterations.append({"outputs": {"tensors": tensors}, "runtime": 0.001})
    runs.append({"name": runner, "iterations": iterations})
destination = Path(__file__).parent / "runs" / "three.json"
destination.parent.mkdir(exist_ok=True)
destination.write_text(json.dumps({"runners": runs}, indent=2) + "\n", encoding="utf8")
