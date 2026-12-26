# SPDX-License-Identifier: Apache-2.0
"""MNIST output callbacks for MoonTensorCheck and Polygraphy."""

import numpy as np


def postprocess_outputs(row):
    """Convert each ten-class logit vector to its winning digit and probability."""
    scores = row["Plus214_Output_0"]
    if scores.ndim != 2 or scores.shape[1] != 10 or not scores.shape[0]:
        raise ValueError(f"{row.runner_name}: expected a nonempty [batch, 10] output")
    if not np.isfinite(scores).all():
        raise ValueError(f"{row.runner_name}: nonfinite logits")
    shifted = scores.astype(np.float64) - scores.max(axis=1, keepdims=True)
    return type(row)(
        outputs={
            "digit": scores.argmax(axis=1).astype(np.int32),
            "confidence": 1.0 / np.exp(shifted).sum(axis=1),
        },
        runtime=row.runtime,
        runner_name=row.runner_name,
    )


def compare_outputs(reference, candidate):
    """Require identical decisions and at most 0.2 percentage points of drift."""
    left, right = reference["confidence"], candidate["confidence"]
    return {
        "digit": np.array_equal(reference["digit"], candidate["digit"]),
        "confidence": left.shape == right.shape
        and np.allclose(left, right, rtol=0, atol=0.002),
    }
