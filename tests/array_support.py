# SPDX-License-Identifier: Apache-2.0

"""Encode NumPy test tensors in the MoonTensorCheck interchange format."""

import numpy as np


def tensor(name, values):
    values = np.asarray(values, dtype=np.float64)

    def encode(x):
        if np.isnan(x):
            return "NaN"
        if np.isinf(x):
            return "Inf" if x > 0 else "-Inf"
        return float(x)

    return {
        "name": name,
        "dtype": "float64",
        "shape": list(values.shape),
        "data": [encode(x) for x in values.flat],
    }
