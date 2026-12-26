# SPDX-License-Identifier: Apache-2.0
"""Supply dynamic batches for examples/onnxrt/generate.py and token-model feeds."""

import numpy as np


def load_data():
    for count in (1, 3, 2):
        x = np.arange(count * 2, dtype=np.float32).reshape(count, 2)
        yield {"x": (x - 2) / 4}


def tokens():
    for count in (2, 1):
        ids = np.arange(count * 4, dtype=np.int32).reshape(count, 4)
        yield {
            "tokens": ids,
            "mask": ids != 0,
            "scale": np.array(1.25, dtype=np.float32),
        }
