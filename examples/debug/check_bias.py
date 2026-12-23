# SPDX-License-Identifier: Apache-2.0

"""Exit 17 when an all-zero input produces a nonzero output in the bias demo."""

import sys

import numpy as np
import onnxruntime as ort


def main(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    feeds = {
        entry.name: np.zeros(
            [axis if isinstance(axis, int) else 2 for axis in entry.shape],
            dtype=np.float32,
        )
        for entry in session.get_inputs()
    }
    for meta, value in zip(session.get_outputs(), session.run(None, feeds), strict=True):
        if np.any(value != 0):
            print(f"Unexpected nonzero output {meta.name}")
            return 17
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
