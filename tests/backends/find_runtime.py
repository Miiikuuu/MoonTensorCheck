# SPDX-License-Identifier: Apache-2.0

"""Find the standalone ONNX Runtime library packaged in the Python wheel."""

from pathlib import Path

import onnxruntime


def library():
    folder = Path(onnxruntime.__file__).resolve().parent / "capi"
    for pattern in ["libonnxruntime.so.*", "libonnxruntime.*.dylib", "onnxruntime.dll"]:
        candidates = sorted(folder.glob(pattern))
        if candidates:
            return candidates[0].resolve()
    raise SystemExit(f"No ONNX Runtime shared library in {folder}")


if __name__ == "__main__":
    print(f"MTC_ONNXRUNTIME_LIBRARY={library()}")
