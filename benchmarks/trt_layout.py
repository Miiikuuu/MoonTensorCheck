# SPDX-License-Identifier: Apache-2.0
"""Check and time contiguous channel packing with Polygraphy on the CPU."""

import argparse
import csv
import ctypes
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from polygraphy.backend.trt import util as trt_util


def compile_helper(work):
    library = Path(work) / "layout.so"
    source = Path(__file__).with_suffix(".cpp")
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fPIC",
            "-shared",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
        timeout=90,
    )
    run = ctypes.CDLL(str(library)).convert_channels
    array = np.ctypeslib.ndpointer(np.float16, flags=("C_CONTIGUOUS", "WRITEABLE"))
    run.argtypes = [ctypes.c_int] * 6 + [
        ctypes.c_bool,
        array,
        ctypes.c_size_t,
        array,
        ctypes.c_size_t,
    ]
    run.restype = ctypes.c_int
    return run


def compare(native, channels, lanes, repeats):
    # Only 3 metadata fields are needed by Polygraphy's conversion helper.
    # Keep the CPU check independent of TensorRT, a GPU and Python bindings.
    shape = (2, channels, 89, 113)
    engine = SimpleNamespace(
        get_tensor_vectorized_dim=lambda _: 1,
        get_tensor_components_per_element=lambda _: lanes,
    )
    context = SimpleNamespace(engine=engine, get_tensor_shape=lambda _: shape)
    source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape).view(np.float16)

    def oracle():
        result = trt_util.convert_linear_to_vectorized_format(context, "x", source)
        # A transpose view is not ready for a contiguous host-to-device copy.
        return np.ascontiguousarray(result.array)

    expected = oracle()
    physical = np.empty_like(expected)
    restored = np.empty_like(source)

    def transfer(pack):
        data = source if pack else restored
        if native(
            *shape, lanes, source.itemsize, pack, data, data.nbytes, physical, physical.nbytes
        ):
            raise ValueError("native conversion rejected layout")

    def verify():
        # Compare all bits, including padding, signed zeros and NaN payloads.
        np.testing.assert_array_equal(physical.view(np.uint16), expected.view(np.uint16))
        np.testing.assert_array_equal(restored.view(np.uint16), source.view(np.uint16))

    transfer(True)
    transfer(False)
    verify()
    tasks = {
        "native_pack": lambda: transfer(True),
        "native_unpack": lambda: transfer(False),
        "polygraphy_pack": oracle,
    }
    samples = {key: [] for key in tasks}
    order = list(tasks)
    for trial in range(repeats):
        for key in order if trial % 2 == 0 else reversed(order):
            start = time.perf_counter_ns()
            tasks[key]()
            samples[key].append(time.perf_counter_ns() - start)
    verify()
    return {
        "channels": channels,
        "lanes": lanes,
        "logical_bytes": source.nbytes,
        "physical_bytes": expected.nbytes,
        "repeats": repeats,
        **{
            name + "_us": round(statistics.median(values) / 1000, 2)
            for name, values in samples.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--trials", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.trials < 1:
        parser.error("--repeats and --trials must be positive")
    with tempfile.TemporaryDirectory() as work:
        native = compile_helper(work)
        writer = None
        cases = [(3, 2), (3, 16), (16, 16), (33, 16), (32, 32), (35, 32)]
        for trial in range(1, args.trials + 1):
            for channels, lanes in cases:
                row = {"trial": trial, **compare(native, channels, lanes, args.repeats)}
                if writer is None:
                    writer = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
            cases.reverse()


if __name__ == "__main__":
    main()
