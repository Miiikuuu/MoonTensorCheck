# SPDX-License-Identifier: Apache-2.0
"""Measure ONNX test-set import and export with increasing iteration counts."""

import argparse
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnx
from onnx import numpy_helper
from streaming import CLI


def prepare(folder, size, count):
    # Keep one case in memory while preparing a longer suite.
    rng = np.random.default_rng(43)
    for i in range(count):
        case = folder / f"test_data_set_{i}"
        case.mkdir(parents=True)
        x = rng.integers(-8192, 8192, size, dtype=np.int32).astype(np.float32) / np.float32(256)
        for role, name, data in (("input", "x", x), ("output", "y", x + np.float32(0.125))):
            proto = numpy_helper.from_array(data, name)
            (case / f"{role}_0.pb").write_bytes(proto.SerializeToString())


def verify(source, target, count):
    if len(list(target.iterdir())) != count:
        raise ValueError("case count changed")
    for i in range(count):
        for kind in ["input", "output"]:
            row = Path(f"test_data_set_{i}/{kind}_0.pb")
            original = onnx.load_tensor(str(source / row))
            restored = onnx.load_tensor(str(target / row))
            if original != restored:
                raise ValueError(f"tensor changed in {row}")


def measure(rss, *args):
    start = perf_counter_ns()
    subprocess.run(
        ["/usr/bin/time", "-f", "%M", "-o", rss, CLI, "data", *args],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    elapsed = (perf_counter_ns() - start) / 1e6
    return elapsed, int(rss.read_text(encoding="utf8"))


def trial(source, work, count, portable):
    exchange = work / "json"
    restored = work / "onnx"
    options = ["--polygraphy"] if portable else []
    peak = work / "peak"
    imported = measure(peak, "import-onnx", source, "-o", exchange, *options)
    exported = measure(
        peak,
        "export-onnx",
        exchange / "inputs",
        "--expected",
        exchange / "expected",
        "-o",
        restored,
    )
    verify(source, restored, count)
    return {"import": imported, "export": exported}


def suite(root, size, count, repeats):
    source = root / "cases"
    prepare(source, size, count)
    trials = {False: [], True: []}
    for i in range(repeats + 1):
        for portable in (bool(i % 2), not bool(i % 2)):
            with tempfile.TemporaryDirectory(dir=root) as temp:
                data = trial(source, Path(temp), count, portable)
                if i:
                    trials[portable].append(data)
    for portable, measurements in trials.items():
        name = "polygraphy" if portable else "native"
        for mode in ("import", "export"):
            ms = statistics.median(row[mode][0] for row in measurements)
            kib = max(row[mode][1] for row in measurements)
            print(f"{size},{count},{2 * size * count * 4},{name},{mode},{ms:.3f},{kib}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=32768)
    parser.add_argument("--counts", type=int, nargs="+", default=[4, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.size, args.repeats, *args.counts) < 1:
        parser.error("tensor size, counts and repeats must be positive")
    if not CLI.is_file() or not Path("/usr/bin/time").is_file():
        parser.error("build the native release CLI and install GNU time")
    print("elements_per_tensor,cases,raw_bytes,json_format,direction,median_ms,peak_kib")
    for count in args.counts:
        with tempfile.TemporaryDirectory() as temp:
            suite(Path(temp), args.size, count, args.repeats)


if __name__ == "__main__":
    main()
