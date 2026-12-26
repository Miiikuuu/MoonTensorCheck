# SPDX-License-Identifier: Apache-2.0

"""Measure the native MoonBit library alongside NVIDIA Polygraphy."""

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NATIVE = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"
MODES = (
    "elemwise",
    "strict",
    "max",
    "mean",
    "median",
    "quantile",
    "l2",
    "cosine",
    "psnr",
    "snr",
    "topk",
    "runs",
    "validate",
    "generate",
)
SUITE = "float64-v1"


def positive(value):
    if not 0 < int(value) <= 2**31 - 1:
        raise argparse.ArgumentTypeError("expected a positive Int32")
    return int(value)


def write_inputs(directory, size, fmt):
    if fmt != "json":
        import numpy as np
        from reference import inputs

        if fmt == "polygraphy":
            from polygraphy.comparator import RunResults
            from polygraphy.logger import G_LOGGER

            runs = RunResults()
            for row in inputs(size):
                runs.add([{"x": row["x"]}], runner_name=row.runner_name)
            path = directory / "run.json"
            with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
                runs.save(str(path))
            return [path]
        suffix = "npy" if fmt == "npy" else "npz"
        paths = [directory / f"{name}.{suffix}" for name in ("reference", "actual")]
        for path, tensors in zip(paths, inputs(size), strict=True):
            if fmt == "npy":
                np.save(path, tensors["x"], allow_pickle=False)
            else:
                save = np.savez_compressed if fmt == "compressed" else np.savez
                save(path, x=tensors["x"])
        return paths
    paths = [directory / name for name in ("reference.json", "actual.json")]
    for side, path in enumerate(paths):
        with path.open("w", encoding="utf8") as f:
            f.write('{"tensors":[{"name":"x","dtype":"float64","shape":[')
            f.write(str(size) + '],"data":[')
            for start in range(0, size, 16384):
                if start:
                    f.write(",")
                block = [
                    1.0
                    + (i * 1877 % 65521) / 65536
                    + side * (i * 887 % 65519 - 32759) / 4294967296
                    for i in range(start, min(start + 16384, size))
                ]
                f.write(json.dumps(block, separators=(",", ":"))[1:-1])
            f.write("]}]}")
    return paths


def measure(command, directory):
    # A fresh process per row makes high-water marks independent. Timers run
    # inside the workers, after imports and a warm-up on the same inputs.
    rss = directory / "rss.txt"
    timed = sys.platform == "linux" and Path("/usr/bin/time").is_file()
    if timed:
        command = ["/usr/bin/time", "-f", "%M", "-o", rss, *command]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    proc = subprocess.run(command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE)
    if proc.returncode:
        raise RuntimeError(f"Worker failed ({proc.returncode}) {command}\n{proc.stdout}")
    result = json.loads(proc.stdout)
    result["median_ms"] = statistics.median(result["samples_ms"])
    result["peak_mib"] = int(rss.read_text()) / 1024 if timed else None
    return result


def compare(directory, size, repeats, mode, paths=(), fmt="json"):
    args = [str(size), str(repeats), mode, *paths]
    native = measure([NATIVE, *args], directory)
    reference = measure([sys.executable, HERE / "reference.py", *args], directory)
    keys = ("score",) if "score" in reference else ("abs_diff", "rel_diff")
    if mode == "topk":
        matches = native["indices"] == reference["indices"]
    elif mode == "generate":
        matches = native["values"] == reference["values"]
    elif mode == "validate":
        matches = native["passed"] is True and reference["passed"] is True
    else:
        matches = native["passed"] == reference["passed"] and all(
            math.isclose(native[key], reference[key], rel_tol=2e-14) for key in keys
        )
    if not matches:
        raise ValueError(f"Benchmark results disagree for {args}\n{native}\n{reference}")
    return {
        "size": size,
        "case": f"{fmt}+elemwise" if paths else mode,
        "json_bytes": sum(path.stat().st_size for path in paths) if fmt == "json" else 0,
        "file_bytes": sum(path.stat().st_size for path in paths),
        "native": native,
        "reference": reference,
    }


def display(row, previous):
    size, case = row["size"], row["case"]
    a, b = row["native"], row["reference"]
    mtc, poly = a["median_ms"], b["median_ms"]
    change = ""
    if (size, case) in previous:
        before = previous[size, case]["median_ms"]
        if before:
            delta = mtc / before - 1
            change = f"{delta:+.1%}" + (" (check)" if delta > 0.2 else "")

    def peak(result):
        return "-" if result["peak_mib"] is None else f"{result['peak_mib']:.1f}"

    ratio = f"{poly / mtc:.2f}" if mtc else "-"
    print(
        f"{size:>9} {case:<20} {mtc:>9.3f} {poly:>9.3f} {ratio:>8} "
        f"{peak(a):>9} {peak(b):>9} {change:>10}",
        flush=True,
    )


def environment():
    cpu = platform.processor() or platform.machine()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf8").splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    versions = subprocess.check_output(["moon", "version", "--all"], cwd=ROOT, text=True)
    return {
        "platform": platform.platform(),
        "cpu": cpu,
        "affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "python": platform.python_version(),
        "moon": [line.split(") ", 1)[0].rstrip(")") + ")" for line in versions.splitlines()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=positive, default=[100_000, 1_000_000])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--repeats", type=positive, default=7)
    parser.add_argument("--skip-json", action="store_true")
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=("json", "npy", "npz", "compressed", "polygraphy"),
        default=["json"],
    )
    parser.add_argument("--files-only", action="store_true")
    parser.add_argument("--output", type=Path, help="Write samples and environment as JSON")
    parser.add_argument("--baseline", type=Path, help="Report changes from a prior JSON file")
    options = parser.parse_args()
    if options.skip_json:
        options.formats = [fmt for fmt in options.formats if fmt != "json"]
    if options.files_only and not options.formats:
        parser.error("choose at least one file format")
    previous = {}
    if options.baseline:
        if options.output and options.output.resolve() == options.baseline.resolve():
            parser.error("choose a separate file for --output")
        old = json.loads(options.baseline.read_text(encoding="utf8"))
        if old["suite"] != SUITE:
            parser.error("incompatible benchmark suite")
        previous = {(r["size"], r["case"]): r["native"] for r in old["rows"]}
    subprocess.run(
        ["moon", "build", "-j", "1", "benchmarks", "--release", "--deny-warn"],
        cwd=ROOT,
        check=True,
    )
    rows = []
    print(
        "    pairs case                    MTC ms   Poly ms Poly/MTC   MTC MiB  Poly MiB      vs old"
    )
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for size in options.sizes:
            for mode in [] if options.files_only else options.modes:
                row = compare(directory, size, options.repeats, mode)
                rows.append(row)
                display(row, previous)
            for fmt in options.formats:
                paths = write_inputs(directory, size, fmt)
                row = compare(directory, size, options.repeats, "elemwise", paths, fmt)
                rows.append(row)
                display(row, previous)
    if options.output:
        report = {
            "suite": SUITE,
            **environment(),
            "rows": rows,
        }
        options.output.parent.mkdir(parents=True, exist_ok=True)
        options.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
