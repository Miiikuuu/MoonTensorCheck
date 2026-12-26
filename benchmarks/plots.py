# SPDX-License-Identifier: Apache-2.0
"""Report the incremental cost of bounded SVG rendering on NPY inputs."""

import argparse
import statistics
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from streaming import CLI, measure_json


def verify(plots, side):
    files = sorted(plots.glob("*.svg"))
    if len(files) != 2:
        raise ValueError(f"expected a heatmap and a scatter plot, got {files}")
    for path, limit in zip(files, [96 * 24, 144 * 30], strict=True):
        for group in ET.parse(path).findall("{*}g"):
            bins = [cell.attrib for cell in group if "data-count" in cell.attrib]
            elements = sum(int(b["data-count"]) for b in bins)
            if elements != side**2 or len(bins) > limit:
                raise ValueError((path, elements, len(bins)))
            if group.attrib["id"] == "atol":
                peak = max(bins, key=lambda b: float(b["data-error"]))
                if int(peak["data-index"]) != side**2 - 1:
                    raise ValueError((path, peak))
    return sum(p.stat().st_size for p in files)


def trial(work, side, repeats):
    rng = np.random.default_rng(101)
    # Binary fractions keep the planted error exact in float64. The dense
    # background populates many bins and exercises more than the zero case.
    ref = rng.integers(1, 2049, size=(side, side)) / 128
    actual = ref + rng.integers(-127, 128, size=ref.shape) / 512
    actual[-1, -1] = ref[-1, -1] + 0.25
    left, right = work / "ref.npy", work / "actual.npy"
    np.save(left, ref)
    np.save(right, actual)
    del ref, actual
    args = [CLI, left, right, "--atol", "0.25", "--rtol", "0", "--json"]
    times = {False: [], True: []}
    peaks = {False: [], True: []}
    expected = None
    for i in range(repeats + 1):
        plots = work / f"charts-{i}"
        for enabled in [bool(i % 2), not bool(i % 2)]:
            flags = (
                ["--save-heatmaps", plots, "--save-error-metrics-plot", plots]
                if enabled
                else []
            )
            report, latency, rss = measure_json([*args, *flags], work / "peak")
            if expected is None:
                expected = report
            if not report["passed"] or report != expected:
                raise ValueError("plotting changed the report")
            if i:
                times[enabled].append(latency)
                peaks[enabled].append(rss)
        size = verify(plots, side)
        for file in plots.glob("*.svg"):
            file.unlink()
        plots.rmdir()
    for enabled in [False, True]:
        print(
            f"{side},{side**2},{'both' if enabled else 'off'},"
            f"{statistics.median(times[enabled]):.3f},{max(peaks[enabled])},"
            f"{size if enabled else 0}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sides", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sides) < 1:
        parser.error("sides and repeats must be positive")
    if not CLI.is_file() or not Path("/usr/bin/time").is_file():
        parser.error("build the release CLI first and install GNU time")
    print("side,elements,plots,median_ms,peak_kib,svg_bytes")
    with tempfile.TemporaryDirectory() as folder:
        for side in args.sides:
            trial(Path(folder), side, args.repeats)


if __name__ == "__main__":
    main()
