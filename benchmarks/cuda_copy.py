# SPDX-License-Identifier: Apache-2.0
"""Time complete, checked CUDA round trips with independent CPU outputs."""

import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "_build/native/release/build/benchmarks/benchmarks.exe"


def reference(size, repeats):
    import numpy as np
    from polygraphy import cuda
    from polygraphy.logger import G_LOGGER

    pattern = ((np.arange(251) * 107 + 13) % 251).astype("u1")
    host = np.tile(pattern, (size + 250) // 251)[:size]
    samples = {}
    with (
        G_LOGGER.verbosity(G_LOGGER.CRITICAL),
        cuda.DeviceArray.raw((size,)) as array,
        cuda.Stream() as stream,
    ):
        view = array.view()
        for mode, active in [("sync", None), ("stream", stream)]:
            us = []
            for i in range(repeats + 3):
                start = time.perf_counter_ns()
                array.copy_from(host, stream=active)
                out = view.copy_to(np.empty_like(host), stream=active)
                if active is not None:
                    active.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1000
                if not np.array_equal(out, host):
                    raise ValueError("incorrect Polygraphy round trip")
                if i >= 3:
                    us.append(elapsed)
                del out
            samples[mode] = us
    return samples


def measure(command):
    proc = subprocess.run(command, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        raise RuntimeError(
            f"{command} returned {proc.returncode}\n{proc.stderr}\n{proc.stdout}"
        )
    samples = json.loads(proc.stdout.splitlines()[-1])
    return {mode: round(statistics.median(times), 3) for mode, times in samples.items()}


def main():
    if sys.argv[1:2] == ["oracle"]:
        print(json.dumps(reference(int(sys.argv[2]), int(sys.argv[3]))))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", nargs="+", type=int, default=[1024, 262144, 4194304])
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument("--trials", type=int, default=4)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--baseline", type=Path, help="earlier benchmarks.exe with CUDA mode")
    policy.add_argument(
        "--compare-staging",
        action="store_true",
        help="compare fitting pinned staging against ordinary host buffers",
    )
    parser.add_argument(
        "--pinned-limit", type=int, help="host staging limit per direction, in bytes"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.pinned_limit is not None and (
        args.compare_staging or not 0 <= args.pinned_limit <= (16 << 20)
    ):
        parser.error("use 0 to 16777216 pinned bytes without --compare-staging")
    if any(n < 1 or n > (16 << 20) for n in args.bytes):
        parser.error("use 1 through 16777216 bytes")
    if args.trials < 1 or not 1 <= args.repeats <= 100000:
        parser.error("use positive trials and 1 through 100000 repeats")
    rows = []
    for trial in range(1, args.trials + 1):
        for size in args.bytes:
            # Keep one CUDA process at a time and alternate the build order.
            tail = [str(size), str(args.repeats)]
            if args.compare_staging:
                jobs = {
                    "pinned": [BENCH, *tail, "cuda", str(size)],
                    "pageable": [BENCH, *tail, "cuda", "0"],
                }
            else:
                jobs = {"mtc": [BENCH, *tail, "cuda"]}
                if args.pinned_limit is not None:
                    jobs["mtc"].append(str(args.pinned_limit))
                if args.baseline:
                    jobs["baseline"] = [args.baseline, *tail, "cuda"]
            jobs["polygraphy"] = [sys.executable, __file__, "oracle", *tail]
            order = list(jobs)
            if not trial % 2:
                order.reverse()
            results = {name: measure(jobs[name]) for name in order}
            for mode in ("sync", "stream"):
                row = {"trial": trial, "bytes": size, "first": order[0], "mode": mode}
                row.update({k + "_us": results[k][mode] for k in jobs})
                rows.append(row)
                print(row, flush=True)
    if args.output:
        with args.output.open("x", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
