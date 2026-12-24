# SPDX-License-Identifier: Apache-2.0
"""Compare context bytes on an existing trusted TensorRT example plan."""

import argparse
import csv
import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "_build/native/release/build/examples/trt/memory/memory.exe"
STRATEGIES = ("static", "profile", "runtime")


def native(binary, plan, strategy):
    result = subprocess.run(
        [binary, plan, strategy], check=True, text=True, stdout=subprocess.PIPE, timeout=90
    )
    rows = json.loads(result.stdout)
    if [step["batch"] for step in rows] != [1, 8, 64, 1]:
        raise ValueError("unexpected example batch sequence")
    return rows


def measure(binary, plan):
    # Run the native processes before importing the CUDA stack in this
    # process. Only one runtime holds a context at any point.
    traces = {name: native(binary, plan, name) for name in STRATEGIES}

    import numpy as np
    from polygraphy.backend.trt import EngineFromBytes, TrtRunner
    from polygraphy.logger import G_LOGGER

    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        source = EngineFromBytes(plan.read_bytes())
        for strategy, rows in traces.items():
            runner = TrtRunner(
                source, allocation_strategy=strategy, weight_streaming_percent=50
            )
            with runner:
                engine = runner.engine
                for index, row in enumerate(rows, 1):
                    batch, memory = row["batch"], row["activation_memory"]
                    x = np.ones((batch, 128), dtype=np.float32)
                    np.testing.assert_array_equal(runner.infer({"x": x})["y"], x)
                    if strategy == "static":
                        required = reserved = engine.device_memory_size_v2
                    else:
                        required = runner.context_memory_buffer.nbytes
                        reserved = runner.context_memory_buffer.allocated_nbytes
                    if (required, reserved) != (
                        memory["required_bytes"],
                        memory["reserved_bytes"],
                    ):
                        raise ValueError(f"context size mismatch: {strategy} at step {index}")
                    yield {
                        "strategy": strategy,
                        "step": index,
                        "batch": batch,
                        "resident_weight_budget": engine.weight_streaming_budget_v2,
                        "streaming_scratch": engine.weight_streaming_scratch_memory_size,
                        "mtc_required": memory["required_bytes"],
                        "mtc_reserved": memory["reserved_bytes"],
                        "polygraphy_required": required,
                        "polygraphy_reserved": reserved,
                        "mtc_managed_allocations": memory["managed_allocations"],
                    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="trusted engine from docs/TRT_MEMORY.md")
    parser.add_argument("--native", type=Path, default=EXAMPLE)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = list(measure(args.native.resolve(strict=True), args.plan.resolve(strict=True)))
    with args.output.open("x", newline="") if args.output else nullcontext(sys.stdout) as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
