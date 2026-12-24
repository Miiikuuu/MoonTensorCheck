# SPDX-License-Identifier: Apache-2.0
"""Compare fresh-process RSS and wall time for file-backed TensorRT plans."""

import argparse
import csv
import itertools
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

CLI = (
    Path(__file__).resolve().parents[1]
    / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
)


def create(path, mib):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper

    width = (mib << 20) // 4
    shape = [1, width]
    # Keep fixture generation bounded too. Supply 1 MiB chunks as external
    # ONNX data instead of duplicating an entire initializer in protobuf.
    data = path.with_suffix(".dat")
    generator = np.random.default_rng(43)
    with data.open("xb") as f:
        for _ in range(mib):
            generator.random(1 << 18, dtype=np.float32).tofile(f)
    bias = TensorProto(name="bias", dims=shape, data_type=TensorProto.FLOAT)
    bias.data_location = TensorProto.EXTERNAL
    bias.external_data.add(key="location", value=data.name)
    bias.external_data.add(key="length", value=str(data.stat().st_size))
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "bias"], ["y"])],
        "plan-io",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, shape)],
        [bias],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.save(model, path)


def upstream(path):
    from polygraphy.backend.trt import EngineFromPath
    from polygraphy.logger import G_LOGGER

    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        engine = EngineFromPath(str(path))()
    names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
    if sorted(names) != ["x", "y"]:
        raise ValueError(f"unexpected TensorRT ports: {names}")
    print(json.dumps({"num_layers": engine.num_layers}))


def execute(argv, env=None):
    result = subprocess.run(argv, text=True, env=env, capture_output=True, timeout=180)
    if result.returncode:
        raise RuntimeError(f"{argv} failed\n{result.stderr}\n{result.stdout[-800:]}")
    return result.stdout


def measure(name, path):
    # This helper only ever starts one child. Linux reports its individual
    # peak RSS in KiB, excluding the separate model generator and builder.
    command = (
        [sys.executable, __file__, "_polygraphy", path]
        if name == "polygraphy"
        else [CLI, "inspect", "model", path, "--trt", "--json"]
    )
    start = time.perf_counter_ns()
    output = execute(command)
    elapsed = (time.perf_counter_ns() - start) / 1_000_000
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    info = json.loads(output.splitlines()[-1])
    if info["num_layers"] < 1:
        raise ValueError("empty engine")
    if name != "polygraphy":
        if [v["name"] for v in info["inputs"] + info["outputs"]] != ["x", "y"]:
            raise ValueError("unexpected engine ports")
    counters = dict.fromkeys(("host_bytes", "device_bytes", "seeks", "staging_bytes"), "")
    if name == "buffer" and info.get("deserialization", {}).get("mode") == "stream":
        raise ValueError("baseline bridge already uses streaming")
    if name == "stream":
        reader = info["deserialization"]
        if reader["mode"] != "stream" or reader["size"] != path.stat().st_size:
            raise ValueError("stream reader not active")
        counters = {key: reader[key] for key in counters}
        if reader["staging_bytes"] > 1 << 20:
            raise ValueError("excessive staging")
    print(json.dumps({"ms": round(elapsed, 3), "peak_kib": peak, **counters}))


def compare(root, size, trials, baseline):
    model, plan = root / "bias.onnx", root / "bias.engine"
    execute([sys.executable, __file__, "_create", model, str(size)])
    execute(
        [
            CLI,
            "convert",
            model,
            "-o",
            plan,
            "--builder-optimization-level",
            "0",
            "--memory-pool-limit",
            "workspace:64M",
        ]
    )
    jobs = {"stream": None}
    if baseline:
        jobs["buffer"] = {**os.environ, "MTC_TRT_BRIDGE": str(baseline.resolve(strict=True))}
    jobs["polygraphy"] = None
    orders = itertools.cycle(itertools.permutations(jobs))
    for trial in range(1, trials + 1):
        for position, name in enumerate(next(orders), 1):
            metrics = json.loads(
                execute([sys.executable, __file__, "_measure", name, plan], jobs[name])
            )
            row = {
                "trial": trial,
                "mib": size,
                "plan_bytes": plan.stat().st_size,
                "position": position,
                "loader": name,
                **metrics,
            }
            print(row, flush=True)
            yield row


def main():
    if sys.argv[1:2] == ["_create"]:
        return create(Path(sys.argv[2]), int(sys.argv[3]))
    if sys.argv[1:2] == ["_polygraphy"]:
        return upstream(Path(sys.argv[2]))
    if sys.argv[1:2] == ["_measure"]:
        return measure(sys.argv[2], Path(sys.argv[3]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weight-mib", type=int, nargs="+", default=[1, 16, 32])
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument(
        "--baseline-bridge", type=Path, help="previous libmtc_trt.so with the same ABI"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.trials < 1 or any(n < 1 or n > 64 for n in args.weight_mib):
        parser.error("use positive trial counts and 1 through 64 MiB of bias weights")
    writer = None
    with args.output.open("x", newline="") if args.output else nullcontext() as output:
        for size in args.weight_mib:
            with tempfile.TemporaryDirectory() as folder:
                for row in compare(Path(folder), size, args.trials, args.baseline_bridge):
                    if output:
                        if writer is None:
                            writer = csv.DictWriter(output, row, lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        output.flush()


if __name__ == "__main__":
    main()
