# SPDX-License-Identifier: Apache-2.0
"""Compare sampled and symbolic Iris exports with the original pipeline."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx


def contracts(path):
    onnx.checker.check_model(path, full_check=True)
    graph = onnx.load(path).graph
    return {p.name: p.type for p in [*graph.input, *graph.output, *graph.value_info]}


def check_oracle(source, folder, flags, specialized):
    oracle = folder / "polygraphy.onnx"
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; raise SystemExit(main())",
                "surgeon",
                "sanitize",
                source,
                *flags,
                "-o",
                oracle,
                "--silent",
            ],
            check=True,
            timeout=90,
            env={**os.environ, "TMPDIR": temp},
        )
    if contracts(oracle) != contracts(specialized):
        raise ValueError("Polygraphy and MoonTensorCheck disagree on an Iris tensor contract")
    return oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Output directory of run.py sklearn-onnx")
    parser.add_argument("--mtc", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new directory")
    parser.add_argument("--compare-polygraphy", action="store_true")
    parser.add_argument(
        "--keep-dynamic",
        action="store_true",
        help="Use ONNX schemas and replay batches 1, 7 and 30",
    )
    args = parser.parse_args()
    source = args.case / "iris.onnx"
    features = np.load(args.case / "features.npy", allow_pickle=False)
    (port,) = onnx.load(source).graph.input
    feeds = {port.name: features}
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output / "inputs.npz"
    np.savez(inputs, allow_pickle=False, **feeds)
    model = args.output / ("dynamic.onnx" if args.keep_dynamic else "fixed.onnx")
    mtc = args.mtc.resolve()
    if args.keep_dynamic:
        flags = ["--no-onnxruntime-shape-inference"]
        # Only the later numerical comparison should need the native runtime.
        env = {
            **os.environ,
            "MTC_PYTHON": sys.executable,
            "MTC_ONNXRUNTIME_LIBRARY": str(args.output / "missing.so"),
        }
    else:
        flags = ["--force-fallback-shape-inference", "--load-inputs", inputs, "--verify"]
        env = None
    subprocess.run(
        [mtc, "surgeon", "sanitize", source, *flags, "-o", model],
        check=True,
        timeout=30,
        env=env,
    )
    ports = contracts(model)
    batch = None if args.keep_dynamic else 30
    for name, dims in {
        port.name: [batch, 4],
        "label": [batch],
        "probabilities": [batch, 3],
    }.items():
        shape = ports[name].tensor_type.shape.dim
        if [d.dim_value if d.HasField("dim_value") else None for d in shape] != dims:
            raise ValueError(f"Unexpected shape for {name}")
    models = [source, model]
    if args.compare_polygraphy:
        if not args.keep_dynamic:
            from polygraphy.json import save_json

            data = args.output / "inputs.json"
            save_json([feeds], str(data))
            flags = ["--force-fallback-shape-inference", "--load-inputs", data]
        models.append(check_oracle(source, args.output, flags, model))
    paths = {30: inputs}
    if args.keep_dynamic:
        for n in (1, 7):
            paths[n] = args.output / f"inputs-{n}.npz"
            np.savez(paths[n], allow_pickle=False, **{port.name: features[:n]})
    batches = sorted(paths)
    result = subprocess.run(
        [
            mtc,
            "run",
            *models,
            "--load-inputs",
            *(paths[n] for n in batches),
            "--threads",
            "1",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        timeout=30,
    )
    report = json.loads(result.stdout)
    if not report["passed"] or len(report["pairs"]) != len(models) - 1:
        raise ValueError("Expected a comparison for each Iris export")
    for pair in report["pairs"]:
        for n, row in zip(batches, pair["iterations"], strict=True):
            counts = {item["name"]: item["stats"]["count"] for item in row["checks"]}
            if counts != {"label": n, "probabilities": 3 * n} or not row["passed"]:
                raise ValueError(
                    f"Expected {n} identical labels and {3 * n} identical probabilities"
                )
    (args.output / "report.json").write_bytes(result.stdout)
    n = sum(batches)
    print(f"PASS {len(models)} models, {n} labels and {3 * n} probabilities at zero tolerance")


if __name__ == "__main__":
    main()
