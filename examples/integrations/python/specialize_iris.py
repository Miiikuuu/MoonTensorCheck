# SPDX-License-Identifier: Apache-2.0
"""Fix the sample batch of the exported Iris pipeline and compare every prediction."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx


def contracts(path):
    onnx.checker.check_model(path, full_check=True)
    graph = onnx.load(path).graph
    return {p.name: p.type for p in [*graph.input, *graph.output, *graph.value_info]}


def check_oracle(source, folder, feeds, specialized):
    from polygraphy.json import save_json

    data = folder / "inputs.json"
    save_json([feeds], str(data))
    oracle = folder / "polygraphy.onnx"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from polygraphy.tools import main; raise SystemExit(main())",
            "surgeon",
            "sanitize",
            source,
            "--force-fallback-shape-inference",
            "--load-inputs",
            data,
            "-o",
            oracle,
            "--silent",
        ],
        check=True,
        timeout=90,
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
    args = parser.parse_args()
    source = args.case / "iris.onnx"
    features = np.load(args.case / "features.npy", allow_pickle=False)
    (port,) = onnx.load(source).graph.input
    feeds = {port.name: features}
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = args.output / "inputs.npz"
    np.savez(inputs, allow_pickle=False, **feeds)
    model = args.output / "fixed.onnx"
    mtc = args.mtc.resolve()
    subprocess.run(
        [
            mtc,
            "surgeon",
            "sanitize",
            source,
            "--force-fallback-shape-inference",
            "--load-inputs",
            inputs,
            "--verify",
            "-o",
            model,
        ],
        check=True,
        timeout=30,
    )
    ports = contracts(model)
    for name, dims in {port.name: [30, 4], "label": [30], "probabilities": [30, 3]}.items():
        if [d.dim_value for d in ports[name].tensor_type.shape.dim] != dims:
            raise ValueError(f"Unexpected shape for {name}")
    models = [source, model]
    if args.compare_polygraphy:
        models.append(check_oracle(source, args.output, feeds, model))
    result = subprocess.run(
        [
            mtc,
            "run",
            *models,
            "--load-inputs",
            inputs,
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
        (row,) = pair["iterations"]
        counts = {item["name"]: item["stats"]["count"] for item in row["checks"]}
        if counts != {"label": 30, "probabilities": 90} or not row["passed"]:
            raise ValueError("Expected 30 identical labels and 90 identical probabilities")
    (args.output / "report.json").write_bytes(result.stdout)
    print(f"PASS {len(models)} models, 30 labels and 90 probabilities at zero tolerance")


if __name__ == "__main__":
    main()
