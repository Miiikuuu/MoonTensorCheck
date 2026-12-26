# SPDX-License-Identifier: Apache-2.0
"""Cross-check saved CPU/NPU logits and verdicts with Polygraphy and NumPy."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from polygraphy.comparator import Comparator, RunResults, SimpleCompareFunc
from polygraphy.logger import G_LOGGER
from verify_mnist import OUTPUT, verify_capture


def check(outputs, reports):
    names = verify_capture(outputs)
    summary = json.loads((reports / "summary.json").read_bytes())
    scores = json.loads((reports / "scores.json").read_bytes())
    top1 = json.loads((reports / "top1.json").read_bytes())
    runs = RunResults()
    values = {}
    for runner in json.loads(outputs.read_bytes())["runners"]:
        name = runner["name"]
        arrays = [
            np.array(row["outputs"]["tensors"][0]["data"], dtype=np.float32).reshape(1, 10)
            for row in runner["iterations"]
        ]
        values[name] = np.concatenate(arrays).astype(np.float64)
        runs.add([{OUTPUT: row} for row in arrays], runner_name=name)
    atol, rtol = summary["atol"], summary["rtol"]
    # Polygraphy divides by its second argument. Keep the CPU as reference.
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
        (oracle,) = Comparator.compare_accuracy(
            runs,
            comparisons=[(i, 0) for i in range(1, len(names))],
            compare_func=SimpleCompareFunc(rtol=rtol, atol=atol),
        )
    baseline = values[names[0]]
    denom = np.where(baseline == 0, np.finfo(float).eps, np.abs(baseline))
    result = {}
    for name, pair, ranking in zip(names[1:], scores["pairs"], top1["pairs"], strict=True):
        observed = values[name]
        absolute = np.abs(observed - baseline)
        bad = (absolute > atol) & (absolute / denom > rtol)
        ranked = observed.argmax(axis=1) == baseline.argmax(axis=1)
        expected = oracle[(name, names[0])]
        for i, (row, ref) in enumerate(zip(pair["iterations"], expected, strict=True)):
            (item,) = row["checks"]
            if (
                item["name"] != OUTPUT
                or bool(ref[OUTPUT]) != row["passed"]
                or not math.isclose(
                    ref[OUTPUT].max_absdiff, item["stats"]["max_abs_diff"], rel_tol=1e-6
                )
                or item["stats"]["mismatches"] != int(bad[i].sum())
                or ranking["iterations"][i]["passed"] != bool(ranked[i])
            ):
                raise ValueError(f"{name} iteration {i} disagrees with Polygraphy or NumPy")
        result[name] = {
            "top1_matches": int(ranked.sum()),
            "iterations": len(ranked),
            "logits": int(absolute.size),
            "mismatches": int(bad.sum()),
            "max_abs_diff": float(absolute.max()),
        }
        if result[name] != summary["results"][name]:
            raise ValueError(f"{name} summary disagrees with NumPy")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path)
    parser.add_argument("reports", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.outputs, args.reports), indent=2))


if __name__ == "__main__":
    main()
