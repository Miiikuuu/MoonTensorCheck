# SPDX-License-Identifier: Apache-2.0
"""Run the 11 ONNX Runtime MNIST cases on Ascend or rescore a saved capture."""

import argparse
import json
import math
import subprocess
from pathlib import Path

PAIRS = ("--pair", "0", "1", "--pair", "0", "2")
OUTPUT = "Plus214_Output_0"
NAMES = ("ort-cpu", "ascend-origin", "ascend-fp16")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def call(cli, *args, compare=False, read_json=True):
    command = [cli, *args]
    if read_json:
        command.append("--json")
    result = subprocess.run(command, stdout=subprocess.PIPE, check=False, timeout=600)
    if result.returncode not in ((0, 1) if compare else (0,)):
        raise RuntimeError(f"{args[0]} exited with {result.returncode}")
    if not read_json:
        return None
    data = json.loads(result.stdout)
    if compare and data["passed"] is not (result.returncode == 0):
        raise ValueError("CLI exit status disagrees with the saved verdict")
    return data


def capture(cli, root, work, device):
    runtime = call(cli, "inspect", "runtime", "--ascend")
    if not 0 <= device < runtime["device_count"]:
        raise ValueError("Expected a visible CANN logical device")
    save(work / "ascend.json", runtime)
    save(work / "onnxruntime.json", call(cli, "inspect", "runtime"))
    model = root / "mnist-12/mnist-12.onnx"
    inputs = []
    for group in ("digits", "mnist-12"):
        folder = work / group
        call(
            cli,
            "data",
            "import-onnx",
            root / group,
            "-o",
            folder,
            "--model",
            model,
            read_json=False,
        )
        inputs.append(folder / "inputs")
    models = []
    for precision in ("origin", "fp16"):
        om = work / f"{precision}.om"
        call(
            cli,
            "convert",
            model,
            "-o",
            om,
            "--soc-version",
            runtime["soc"],
            "--input-format",
            "NCHW",
            "--input-shapes",
            "Input3:[1,1,28,28]",
            "--precision-mode-v2",
            precision,
        )
        save(
            work / f"{precision}.json",
            call(cli, "inspect", "model", om, "--device", str(device)),
        )
        models.append(om)
    path = work / "outputs.json"
    names = [flag for name in NAMES for flag in ("--name", name)]
    # Save the original logits before any Top-K transformation.
    call(
        cli,
        "run",
        model,
        *models,
        *names,
        "--threads",
        "1",
        "--device",
        str(device),
        "--load-inputs",
        *inputs,
        "--warm-up",
        "1",
        "--save-outputs",
        path,
        "--validate",
        "--check-inf",
        compare=True,
    )
    return path


def verify_capture(path):
    runners = json.loads(path.read_bytes())["runners"]
    if [r["name"] for r in runners] != list(NAMES):
        raise ValueError(f"Expected the three runners in order: {NAMES}")
    for runner in runners:
        if len(runner["iterations"]) != 11:
            raise ValueError("Expected one example per digit and the model test case")
        for item in runner["iterations"]:
            (scores,) = item["outputs"]["tensors"]
            if (
                scores["name"] != OUTPUT
                or scores["dtype"] != "float32"
                or scores["shape"] != [1, 10]
                or len(scores["data"]) != 10
            ):
                raise ValueError("Unexpected MNIST output contract")


def replay(cli, path, work, atol, rtol):
    verify_capture(path)
    source = ("run", "--load-outputs", path)
    finite = call(cli, *source, "--validate", "--check-inf", compare=True)
    save(work / "finite.json", finite)
    if not finite["passed"]:
        raise ValueError("Nonfinite model output, see finite.json")
    scores = call(cli, *source, *PAIRS, "--atol", str(atol), "--rtol", str(rtol), compare=True)
    top = call(
        cli,
        *source,
        *PAIRS,
        "--postprocess",
        "top-1",
        "--atol",
        "0",
        "--rtol",
        "0",
        compare=True,
    )
    save(work / "scores.json", scores)
    save(work / "top1.json", top)
    summary = {
        "passed": scores["passed"] and top["passed"],
        "atol": atol,
        "rtol": rtol,
        "finite": finite["passed"],
        "reference": NAMES[0],
        "results": {},
    }
    for name, pair, ranked in zip(NAMES[1:], scores["pairs"], top["pairs"], strict=True):
        if pair["actual"] != name or ranked["actual"] != name or pair["total"] != 11:
            raise ValueError("Unexpected runner order or number of cases")
        stats = [it["checks"][0]["stats"] for it in pair["iterations"]]
        summary["results"][name] = {
            "top1_matches": ranked["matched"],
            "iterations": ranked["total"],
            "logits": sum(item["count"] for item in stats),
            "mismatches": sum(item["mismatches"] for item in stats),
            "max_abs_diff": max(item["max_abs_diff"] for item in stats),
        }
    save(work / "summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return int(not summary["passed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path, help="completed ONNX Runtime MNIST integration")
    source.add_argument("--replay", type=Path, help="saved outputs.json, works without CANN")
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    try:
        cli = args.cli.resolve(strict=True)
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.replay or capture(cli, args.run_dir, args.out, args.device)
        return replay(cli, path, args.out, args.atol, args.rtol)
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
