# SPDX-License-Identifier: Apache-2.0
"""Compile MNIST for Ascend, run the 11 cases or rescore saved logits."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

OUTPUT = "Plus214_Output_0"
NAMES = ("ort-cpu", "ascend-origin", "ascend-fp16")
WITH_BF16 = (*NAMES, "ascend-mixed-bfloat16")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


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


def read_board(cli, args):
    if args.npu_id is None:
        return None
    flags = ["--npu-id", str(args.npu_id)]
    if args.chip_id is not None:
        flags.extend(["--chip-id", str(args.chip_id)])
    info = call(cli, "inspect", "board", "--ascend", *flags)
    save(args.out / "board.json", info)
    if args.run_dir and info["healthy"] is not True:
        raise ValueError(
            f"NPU {args.npu_id} is {info['health']}, see board.json. No model was run."
        )
    return info["soc"]


def compile_models(cli, model, work, soc, with_bf16):
    modes = ["origin", "fp16"]
    if with_bf16:
        modes.append("mixed_bfloat16")
    report = {
        "stage": "compilation",
        "soc_version": soc,
        "model_sha256": checksum(model),
        "models": {},
    }
    models = []
    for precision in modes:
        om = work / f"{precision}.om"
        result = call(
            cli,
            "convert",
            model,
            "-o",
            om,
            "--soc-version",
            soc,
            "--input-format",
            "NCHW",
            "--input-shapes",
            "Input3:[1,1,28,28]",
            "--precision-mode-v2",
            precision,
        )
        size = om.stat().st_size
        if size <= 0 or int(result["bytes"]) != size or result["soc_version"] != soc:
            raise ValueError("ATC result disagrees with the requested target or output size")
        metadata = call(cli, "inspect", "model", om, "--atc", "--soc-version", soc)
        if metadata["soc_version"] != soc:
            raise ValueError("OM metadata disagrees with the requested target")
        report["models"][precision] = {
            "file": om.name,
            "bytes": size,
            "sha256": checksum(om),
            "metadata": metadata,
        }
        models.append(om)
    save(work / "compilation.json", report)
    return models


def capture(cli, args, target):
    root, work, device = args.run_dir, args.out, args.device
    runtime = call(cli, "inspect", "runtime", "--ascend")
    if not 0 <= device < runtime["device_count"]:
        raise ValueError("Expected a visible CANN logical device")
    # aclrtGetSocName reports logical device zero even on multi-device hosts.
    if device == 0 and target and target != runtime["soc"]:
        raise ValueError("The selected board and CANN device 0 report different SoCs")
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
    models = compile_models(cli, model, work, target or runtime["soc"], args.with_bf16)
    # ATC can take minutes. Recheck the board immediately before model loading.
    if target is not None and read_board(cli, args) != target:
        raise ValueError("The board target changed during compilation")
    for om in models:
        save(
            om.with_suffix(".json"),
            call(cli, "inspect", "model", om, "--device", str(device)),
        )
    path = work / "outputs.json"
    runners = WITH_BF16 if args.with_bf16 else NAMES
    names = [flag for name in runners for flag in ("--name", name)]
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
    names = tuple(r["name"] for r in runners)
    if names not in (NAMES, WITH_BF16):
        raise ValueError(f"Expected {NAMES} in order, optionally followed by mixed BF16")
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
    return names


def replay(cli, path, work, atol, rtol):
    names = verify_capture(path)
    pairs = [flag for i in range(1, len(names)) for flag in ("--pair", "0", str(i))]
    source = ("run", "--load-outputs", path)
    finite = call(cli, *source, "--validate", "--check-inf", compare=True)
    save(work / "finite.json", finite)
    if not finite["passed"]:
        raise ValueError("Nonfinite model output, see finite.json")
    scores = call(cli, *source, *pairs, "--atol", str(atol), "--rtol", str(rtol), compare=True)
    top = call(
        cli,
        *source,
        *pairs,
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
        "reference": names[0],
        "results": {},
    }
    for name, pair, ranked in zip(names[1:], scores["pairs"], top["pairs"], strict=True):
        if any(
            p["reference"] != names[0] or p["actual"] != name or p["total"] != 11
            for p in (pair, ranked)
        ):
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
    source.add_argument(
        "--compile-only",
        type=Path,
        metavar="MNIST.onnx",
        help="compile without loading either runtime",
    )
    source.add_argument("--replay", type=Path, help="saved outputs.json, works without CANN")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--soc-version", help="explicit ATC target for --compile-only")
    target.add_argument(
        "--npu-id", type=int, help="npu-smi board ID for discovery and health check"
    )
    parser.add_argument("--chip-id", type=int, help="physical chip on the selected board")
    parser.add_argument("--with-bf16", action="store_true", help="also compile mixed_bfloat16")
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    parser.add_argument(
        "--device", type=int, help="logical CANN device for live execution (default 0)"
    )
    parser.add_argument("--atol", type=float, default=1e-4)
    parser.add_argument("--rtol", type=float, default=1e-5)
    args = parser.parse_args()
    if args.chip_id is not None and args.npu_id is None:
        parser.error("--chip-id requires --npu-id")
    if args.soc_version is not None and not args.compile_only:
        parser.error("--soc-version requires --compile-only")
    if args.compile_only and not args.soc_version and args.npu_id is None:
        parser.error("--compile-only requires --soc-version or --npu-id")
    if args.replay and (args.npu_id is not None or args.with_bf16):
        parser.error("--replay reads all modes from the recording without a board")
    if args.device is not None and not args.run_dir:
        parser.error("--device requires --run-dir")
    if args.device is None:
        args.device = 0
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        parser.error("Tolerances must be finite and nonnegative")
    try:
        cli = args.cli.resolve(strict=True)
        args.out.mkdir(parents=True, exist_ok=False)
        target_soc = args.soc_version or read_board(cli, args)
        if args.compile_only:
            compile_models(cli, args.compile_only, args.out, target_soc, args.with_bf16)
            print((args.out / "compilation.json").read_text(encoding="utf8"), end="")
            return 0
        path = args.replay or capture(cli, args, target_soc)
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
