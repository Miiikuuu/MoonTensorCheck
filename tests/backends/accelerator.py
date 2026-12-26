# SPDX-License-Identifier: Apache-2.0

"""Explicit hardware tests. Fail if any requested provider cannot run the model."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from cli_support import CLI, EXAMPLES


def check(directory, provider, device, stream):
    out = directory / f"{provider}-{stream}.json"
    cmd = [
        CLI,
        "run",
        directory / "models/baseline.onnx",
        "--provider",
        "cpu",
        "--provider",
        provider,
        "--name",
        "ref",
        "--name",
        provider,
        "--device",
        str(device),
        "--no-cpu-fallback",
        "--threads",
        "1",
        "--dim",
        "batch",
        "32",
        "--iterations",
        "5",
        "--seed",
        "91",
        "--range",
        "-1",
        "1",
        "--atol",
        "0",
        "--rtol",
        "0",
        "--save-outputs",
        out,
        "--json",
    ]
    if stream:
        cmd.append("--stream")
    result = json.loads(subprocess.check_output(cmd, text=True, timeout=180))
    if not result["passed"] or result["pairs"][0]["matched"] != 5:
        raise AssertionError(result)
    subprocess.run(
        [CLI, "--runs", out, "--atol", "0", "--rtol", "0"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    print(f"{provider} device {device}, streaming {stream}, 5 iterations and replay passed")


def check_half(directory, provider, device):
    model = directory / "models/changed.onnx"
    converted = directory / f"half-{provider}.onnx"
    subprocess.run(
        [CLI, "convert", model, "--fp-to-fp16", "-o", converted, "--verify"], check=True
    )
    result = json.loads(
        subprocess.check_output(
            [
                CLI,
                "run",
                model,
                converted,
                "--providers",
                provider,
                "--no-cpu-fallback",
                "--device",
                str(device),
                "--range",
                "-2",
                "2",
                "--dim",
                "batch",
                "128",
                "--threads",
                "1",
                "--iterations",
                "5",
                "--atol",
                "0.005",
                "--rtol",
                "0",
                "--stream",
                "--json",
            ],
            text=True,
            timeout=180,
        )
    )
    if not result["passed"] or result["pairs"][0]["matched"] != 5:
        raise AssertionError(result)
    print(f"{provider} device {device}, FP32 vs FP16, 5 iterations with atol 0.005 passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("providers", nargs="+", choices=["cuda", "tensorrt", "cann"])
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        subprocess.run(
            [sys.executable, EXAMPLES / "onnxrt/generate.py", root / "models"], check=True
        )
        for provider in args.providers:
            for stream in [False, True]:
                check(root, provider, args.device, stream)
            check_half(root, provider, args.device)


if __name__ == "__main__":
    main()
