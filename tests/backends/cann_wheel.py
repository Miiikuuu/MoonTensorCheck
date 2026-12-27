# SPDX-License-Identifier: Apache-2.0
"""Probe a pinned ONNX Runtime CANN wheel without installing Python packages."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from cli_support import CLI, EXAMPLES

# Only native libraries are extracted. The CPython extension is never imported.
WHEELS = {
    "x86_64": (
        "47/7e/fb286f7b9e0d8b22b0dcb7d75ffbbf8423c5dcf02c7070776b429046249d",
        "7ca3bde2965a9c6065f83bdfe7b2c22e14de9fbc3ba24d15b19849b76aa017b0",
    ),
    "aarch64": (
        "58/ff/c558666e11e8e6549ce44138fcf483a8678664610e58256a27fefe061818",
        "ce65253213f604b6f8bdf745ec86be7f284151d0bb4e4db2b5a63ef201a1c539",
    ),
}
LIBRARIES = (
    "libonnxruntime.so.1.24.4",
    "libonnxruntime_providers_shared.so",
    "libonnxruntime_providers_cann.so",
)


def unpack(folder, wheel):
    arch = platform.machine()
    if sys.platform != "linux" or arch not in WHEELS:
        raise SystemExit("Expected Linux on x86_64 or aarch64")
    prefix, digest = WHEELS[arch]
    if wheel is None:
        wheel = folder / "runtime.whl"
        url = (
            f"https://files.pythonhosted.org/packages/{prefix}/"
            f"onnxruntime_cann-1.24.4-cp312-cp312-manylinux_2_27_{arch}.manylinux_2_28_{arch}.whl"
        )
        with urllib.request.urlopen(url, timeout=90) as response, wheel.open("xb") as target:
            shutil.copyfileobj(response, target)
    with wheel.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError("Unexpected CANN wheel checksum")
        with zipfile.ZipFile(source) as archive:
            for name in LIBRARIES:
                with (
                    archive.open(f"onnxruntime/capi/{name}") as src,
                    (folder / name).open("xb") as out,
                ):
                    shutil.copyfileobj(src, out)
    return folder / LIBRARIES[0]


def check(library, expect_missing_sdk):
    env = {**os.environ, "MTC_ONNXRUNTIME_LIBRARY": str(library)}

    def run(*args):
        return subprocess.run(
            [CLI, *args, "--json"], env=env, capture_output=True, text=True, timeout=30
        )

    probe = run("inspect", "runtime", "--providers", "cann", "cpu")
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    info = json.loads(probe.stdout)
    if info["version"] != "1.24.4" or info["selected_providers"] != [
        "CANNExecutionProvider",
        "CPUExecutionProvider",
    ]:
        raise ValueError(info)
    path = EXAMPLES / "ascend"
    args = [
        "run",
        path / "changed.onnx",
        "--load-inputs",
        path / "inputs.json",
        "--threads",
        "1",
    ]
    result = run(*args, "--providers", "cpu")
    if result.returncode:
        raise RuntimeError(result.stderr)
    (runner,) = json.loads(result.stdout)["runners"]
    (expected,) = json.loads((path / "expected.json").read_text(encoding="utf8"))["runners"]
    if len(expected["iterations"]) != 5:
        raise ValueError("Expected five reference samples")
    samples = zip(runner["iterations"], expected["iterations"], strict=True)
    for index, (actual, reference) in enumerate(samples):
        if actual["outputs"] != reference["outputs"]:
            raise ValueError(f"CPU tensor mismatch at iteration {index}")
    print("ONNX Runtime CANN 1.24.4 advertised CANN and CPU. Five CPU samples matched.")
    if expect_missing_sdk:
        # Explicit CPU priority after CANN must not hide a failed CANN registration.
        for command in (
            ["inspect", "runtime", "--providers", "cann", "cpu", "--verify"],
            [*args, "--providers", "cann", "cpu"],
            [*args, "--provider", "cann"],
        ):
            proc = run(*command)
            if proc.returncode != 2 or proc.stdout or "libascendcl.so" not in proc.stderr:
                raise AssertionError((proc.returncode, proc.stderr, proc.stdout[:256]))
        print("Missing libascendcl.so stopped registration and both sessions before inference.")
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "devices"
            probe = subprocess.run(
                [
                    sys.executable,
                    EXAMPLES / "devices/verify.py",
                    "--provider",
                    "cann",
                    "--devices",
                    "0",
                    "1",
                    "--output",
                    output,
                ],
                capture_output=True,
                env=env,
                text=True,
                timeout=60,
            )
            report = json.loads((output / "summary.json").read_text(encoding="utf8"))
            if (
                probe.returncode != 2
                or "libascendcl.so" not in probe.stderr
                or report["status"] != "incomplete"
                or (output / "outputs.json").exists()
            ):
                raise AssertionError((probe.returncode, probe.stderr, report))
            print("The two-device check rejected missing CANN without writing a capture.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wheel", type=Path, help="local cp312 onnxruntime-cann 1.24.4 wheel")
    source.add_argument("--download", action="store_true", help="fetch a checksum-pinned wheel")
    parser.add_argument(
        "--expect-missing-sdk",
        action="store_true",
        help="only on a host without AscendCL, check that registration fails",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        check(unpack(Path(folder), args.wheel), args.expect_missing_sdk)


if __name__ == "__main__":
    main()
