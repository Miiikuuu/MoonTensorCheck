# SPDX-License-Identifier: Apache-2.0
"""Check logical devices with shared feeds, then replay the saved tensors on CPU."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1]
CLI = EXAMPLES.parent / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
FIXTURES = EXAMPLES / "ascend"
GRAPH = FIXTURES / "changed.onnx"
FEEDS = FIXTURES / "inputs.json"
REFERENCE = FIXTURES / "expected.json"
PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "cann": "CANNExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
}
STRICT = ["--atol", "0", "--rtol", "0"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def call(cli, *args, expected=0):
    result = subprocess.run([cli, *args, "--json"], capture_output=True, text=True, timeout=300)
    if result.returncode != expected:
        detail = result.stderr.strip() or result.stdout[:500]
        raise ValueError(
            f"{args[0]} returned {result.returncode}, expected {expected}. {detail}"
        )
    return json.loads(result.stdout)


def plan(provider, devices):
    if (
        not devices
        or any(type(i) is not int or not 0 <= i < 2**31 for i in devices)
        or len(devices) != len(set(devices))
    ):
        raise ValueError("supply distinct, non-negative logical device IDs")
    if provider == "cpu":
        if devices != [0]:
            raise ValueError("the CPU test accepts only device 0")
        return [("cpu", 0)]
    if provider == "ascend":
        return [(provider, i) for i in devices]
    if provider not in PROVIDERS:
        raise ValueError("unknown provider")
    return [("cpu", 0), *((provider, i) for i in devices)]


def registration(cli, provider, devices):
    if provider == "ascend":
        board = call(cli, "inspect", "runtime", "--ascend")
        if max(devices) >= board["device_count"]:
            raise ValueError("requested Ascend device is not visible")
        return [board]
    checked = []
    for name, device in plan(provider, devices):
        info = call(
            cli, "inspect", "runtime", "--providers", name, "--verify", "--device", str(device)
        )
        if (
            info.get("registration_checked") is not True
            or info.get("selected_providers") != [PROVIDERS[name]]
            or info.get("device_id") != device
        ):
            raise ValueError(f"registration mismatch for {name} on device {device}")
        checked.append(info)
    return checked


def compare(cli, names, runners, folder):
    # The checked-in reference follows all live or reloaded runners. Also
    # compare CPU with each accelerator, and the first device with its peers.
    n = len(names)
    indices = [(n, i) for i in range(n)] + [(0, i) for i in range(1, n)]
    if names[0] == "cpu-0":
        indices.extend((1, i) for i in range(2, n))
    opts = [item for a, b in indices for item in ("--pair", str(a), str(b))]
    report = call(
        cli,
        "run",
        *runners,
        "--load-outputs",
        REFERENCE,
        "--validate",
        "--compare",
        "simple",
        *STRICT,
        *opts,
    )
    (comparison,) = report["accuracy"]["comparisons"]
    labels = [*names, "reference"]
    if not report["passed"] or not report["validation"]["passed"]:
        raise ValueError("invalid or mismatching outputs")
    for pair, (a, b) in zip(comparison["pairs"], indices, strict=True):
        count = sum(
            entry["stats"]["count"] for row in pair["iterations"] for entry in row["checks"]
        )
        if (
            (pair["reference"], pair["actual"]) != (labels[a], labels[b])
            or pair["matched"] != pair["total"]
            or pair["matched"] != 5
            or count != 30
        ):
            raise ValueError(f"incomplete comparison between {labels[a]} and {labels[b]}")
    if folder:
        save(folder / "comparison.json", report)
    return len(indices)


def replay(cli, folder, summary):
    outputs = folder / "outputs.json"
    for path in (REFERENCE, FEEDS, outputs):
        if digest(path) != summary["files"][path.name]:
            raise ValueError(f"checksum mismatch for {path.name}")
    rows = plan(summary["provider"], summary["devices"])
    names = [f"{name}-{device}" for name, device in rows]
    pairs = compare(cli, names, ["--load-outputs", outputs], None)
    if pairs != summary["pairs"]:
        raise ValueError("pair count changed during replay")

    # Keep a negative control separate from the original evidence.
    candidate = json.loads(outputs.read_text(encoding="utf8"))["runners"][-1]
    tensors = candidate["iterations"][0]["outputs"]["tensors"]
    next(t for t in tensors if t["name"] == "y")["data"][0] += 0.5
    with tempfile.TemporaryDirectory() as tmp:
        altered = Path(tmp) / "altered.json"
        save(altered, {"runners": [candidate]})
        result = call(cli, "run", "--load-outputs", REFERENCE, altered, *STRICT, expected=1)
    (pair,) = result["pairs"]
    first = pair["iterations"][0]
    mismatch = next(check for check in first["checks"] if check["name"] == "y")
    (sample,) = mismatch["stats"]["samples"]
    if (
        pair["matched"] != 4
        or pair["mismatched"] != 1
        or first["first_failure"] != "y"
        or sample["index"] != [0, 0]
        or sample["abs_diff"] != 0.5
    ):
        raise ValueError("negative control did not isolate y[0,0]")
    return result


def capture(cli, folder, provider, devices, om):
    rows = plan(provider, devices)
    if (provider == "ascend") != (om is not None):
        raise ValueError("supply --om only for the AscendCL provider")
    model = om if om else GRAPH
    if om and om.suffix.lower() != ".om":
        raise ValueError("expected an .om model")
    folder.mkdir(parents=True, exist_ok=False)
    manifest = folder / "summary.json"
    summary = {"provider": provider, "devices": devices, "status": "incomplete"}
    save(manifest, summary)
    summary["runtime"] = registration(cli, provider, devices)
    summary["model_sha256"] = digest(model)
    outputs = folder / "outputs.json"
    args = [model] * (len(rows) if om else 1)
    names = []
    for name, device in rows:
        if not om:
            args.extend(["--provider", name])
        names.append(f"{name}-{device}")
        args.extend(["--name", names[-1]])
    if not om:
        args.extend(["--threads", "1"])
        if provider != "cpu":
            args.append("--no-cpu-fallback")
    args.extend(["--devices", *(str(device) for _, device in rows)])
    args.extend(
        [
            "--sequential-runners",
            "--warm-up",
            "1",
            "--load-inputs",
            FEEDS,
            "--save-outputs",
            outputs,
        ]
    )
    summary["pairs"] = compare(cli, names, args, folder)
    summary["files"] = {path.name: digest(path) for path in (FEEDS, REFERENCE, outputs)}
    save(folder / "negative.json", replay(cli, folder, summary))
    summary["status"] = "verified"
    save(manifest, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, default=CLI)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--provider", choices=[*PROVIDERS, "ascend"])
    mode.add_argument("--replay", type=Path)
    parser.add_argument("--devices", nargs="+", type=int)
    parser.add_argument("--om", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.replay:
            if args.devices or args.om or args.output:
                parser.error("--replay reads an existing capture without device options")
            summary = json.loads((args.replay / "summary.json").read_text(encoding="utf8"))
            if summary["status"] != "verified":
                raise ValueError("incomplete capture")
            replay(args.cli, args.replay, summary)
            stage = "Offline replay"
        else:
            if not args.output:
                parser.error("--output requires a new directory")
            summary = capture(
                args.cli, args.output, args.provider, args.devices or [0], args.om
            )
            stage = "Capture and replay"
        print(
            f"{stage} passed for {summary['provider']} {summary['devices']}. "
            f"Compared 5 batches and 30 values per pair (pairs={summary['pairs']}). "
            "Detected the injected error at y[0,0]."
        )
    except (
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        StopIteration,
        subprocess.TimeoutExpired,
    ) as exc:
        parser.exit(2, f"Device check failed. {exc}\n")


if __name__ == "__main__":
    main()
