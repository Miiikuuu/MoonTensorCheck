# SPDX-License-Identifier: Apache-2.0
"""Replay an existing MNIST integration run with a TensorProto-capable CLI."""

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

OUTPUT = "Plus214_Output_0"
TOLERANCE = ("--atol", "0.0001", "--rtol", "0")


def call(binary, *args, status=0):
    result = subprocess.run(
        [binary, *args], capture_output=True, check=False, timeout=90, encoding="utf8"
    )
    if result.returncode != status:
        raise RuntimeError(
            f"Expected exit {status}, got {result.returncode} for {args[0]}\n"
            f"{result.stderr}\n{result.stdout[:600]}"
        )
    return result.stdout


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8"
    )


def scores(report, *, control=False):
    (check,) = report["checks"]
    stats = check["stats"]
    shape = {"dtype": "float32", "shape": [1, 10]}
    expected_pass = not control
    if (
        report["passed"] is not expected_pass
        or check["name"] != OUTPUT
        or check["status"] != ("mismatch" if control else "pass")
        or check["actual"] != shape
        or check["reference"] != shape
        or stats["count"] != 10
        or stats["mismatches"] != int(control)
        or not math.isfinite(stats["max_abs_diff"])
        or stats["max_abs_diff"] < 0
        or (stats["max_abs_diff"] > 1e-4) != control
        or stats["nan_pairs"]
        or stats["inf_pairs"]
    ):
        raise ValueError("Expected ten finite FP32 logits with the specified verdict")
    if control and (
        report["first_failure"] != OUTPUT
        or stats["max_abs_index"] != [0, 3]
        or [item["index"] for item in stats["samples"]] != [[0, 3]]
    ):
        raise ValueError("Expected the control at [0,3]")
    return stats["max_abs_diff"]


def verify_group(binary, run, work, group, labels):
    model = run / group / "mnist-12.onnx"
    target = work / group
    call(binary, "data", "import-onnx", model.parent, "-o", target, "--model", model)
    manifest = read(target / "manifest.json")
    if not manifest["has_expected"] or len(manifest["cases"]) != len(labels):
        raise ValueError(f"Incomplete test set for {group}")
    result = json.loads(
        call(
            binary,
            "run",
            model,
            "--threads",
            "1",
            "--stream",
            "--load-inputs",
            target / "inputs",
            "--load-outputs",
            target / "expected",
            "--pair",
            "1",
            "0",
            *TOLERANCE,
            "--json",
        )
    )
    (pair,) = result["pairs"]
    if (
        result["passed"] is not True
        or pair["matched"] != len(labels)
        or pair["reference"] != "expected"
        or pair["mismatched"] != 0
    ):
        raise ValueError(f"Unexpected live results for {group}")
    records = {}
    for i, (label, case, iteration) in enumerate(
        zip(labels, manifest["cases"], pair["iterations"], strict=True)
    ):
        if case != {
            "case": f"test_data_set_{i}",
            "iteration": i,
            "inputs": ["input_0.pb"],
            "outputs": ["output_0.pb"],
        }:
            raise ValueError(f"Unexpected test order or tensor files for {label}")
        # Confirm that the original NumPy export and the imported fixture
        # really use identical references before comparing the two reports.
        original = run / "reports" / label
        reference = model.parent / case["case"] / "output_0.pb"
        call(binary, reference, original / "reference.npz", "--atol", "0", "--rtol", "0")
        records[label] = {
            "original_max_abs_diff": scores(read(original / "ort.json")),
            "native_max_abs_diff": scores(iteration),
        }
    write(target / "report.json", result)
    return records


def verify(binary, run, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    source = read(run / "reports/summary.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mnist-") as temp:
        work = Path(temp) / "results"
        work.mkdir()
        records = verify_group(binary, run, work, "mnist-12", ["zoo"])
        labels = [f"digit-{i}" for i in range(10)]
        records.update(verify_group(binary, run, work, "digits", labels))
        for name, record in records.items():
            if record["original_max_abs_diff"] != source["cases"][name]["max_abs_diff"]:
                raise ValueError(f"Source report differs from summary for {name}")

        plots = work / "control"
        original = run / "reports/digit-7"
        control = json.loads(
            call(
                binary,
                run / "digits/test_data_set_7/output_0.pb",
                original / "perturbed.npz",
                *TOLERANCE,
                "--save-heatmaps",
                plots,
                "--save-error-metrics-plot",
                plots,
                "--json",
                status=1,
            )
        )
        difference = scores(control, control=True)
        if (
            difference != scores(read(original / "perturbed.json"), control=True)
            or difference != source["cases"]["digit-7"]["control_max_abs_diff"]
            or len(list(plots.glob("*.svg"))) != 2
        ):
            raise ValueError("The negative control or plots differ from expectations")
        write(plots / "report.json", control)
        maximum = max(r["native_max_abs_diff"] for r in records.values())
        with binary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        summary = {
            "original_cli_sha256": source["mtc_sha256"],
            "native_cli_sha256": digest,
            "cases": records,
            "native_max_abs_diff": maximum,
            "control": {"exit": 1, "index": [0, 3], "max_abs_diff": difference},
        }
        write(work / "summary.json", summary)
        work.rename(output)
    print(f"PASS 11 cases, 110 logits, max_abs_diff={maximum:.8g}")
    print(f"Expected exit 1 at {OUTPUT}[0,3]. See {output / 'control'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtc", type=Path, required=True, help="Development CLI")
    parser.add_argument("--run", type=Path, required=True, help="Existing run-* from run.py")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    verify(args.mtc.resolve(strict=True), args.run.resolve(strict=True), args.output)


if __name__ == "__main__":
    main()
