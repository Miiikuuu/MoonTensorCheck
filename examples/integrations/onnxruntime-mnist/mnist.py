# SPDX-License-Identifier: Apache-2.0
"""Run inside the staged ONNX Runtime checkout, with the run directory as cwd."""

import gzip
import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx.reference import ReferenceEvaluator

OUTPUT = "Plus214_Output_0"
MODEL = Path("mnist-12/mnist-12.onnx")
ARTIFACTS = Path("reports")
FAULT = (0, 3)


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def prepare_digits(tests):
    """Use the first example of each class, in label order, with no random inputs."""
    with (
        gzip.open("t10k-labels-idx1-ubyte.gz") as labels,
        gzip.open("t10k-images-idx3-ubyte.gz") as images,
    ):
        if struct.unpack(">II", labels.read(8)) != (2049, 10000):
            raise ValueError("Wrong MNIST label header")
        if struct.unpack(">IIII", images.read(16)) != (2051, 10000, 28, 28):
            raise ValueError("Wrong MNIST image header")
        classes = labels.read()
        indices = [classes.index(digit) for digit in range(10)]
        pixels = np.frombuffer(images.read(28 * 28 * (max(indices) + 1)), dtype=np.uint8)
    pixels = pixels.reshape(-1, 1, 28, 28)
    evaluator = ReferenceEvaluator(onnx.load(MODEL))
    for index in indices:
        image = pixels[index : index + 1].astype(np.float32) / 255
        feed = {"Input3": image}
        (logits,) = evaluator.run([OUTPUT], feed)
        tests.create_test_dir(
            MODEL, ".", "digits", name_input_map=feed, name_output_map={OUTPUT: logits}
        )
    return indices


def compare(binary, folder, logits, *, perturbed=False):
    name = "perturbed" if perturbed else "ort"
    candidate = folder / f"{name}.npz"
    report_path = folder / f"{name}.json"
    np.savez(candidate, **{OUTPUT: logits})
    result = subprocess.run(
        [
            binary,
            folder / "reference.npz",
            candidate,
            "--atol",
            "0.0001",
            "--rtol",
            "0",
            "--json",
        ],
        stdout=subprocess.PIPE,
        check=False,
        timeout=15,
    )
    report_path.write_bytes(result.stdout)
    if result.returncode != (1 if perturbed else 0):
        raise SystemExit(f"Unexpected CLI exit {result.returncode}. See {report_path}")
    report = json.loads(result.stdout)
    (check,) = report["checks"]
    stats = check["stats"]
    if (
        report["passed"] is not (result.returncode == 0)
        or check["name"] != OUTPUT
        or check["status"] != ("mismatch" if perturbed else "pass")
        or stats["count"] != 10
        or stats["mismatches"] != int(perturbed)
    ):
        raise ValueError(f"Unexpected comparison result in {report_path}")
    if perturbed and (
        report["first_failure"] != OUTPUT
        or stats["max_abs_index"] != list(FAULT)
        or [sample["index"] for sample in stats["samples"]] != [list(FAULT)]
    ):
        raise ValueError(f"Wrong failure location in {report_path}")
    return stats["max_abs_diff"]


def main(binary):
    import ort_test_dir_utils as tests

    indices = prepare_digits(tests)
    records = {}

    def check_outputs(directory, reference, actual):
        case = Path(directory)
        digit = (
            None
            if case.parent.name == "mnist-12"
            else int(case.name.removeprefix("test_data_set_"))
        )
        name = "zoo" if digit is None else f"digit-{digit}"
        folder = ARTIFACTS / name
        folder.mkdir(parents=True)
        if set(reference) != {OUTPUT} or set(actual) != {OUTPUT}:
            raise ValueError(f"Unexpected output names for {name}")
        for tensor in (reference[OUTPUT], actual[OUTPUT]):
            if tensor.shape != (1, 10) or tensor.dtype != np.float32:
                raise ValueError(f"Unexpected logits for {name}")
        np.savez(folder / "reference.npz", **reference)
        logits = actual[OUTPUT]
        diff = compare(binary, folder, logits)
        records[name] = {"max_abs_diff": diff}
        if digit is not None:
            if int(logits.argmax()) != digit or int(reference[OUTPUT].argmax()) != digit:
                raise ValueError(f"Incorrect prediction for MNIST test image {indices[digit]}")
            records[name].update(index=indices[digit], prediction=digit)
        if digit == 7:
            changed = logits.copy()
            changed[FAULT] += 0.0005
            if (
                int(changed.argmax()) != digit
                or not np.isclose(reference[OUTPUT], changed, atol=1e-3, rtol=1e-3).all()
            ):
                raise ValueError(
                    "The control must preserve the prediction and upstream tolerance"
                )
            records[name]["control_max_abs_diff"] = compare(
                binary, folder, changed, perturbed=True
            )

    for path in (MODEL.parent, Path("digits")):
        tests.run_test_dir(path, session_factory=cpu_session, check_outputs=check_outputs)
    if set(records) != {"zoo", *(f"digit-{digit}" for digit in range(10))}:
        raise ValueError("Incomplete regression run")
    summary = {
        "mtc_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "onnxruntime": ort.__version__,
        "onnx": onnx.__version__,
        "numpy": np.__version__,
        "cases": records,
    }
    (ARTIFACTS / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    maximum = max(item["max_abs_diff"] for item in records.values())
    print(f"PASS: 11 ONNX Runtime cases, 110 logits, 10/10 digits, max_abs_diff={maximum:.8g}")
    print(f"Expected exit 1: digit 7, {OUTPUT}[0,3], one mismatch, top-1 unchanged")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
