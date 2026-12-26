# SPDX-License-Identifier: Apache-2.0
"""Send MNIST test cases back to the unmodified ONNX Runtime test tool."""

import argparse
import contextlib
import hashlib
import io
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_SHA256 = "5c688690f8bacf667d4c2074af5ad0646ca328d7ab03eccf944a65b320171bdd"


def verified(path, digest):
    with path.open("rb") as stream:
        data = stream.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def stage_tools(cache, root):
    """Only copy the original files already pinned by the integration."""
    config = runpy.run_path(str(HERE / "run.py"))
    for name in ["ort_test_dir_utils.py", "onnx_test_data_utils.py"]:
        data = verified(cache / name, config["FILES"][name][1])
        (root / name).write_bytes(data)
    return config["ORT_REV"]


def run_suite(tool, source, target, count):
    """Use the original test runner and compare the returned arrays byte for byte."""
    expected = {f"test_data_set_{i}" for i in range(count)}
    for directory in (source, target):
        if {p.name for p in directory.glob("test_data_set_*")} != expected:
            raise ValueError(f"Unexpected cases in {directory}")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        tool.run_test_dir(str(target))
    if log.getvalue().splitlines().count("PASS") != count:
        raise ValueError(f"Incomplete upstream run for {target}")
    for case in sorted(expected):
        before = tool.read_test_dir(str(source / case))
        after = tool.read_test_dir(str(target / case))
        for name, left, right in zip(
            ["Input3", "Plus214_Output_0"], before, after, strict=True
        ):
            if set(left) != {name} or set(right) != {name}:
                raise ValueError(f"Unexpected tensor names in {case}")
            a, b = left[name], right[name]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError(f"Tensor changed in {case} at {name}")


def compare_polygraphy(model, replay, reports, labels):
    """Feed the exported JSON to Polygraphy's readers and its CPU runner."""
    import numpy as np
    import onnxruntime as ort
    import polygraphy
    from polygraphy.backend.onnxrt import OnnxrtRunner
    from polygraphy.comparator import RunResults, StreamingDataLoader

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    feeds = StreamingDataLoader(str(replay / "inputs"))
    expected = RunResults.load_streaming(str(replay / "expected"))
    records = {}
    with OnnxrtRunner(session) as runner:
        for label, feed, row in zip(labels, feeds, expected, strict=True):
            (ref,) = row["expected"]
            actual = runner.infer(feed)
            name = "Plus214_Output_0"
            if set(ref.keys()) != {name} or set(actual) != {name}:
                raise ValueError(f"Unexpected outputs in {label}")
            reference = ref[name]
            candidate = actual[name]
            with np.load(reports / label / "reference.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved[name], reference, strict=True)
            if (
                candidate.shape != (1, 10)
                or candidate.dtype != np.float32
                or candidate.shape != reference.shape
                or candidate.dtype != reference.dtype
            ):
                raise ValueError(f"Expected ten FP32 scores for {label}")
            delta = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
            if not np.isfinite(delta).all() or np.max(delta) > 1e-4:
                raise ValueError(f"Polygraphy comparison failed for {label}")
            with np.load(reports / label / "ort.npz", allow_pickle=False) as saved:
                recorded = saved[name]
            records[label] = {
                "count": int(delta.size),
                "max_abs_diff": float(np.max(delta)),
                "max_abs_index": [
                    int(i) for i in np.unravel_index(delta.argmax(), delta.shape)
                ],
                "matches_recording": recorded.dtype == candidate.dtype
                and recorded.shape == candidate.shape
                and recorded.tobytes() == candidate.tobytes(),
            }
    return polygraphy.__version__, records


def verify(binary, run, *, compare=False):
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        revision = stage_tools(run.parent / "cache", work)
        # This directory contains only the two verified files. Remove it from
        # the module search path immediately after loading the upstream tool.
        sys.path.insert(0, str(work))
        try:
            import ort_test_dir_utils as tool
        finally:
            sys.path.pop(0)
        if (
            Path(tool.__file__).parent != work
            or Path(tool.onnx_test_data_utils.__file__).parent != work
        ):
            raise RuntimeError("Expected to load the verified ONNX Runtime tools")

        def cli(*args):
            subprocess.run([binary, *args], check=True, stdout=subprocess.DEVNULL, timeout=60)

        counts = {}
        comparisons = {}
        for mode, options in [("native", []), ("polygraphy", ["--polygraphy"])]:
            cases = 0
            for group, count in [("mnist-12", 1), ("digits", 10)]:
                source = run / group
                model = source / "mnist-12.onnx"
                verified(model, MODEL_SHA256)
                replay = work / mode / group
                target = work / mode / f"{group}-restored"
                cli("data", "import-onnx", source, "-o", replay, "--model", model, *options)
                cli(
                    "data",
                    "export-onnx",
                    replay / "inputs",
                    "-o",
                    target,
                    "--expected",
                    replay / "expected",
                    "--model",
                    model,
                    "--copy-model",
                )
                verified(target / "model.onnx", MODEL_SHA256)
                run_suite(tool, source, target, count)
                if compare and mode == "polygraphy":
                    labels = ["zoo"] if count == 1 else [f"digit-{i}" for i in range(count)]
                    # Keep stdout machine-readable even if the runner logs progress.
                    with contextlib.redirect_stdout(sys.stderr):
                        version, records = compare_polygraphy(
                            model, replay, run / "reports", labels
                        )
                    comparisons.update(records)
                cases += count
            counts[mode] = {"passed_cases": cases, "identical_tensors": 2 * cases}
        with binary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        summary = {
            "cli_sha256": digest,
            "onnxruntime_revision": revision,
            "model_sha256": MODEL_SHA256,
            "results": counts,
        }
        if compare:
            summary["polygraphy"] = {"version": version, "cases": comparisons}
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mtc", type=Path, required=True, help="Development CLI")
    parser.add_argument("--run", type=Path, required=True, help="Existing run-* from run.py")
    parser.add_argument(
        "--compare-polygraphy",
        action="store_true",
        help="Verify streamed references and rerun inference with Polygraphy",
    )
    args = parser.parse_args()
    report = verify(
        args.mtc.resolve(strict=True),
        args.run.resolve(strict=True),
        compare=args.compare_polygraphy,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
