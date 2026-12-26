# SPDX-License-Identifier: Apache-2.0

"""Use real CPU sessions and Polygraphy's runner as independent oracles."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, checker, helper, save_model
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.common import TensorMetadata
from polygraphy.comparator import Comparator, DataLoader, RunResults
from polygraphy.json import load_json, save_json
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])


def identities(path, specs):
    port = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node("Identity", [name], [name + "_out"]) for name, _, _ in specs],
        "identities",
        [port(name, kind, shape) for name, kind, shape in specs],
        [port(name + "_out", kind, shape) for name, kind, shape in specs],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    checker.check_model(model)
    save_model(model, path)


def compare_rows(test, actual, expected):
    for row, reference in zip(actual, expected, strict=True):
        test.assertEqual(list(row.keys()), list(reference.keys()))
        for name in row.keys():
            np.testing.assert_array_equal(row[name], reference[name], strict=True)


class OnnxRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models = tempfile.TemporaryDirectory()
        cls.addClassCleanup(models.cleanup)
        out = Path(models.name) / "tiny models"
        subprocess.run([sys.executable, EXAMPLES / "onnxrt/generate.py", out], check=True)
        cls.model = out / "baseline.onnx"
        cls.changed = out / "changed.onnx"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.inputs = self.work / "inputs.json"
        self.outputs = self.work / "outputs.json"

    def call(self, *args, status=0):
        result = invoke(*args, "--threads", "1")
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        if status == 2:
            self.assertIn("error:", result.stderr)
            return result.stderr
        self.assertEqual(result.stderr, "")
        return result.stdout

    def test_metadata_preserves_symbolic_order_and_generation_contract(self):
        path = self.work / "meta.json"
        info = json.loads(
            self.call("inspect", "model", self.model, "--json", "--save-input-metadata", path)
        )
        self.assertEqual(json.loads(path.read_text()), {"inputs": info["inputs"]})
        sess = session(self.model)
        for label, ports in [("inputs", sess.get_inputs()), ("outputs", sess.get_outputs())]:
            self.assertEqual(
                info[label],
                [dict(name=port.name, dtype="float32", shape=port.shape) for port in ports],
            )
        res = invoke("data", "generate", path, "--dim", "batch", "5", "--output", self.inputs)
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(self.call("run", self.model, "--load-inputs", self.inputs, "--json"))
        self.assertEqual(
            data["runners"][0]["iterations"][0]["outputs"]["tensors"][0]["shape"], [5, 2]
        )

    def test_directory_replay_combines_numpy_and_json_in_filename_order(self):
        model = self.work / "array.onnx"
        identities(model, [("array", TensorProto.FLOAT, [2])])
        data = self.work / "inputs"
        data.mkdir()
        np.savez(data / "03.npz", array=np.array([3, 30], dtype=np.float32))
        np.save(data / "01.npy", np.array([1, 10], dtype=np.float32))
        (data / "02.json").write_text(
            json.dumps(
                {
                    "tensors": [
                        {"name": "array", "dtype": "float32", "shape": [2], "data": [2, 20]}
                    ]
                }
            )
        )
        (data / ".hidden.npy").write_bytes(b"bad")
        (data / "log.txt").write_text("not a sample")
        result = json.loads(self.call("run", model, "--load-inputs", data, "--json"))
        rows = result["runners"][0]["iterations"]
        self.assertEqual(
            [row["outputs"]["tensors"][0]["data"] for row in rows],
            [[1, 10], [2, 20], [3, 30]],
        )

    def test_generated_data_and_every_output_match_polygraphy(self):
        upstream_path = self.work / "oracle.json"
        runner = OnnxrtRunner(session(self.model), name="cpu")
        metadata = TensorMetadata().add("x", np.float32, (3, 2))
        data = DataLoader(seed=42, iterations=7, input_metadata=metadata, val_range=(-3, 2))
        ref = Comparator.run([runner], data, warm_up=2, save_inputs_path=str(upstream_path))
        for streaming in [False, True]:
            with self.subTest(streaming=streaming):
                inputs = self.work / f"inputs-{streaming}.json"
                outputs = self.work / f"outputs-{streaming}.json"
                self.call(
                    "run",
                    self.model,
                    "--onnxrt",
                    "--name",
                    "cpu",
                    "--iterations",
                    "7",
                    "--seed",
                    "42",
                    "--range",
                    "-3",
                    "2",
                    "--dim",
                    "batch",
                    "3",
                    "--save-inputs",
                    inputs,
                    "--save-outputs",
                    outputs,
                    "--polygraphy",
                    *(["--stream"] if streaming else ["--warm-up", "2"]),
                )
                if streaming:
                    actual_inputs = [load_json(str(f)) for f in sorted(inputs.iterdir())]
                    actual_outputs = [
                        load_json(str(f))["cpu"][0] for f in sorted(outputs.iterdir())
                    ]
                else:
                    actual_inputs = load_json(str(inputs))
                    actual_outputs = load_json(str(outputs))["cpu"]
                compare_rows(self, actual_inputs, load_json(str(upstream_path)))
                compare_rows(self, actual_outputs, ref["cpu"])
                self.assertTrue(all(r.runtime >= 0 for r in actual_outputs))
                self.assertTrue(
                    json.loads(
                        self.call(
                            "run",
                            self.model,
                            "--name",
                            "new",
                            "--load-inputs",
                            inputs,
                            "--load-outputs",
                            outputs,
                            "--json",
                            *(["--stream"] if not streaming else []),
                        )
                    )["passed"]
                )

    def test_compare_and_recheck_an_actual_regression(self):
        report = self.work / "accuracy.json"
        args = [
            "run",
            self.model,
            self.changed,
            "--name",
            "baseline",
            "--name",
            "changed",
            "--iterations",
            "3",
            "--metric",
            "l2",
            "--threshold",
            "0.01",
            "--json",
        ]
        online = json.loads(
            self.call(
                *args,
                "--save-outputs",
                self.outputs,
                "--save-accuracy-results",
                report,
                status=1,
            )
        )
        self.assertEqual(online["first_failure"], "y")
        self.assertEqual(online["pairs"][0]["mismatched"], 3)
        self.assertEqual(json.loads(self.call(*args, "--stream", status=1)), online)
        offline = invoke(
            "--runs", self.outputs, "--metric", "l2", "--threshold", "0.01", "--json"
        )
        self.assertEqual(offline.returncode, 1, offline.stderr)
        self.assertEqual(json.loads(offline.stdout), online)
        self.assertEqual(invoke("check", "accuracy", report, "--threshold", "1").returncode, 0)

    def test_live_runner_precedes_each_saved_file_in_both_modes(self):
        changed = self.work / "changed.json"
        self.call(
            "run",
            self.model,
            "--name",
            "reference",
            "--shape",
            "x",
            "4,2",
            "--iterations",
            "3",
            "--save-input-data",
            self.inputs,
            "--save-results",
            self.outputs,
            "--polygraphy",
        )
        self.call(
            "run",
            self.changed,
            "--name",
            "changed",
            "--load-input-data",
            self.inputs,
            "--save-outputs",
            changed,
        )
        flags = [
            "--name",
            "live",
            "--load-inputs",
            self.inputs,
            "--compare",
            "distance_metrics",
            "--cosine-similarity-threshold",
            "-1",
            "--json",
        ]
        cached = json.loads(
            self.call(
                "run",
                self.model,
                "--load-results",
                self.outputs,
                changed,
                *flags,
                status=1,
            )
        )
        # Retain the legacy spelling with the live model after a saved result.
        streamed = json.loads(
            self.call(
                "run",
                "--load-outputs",
                self.outputs,
                self.model,
                "--load-outputs",
                changed,
                "--stream",
                *flags,
                status=1,
            )
        )
        self.assertEqual(streamed, cached)
        l2, cosine = cached["comparisons"]
        self.assertTrue(cosine["passed"])
        self.assertEqual(
            [(p["reference"], p["actual"], p["matched"]) for p in l2["pairs"]],
            [("live", "reference", 3), ("reference", "changed", 0)],
        )
        restored = invoke(
            "run", "--load-outputs", self.outputs, changed, "--metric", "l2", "--json"
        )
        self.assertEqual(restored.returncode, 1, restored.stderr)
        pair = json.loads(restored.stdout)["pairs"][0]
        self.assertEqual(pair["iterations"], l2["pairs"][1]["iterations"])

    def test_postprocess_prints_indices_and_saves_original_model_outputs(self):
        raw = self.work / "unranked.json"
        flags = ["--postprocess", "y:top-1"]
        output = json.loads(
            self.call(
                "run",
                self.model,
                "--iterations",
                "3",
                "--shape",
                "x",
                "4,2",
                "--save-outputs",
                raw,
                "--json",
                *flags,
            )
        )
        values = json.loads(raw.read_text())["runners"][0]["iterations"]
        for printed, original in zip(output["runners"][0]["iterations"], values, strict=True):
            ranks, total = printed["outputs"]["tensors"]
            scores, saved_total = original["outputs"]["tensors"]
            self.assertEqual(
                (scores["name"], scores["shape"], scores["dtype"]), ("y", [4, 2], "float32")
            )
            self.assertEqual(
                (ranks["name"], ranks["shape"], ranks["dtype"]), ("y", [4, 1], "int32")
            )
            self.assertEqual(total, saved_total)
            self.assertEqual(printed["runtime"], original["runtime"])
            self.assertEqual(
                ranks["data"], np.array(scores["data"]).reshape(4, 2).argmax(axis=1).tolist()
            )
        for stream in (False, True):
            report = json.loads(
                self.call(
                    "run",
                    self.model,
                    "--load-outputs",
                    raw,
                    "--iterations",
                    "3",
                    "--shape",
                    "x",
                    "4,2",
                    *(["--stream"] if stream else []),
                    "--compare",
                    "l2",
                    "simple",
                    "--json",
                    *flags,
                )
            )
            self.assertTrue(report["passed"])
            for result in report["comparisons"]:
                self.assertEqual(result["pairs"][0]["matched"], 3)

    def test_output_limits_around_live_paths_keep_both_models(self):
        changed = self.work / "model:2.onnx"
        changed.write_bytes(self.changed.read_bytes())
        flags = [
            "run",
            "--abs-tol",
            "0",
            "y:0.13",
            self.model,
            "--rel-tol",
            "0",
            changed,
            "--check-error-stat",
            "max",
            "sum:mean",
            "--iters",
            "2",
            "--json",
        ]
        for mode in [[], ["--stream"], ["--use-subprocess"]]:
            with self.subTest(mode=mode):
                failed = json.loads(self.call(*flags, *mode, status=1))
                self.assertEqual(failed["first_failure"], "sum")
                self.assertEqual(failed["pairs"][0]["mismatched"], 2)
                passed = json.loads(self.call(*flags, *mode, "--atol-for", "sum", "0.26"))
                self.assertEqual(passed["pairs"][0]["matched"], 2)

    def test_multiple_criteria_agree_for_cached_streaming_and_output_replay(self):
        options = [
            "--json",
            "--l2-threshold",
            "0.01",
            "--cosine-similarity-threshold",
            "-1",
            "--compare",
            "distance_metrics",
            "simple",
        ]
        args = ["run", self.model, self.changed, "--iterations", "3"]
        expected = None
        for stream in (False, True):
            path = self.work / ("parts" if stream else "outputs.json")
            online = json.loads(
                self.call(
                    *args,
                    *(["--stream"] if stream else []),
                    "--save-outputs",
                    path,
                    *options,
                    status=1,
                )
            )
            self.assertEqual(online["criteria"], ["l2", "cosine_similarity", "simple"])
            self.assertEqual([r["passed"] for r in online["comparisons"]], [False, True, False])
            self.assertEqual([r["pairs"][0]["total"] for r in online["comparisons"]], [3] * 3)
            if expected is not None:
                self.assertEqual(online, expected)
            expected = online
            replay = invoke("--runs", path, *options)
            self.assertEqual(replay.returncode, 1, replay.stderr)
            self.assertEqual(json.loads(replay.stdout), online)
            if stream:
                self.assertEqual(len(list(path.glob("*.json"))), 3)
            else:
                runs = json.loads(path.read_text())["runners"]
                self.assertEqual([len(r["iterations"]) for r in runs], [3, 3])

    def test_match_renamed_transpose_live_streamed_and_replayed(self):
        # Two real sessions expose the same image with different names
        # and memory layouts. Keep the original outputs in the run file.
        left, right = self.work / "nhwc.onnx", self.work / "nchw.onnx"
        identities(left, [("x", TensorProto.FLOAT, [1, 2, 4, 3])])
        port = helper.make_tensor_value_info
        output = "head/X_OUT:0"
        graph = helper.make_graph(
            [helper.make_node("Transpose", ["x"], [output], perm=[0, 3, 1, 2])],
            "transpose",
            [port("x", TensorProto.FLOAT, [1, 2, 4, 3])],
            [port(output, TensorProto.FLOAT, [1, 3, 2, 4])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )
        checker.check_model(model)
        save_model(model, right)
        run = [
            "run",
            left,
            right,
            "--name",
            "ref",
            "--name",
            "candidate",
            "--iterations",
            "3",
            "--json",
        ]
        flags = [
            "--match-outputs",
            "polygraphy",
            "--no-shape-check",
            "--rtol",
            "0",
            "--atol",
            "0",
        ]
        self.call(*run, status=1)
        self.call(*run, "--match-output", "x_out", output, status=1)
        result = json.loads(
            self.call(*run, *flags, "--save-outputs", self.outputs, "--polygraphy")
        )
        self.assertEqual(result["pairs"][0]["matched"], 3)
        self.assertEqual(result, json.loads(self.call(*run, *flags, "--stream")))
        offline = invoke("--runs", self.outputs, *flags, "--json")
        self.assertEqual(offline.returncode, 0, offline.stderr)
        self.assertEqual(result, json.loads(offline.stdout))
        saved = load_json(str(self.outputs))
        for a, b in zip(saved["ref"], saved["candidate"], strict=True):
            np.testing.assert_array_equal(a["x_out"], b[output].transpose(0, 2, 3, 1))

    def test_reordered_inputs_scalar_empty_and_numeric_types(self):
        model = self.work / "标量.onnx"
        types = [
            "uint8",
            "int8",
            "int16",
            "uint16",
            "int32",
            "uint32",
            "int64",
            "uint64",
            "float16",
            "float32",
            "float64",
            "bool",
        ]
        data = {t: np.array([0, 1, 1], dtype=t) for t in types}
        data["标量"] = np.array(-99.75, dtype=np.float32)
        data["empty"] = np.empty((0, 8), dtype=np.float64)
        specs = [
            (key, helper.np_dtype_to_tensor_dtype(a.dtype), a.shape) for key, a in data.items()
        ]
        identities(model, specs)
        save_json([dict(reversed(data.items()))], str(self.inputs))
        self.call(
            "run",
            model,
            "--load-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            "--polygraphy",
        )
        row = load_json(str(self.outputs))["onnxrt-0"][0]
        compare_rows(self, [row], [{k + "_out": v for k, v in data.items()}])

    def test_validation_checks_runtime_values(self):
        save_json([{"x": np.array([[np.nan, np.inf]], dtype=np.float32)}], str(self.inputs))
        args = ["run", self.model, "--load-inputs", self.inputs, "--validate", "--json"]
        report = json.loads(self.call(*args, "--check-inf", status=1))
        check = report["checks"][0]["report"]["checks"][0]
        self.assertEqual((check["inf_count"], check["nan_count"]), (1, 1))
        self.assertTrue(json.loads(self.call(*args, "--no-check-nan"))["passed"])

    def test_joint_run_keeps_raw_outputs_and_replays_the_same_checks(self):
        model = self.work / "identity.onnx"
        identities(model, [("x", TensorProto.FLOAT, [2])])
        feeds = [{"x": np.array([x, 1], dtype=np.float32)} for x in (1, np.inf, 3)]
        save_json(feeds, str(self.inputs))
        flags = ["--validate", "--compare", "simple", "--equal-inf", "--json"]
        for extra in ([], ["--stream"]):
            path = self.work / "parts" if extra else self.outputs
            args = ["run", model, model, "--load-inputs", self.inputs, *extra]
            result = json.loads(self.call(*args, *flags, "--save-outputs", path, status=1))
            self.assertTrue(result["accuracy"]["passed"])
            self.assertFalse(result["validation"]["passed"])
            self.assertEqual(result["validation"]["checks"][2]["iteration"], 1)
            replay = invoke("run", "--load-outputs", path, *flags)
            self.assertEqual(replay.returncode, 1, replay.stderr)
            self.assertEqual(json.loads(replay.stdout), result)
            ranked = json.loads(self.call(*args, *flags, "--postprocess", "top-1"))
            self.assertTrue(ranked["passed"])
        self.call("run", model, *flags, "--save-outputs", self.work / "bad.json", status=2)
        self.assertFalse((self.work / "bad.json").exists())

    def test_indexed_input_and_output_replay(self):
        model = self.work / "identity.onnx"
        identities(model, [("x", TensorProto.FLOAT, ["n"])])
        arrays = [np.arange(17000 + i, dtype=np.float32) for i in range(4)]
        for path, key in [(self.inputs, "x"), (self.outputs, "x_out")]:
            runs = RunResults()
            runs.add([{key: a} for a in arrays], runner_name="recorded")
            runs.save(str(path))
            self.assertGreater(path.stat().st_size, 262144)
        args = [
            "run",
            model,
            "--name",
            "current",
            "--load-inputs",
            self.inputs,
            "--load-outputs",
            self.outputs,
            "--json",
        ]
        cached = json.loads(self.call(*args))
        self.assertEqual(cached["pairs"][0]["matched"], 4)
        self.assertEqual(json.loads(self.call(*args, "--stream")), cached)

        # A fail-fast verdict skips later files but still detects damage in
        # the active file, even when that file is read in several ranges.
        changed = arrays[0].copy()
        changed[0] = -1.0
        bad = RunResults()
        bad.add([{"x_out": a} for a in [changed, *arrays[1:]]], runner_name="recorded")
        bad.save(str(self.outputs))
        short = json.loads(self.call(*args, "--stream", "--fail-fast", status=1))
        self.assertTrue(short["stopped_early"])
        self.assertEqual(short["first_iteration"], 0)
        doc = json.loads(self.outputs.read_text())
        doc["lst"][0][1][-1]["runtime"] = -1
        self.outputs.write_text(json.dumps(doc))
        reason = self.call(*args, "--stream", "--fail-fast", status=2)
        self.assertIn("iteration 3", reason)
        self.assertIn("outputs.json", reason)

    def test_feed_list_replay_keeps_order_and_validates_the_active_file(self):
        model = self.work / "identity-feeds.onnx"
        identities(model, [("x", TensorProto.FLOAT, ["n"])])
        arrays = [np.arange(17000 + i, dtype=np.float32) + i for i in range(5)]
        save_json([{"x": values} for values in arrays], str(self.inputs))
        save_json([{"x_out": values} for values in arrays], str(self.outputs))
        native = self.work / "native-feeds.json"
        converted = invoke("data", "convert", self.inputs, "-o", native)
        self.assertEqual(converted.returncode, 0, converted.stderr)
        flags = ["run", model, "--name", "current", "--load-outputs", self.outputs, "--json"]
        for feeds in (self.inputs, native):
            self.assertGreater(feeds.stat().st_size, 262144)
            args = [*flags, "--load-inputs", feeds]
            expected = json.loads(self.call(*args))
            self.assertEqual(expected["pairs"][0]["matched"], 5)
            self.assertEqual(json.loads(self.call(*args, "--stream")), expected)
        changed = json.loads(self.outputs.read_text())
        changed[0] = changed[1]
        self.outputs.write_text(json.dumps(changed))
        args = [*flags, "--load-inputs", self.inputs, "--stream", "--fail-fast"]
        early = json.loads(self.call(*args, status=1))
        self.assertTrue(early["stopped_early"])
        broken = json.loads(self.inputs.read_text())
        broken[-1]["x"]["array"] = "!"
        self.inputs.write_text(json.dumps(broken))
        error = self.call(*args, status=2)
        self.assertIn("input iteration 4", error)
        self.assertIn(self.inputs.name, error)

    def test_fail_fast_never_opens_a_late_broken_sample(self):
        feeds = self.work / "feeds"
        feeds.mkdir()
        save_json({"x": np.array([[1, 2]], dtype=np.float32)}, str(feeds / "1.json"))
        (feeds / "2.json").write_text("broken")
        args = ["run", self.model, self.changed, "--stream", "--load-inputs", feeds, "--json"]
        online = json.loads(
            self.call(*args, "--fail-fast", "--save-outputs", self.outputs, status=1)
        )
        self.assertTrue(online["stopped_early"])
        self.assertEqual(len(list(self.outputs.iterdir())), 1)
        self.call(*args, status=2)

    def test_incompatible_runs_and_invalid_requests(self):
        self.call("run", self.model, "--iterations", "2", "--save-outputs", self.outputs)
        for opts in [
            ("--stream", "--warm-up", "2"),
            ("--load-inputs", self.inputs, "--seed", "3"),
            ("--load-outputs", self.outputs),
            ("--load-outputs", self.outputs, "--stream"),
            ("--device", "1"),
            ("--optimization", "bad"),
            ("--threads", "-1"),
            ("--provider", "missing"),
            ("--atol", "0.5"),
            ("--shape", "x", "4,3"),
            ("--name", "one", "--name", "two"),
            ("--save-inputs", self.inputs, "--save-outputs", self.inputs),
        ]:
            with self.subTest(options=opts):
                self.call("run", self.model, *opts, status=2)
        save_json([{"x": np.zeros((2, 2), dtype=np.float64)}], str(self.inputs))
        self.assertIn(
            "expected float32, got float64",
            self.call("run", self.model, "--load-inputs", self.inputs, status=2),
        )

    def test_no_overwrite_and_no_silent_provider_or_library_fallback(self):
        self.outputs.write_text("keep")
        self.call("run", self.model, "--save-outputs", self.outputs, status=2)
        self.assertEqual(self.outputs.read_text(), "keep")
        self.call("run", self.model, "--save-outputs", self.work, "--stream", status=2)
        self.call("run", self.outputs, status=2)
        text_model = self.work / "string.onnx"
        identities(text_model, [("input", TensorProto.STRING, [3])])
        self.assertIn("unsupported", self.call("run", text_model, status=2))
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            self.assertIn(
                "CUDAExecutionProvider",
                self.call("run", self.model, "--provider", "cuda", status=2),
            )
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.work / "missing")):
            self.call("run", self.model, status=2)
            self.assertEqual(
                invoke("inspect", "data", EXAMPLES / "regression/pass.json").returncode, 0
            )

    def test_repeat_one_model_across_providers(self):
        result = json.loads(
            self.call(
                "run",
                self.model,
                "--provider",
                "cpu",
                "--provider",
                "CPUExecutionProvider",
                "--name",
                "ref",
                "--name",
                "test",
                "--json",
            )
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["pairs"][0]["reference"], "ref")
        self.call(
            "run",
            self.model,
            self.model,
            "--provider",
            "cpu",
            "--provider",
            "cpu",
            "--provider",
            "cpu",
            status=2,
        )
        self.call(
            "inspect", "model", self.model, "--provider", "cpu", "--provider", "cpu", status=2
        )

    def test_memory_example_preserves_the_first_output_across_calls(self):
        from cli_support import ROOT

        example = ROOT / "_build/native/release/build/examples/onnxrt/onnxrt.exe"
        for args in [[], ["--packed"]]:
            value = json.loads(subprocess.check_output([example, *args], text=True))
            self.assertEqual(
                value["tensors"],
                [{"name": "y", "shape": [2, 2], "dtype": "float32", "data": [0, 2, 3, 0]}],
            )
