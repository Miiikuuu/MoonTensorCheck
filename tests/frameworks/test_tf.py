# SPDX-License-Identifier: Apache-2.0
"""Test tf.compat.v1 graph sessions, exports and Polygraphy replay."""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
from fw_support import BINDINGS, EXACT, FACTORY, FrameworkCase, invalid, invoke, report


class TensorFlow(FrameworkCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        invoke(sys.executable, Path(__file__).with_name("tf_fixtures.py"), cls.data)
        cls.model = cls.data / "model.pb"

    def test_export_matches_polygraphy_and_saved_tensors(self):
        for opset, extra in [(11, []), (17, ["--opset", "17", "--no-tf2onnx-optimize"])]:
            with self.subTest(opset=opset):
                dest = self.root / f"export-{opset}.onnx"
                reference = self.data / f"poly-{opset}.onnx"
                summary = report(
                    "convert",
                    "--tf",
                    self.model,
                    "--tf-outputs",
                    "y:0",
                    "sum:0",
                    *extra,
                    "--verify",
                    "-o",
                    dest,
                )
                self.assertEqual(summary["opset"], opset)
                self.assertEqual(summary["optimize"], opset == 11)
                self.assertEqual([p["name"] for p in summary["inputs"]], ["x:0"])
                self.assertEqual([p["name"] for p in summary["outputs"]], ["y:0", "sum:0"])
                actual, expected = onnx.load(dest), onnx.load(reference)
                onnx.checker.check_model(actual, full_check=True)
                self.assertEqual(
                    [n.op_type for n in actual.graph.node],
                    [n.op_type for n in expected.graph.node],
                )
                self.assertEqual({o.domain: o.version for o in actual.opset_import}[""], opset)
                comparison = report(
                    "run",
                    reference,
                    dest,
                    "--load-inputs",
                    self.data / "feeds",
                    "--stream",
                    *EXACT,
                )
                self.matched(comparison, 3)
                rows = report("run", dest, "--load-inputs", self.data / "feeds")["runners"][0][
                    "iterations"
                ]
                for i, row in enumerate(rows):
                    with np.load(self.data / f"expected-{i}.npz") as original:
                        for tensor in row["outputs"]["tensors"]:
                            values = np.array(tensor["data"]).reshape(tensor["shape"])
                            np.testing.assert_array_equal(values, original[tensor["name"]])

    def test_export_aliases_saved_model_keras_and_checkpoint(self):
        for path, args in [
            (self.model, BINDINGS),
            (self.data / "model.keras", []),
            (self.data / "export", ["--tf-signature", "predict"]),
            (self.data / "weights", ["--ckpt", "demo", *BINDINGS]),
        ]:
            with self.subTest(model=path):
                dest = self.root / (path.name + ".onnx")
                info = report(
                    "convert", "--tf", path, *args, "--opset", "17", "-o", dest, "--verify"
                )
                self.assertEqual([t["name"] for t in info["inputs"]], ["x"])
                self.assertEqual({t["name"] for t in info["outputs"]}, {"sum", "y"})
                result = report(
                    "run",
                    self.reference,
                    dest,
                    "--input-shapes",
                    "x:[5,2]",
                    "--iterations",
                    "4",
                    "--range",
                    "-2",
                    "2",
                    *EXACT,
                )
                self.matched(result, 4)

    def test_export_with_external_weights_and_conflict_rollback(self):
        dest = self.root / "external.onnx"
        archive = self.root / "params.bin"
        args = [
            "convert",
            "--tf",
            self.data / "model.keras",
            "--opset",
            "17",
            "-o",
            dest,
            "--save-external-data",
            archive.name,
            "--external-data-size-threshold",
            "0",
            "--verify",
        ]
        archive.write_bytes(b"existing")
        invalid(*args)
        self.assertFalse(dest.exists())
        self.assertEqual(archive.read_bytes(), b"existing")
        archive.unlink()
        report(*args)
        source = onnx.load(dest, load_external_data=False)
        self.assertTrue(any(t.external_data for t in source.graph.initializer))
        onnx.checker.check_model(str(dest), full_check=True)
        replay = report(
            "run",
            self.reference,
            dest,
            "--input-shapes",
            "x:[7,2]",
            "--iterations",
            "3",
            *EXACT,
        )
        self.matched(replay, 3)

    def test_export_graph_edits_and_failed_exports(self):
        output = self.root / "select.onnx"
        result = report(
            "convert",
            "--tf",
            self.model,
            *BINDINGS,
            "--onnx-outputs",
            "y",
            "--cleanup",
            "--verify",
            "--convert-to",
            "onnx",
            "-o",
            output,
        )
        self.assertEqual([p["name"] for p in result["outputs"]], ["y"])
        self.assertEqual([n.op_type for n in onnx.load(output).graph.node], ["Relu"])
        original = output.read_bytes()
        self.assertIn("exists", invalid("convert", "--tf", self.model, "-o", output))
        self.assertEqual(output.read_bytes(), original)
        dest = self.root / "invalid.onnx"
        for args, match in [
            (["--opset", "1000"], "opset"),
            (["--tf-outputs", "bad:0"], "bad"),
            (["--tf-inputs", "out=x:0", "--tf-outputs", "out=y:0"], "alias"),
            (["--tf-outputs", "a=y:0", "b=y:0"], "aliases"),
            (["--tf-outputs", "y:0=sum:0"], "conflicts"),
        ]:
            with self.subTest(args=args):
                reason = invalid("convert", "--tf", self.model, *args, "-o", dest)
                self.assertIn(match, reason)
                self.assertFalse(dest.exists())

    def test_polygraphy_tf_runner_dynamic_inputs_and_timeline(self):
        traces = self.root / "traces"
        result = report(
            "run",
            "--tf",
            self.model,
            "--tf-outputs",
            "y:0",
            "sum:0",
            "--load-inputs",
            self.data / "feeds",
            "--save-timeline",
            traces,
        )
        self.assertEqual(len(list(traces.iterdir())), 3)
        iterations = result["runners"][0]["iterations"]
        self.assertEqual(len(iterations), 3)
        for i, step in enumerate(iterations):
            timeline = json.loads((traces / f"run-{i}").read_text())
            self.assertTrue(timeline["traceEvents"])
            self.assertGreater(step["runtime"], 0)
            actual = step["outputs"]["tensors"]
            self.assertEqual([t["name"] for t in actual], ["y:0", "sum:0"])
            with np.load(self.data / f"expected-{i}.npz") as oracle:
                for port in actual:
                    value = np.array(port["data"]).reshape(port["shape"])
                    np.testing.assert_array_equal(value, oracle[port["name"]])

    def test_frozen_graph_input_contract_layerwise_and_save(self):
        feed = self.root / "signature.json"
        logs = self.root / "logs"
        graph = self.root / "optimized.pb"
        info = report(
            "inspect",
            "model",
            "--tf",
            self.model,
            *BINDINGS,
            "--freeze-graph",
            "--save-input-metadata",
            feed,
            "--save-pb",
            graph,
            "--save-tensorboard",
            logs,
        )
        self.assertEqual(info["device"], "cpu")
        self.assertEqual(info["input_bindings"], {"x": "x:0"})
        self.assertEqual(info["output_bindings"], {"y": "y:0", "sum": "sum:0"})
        self.assertEqual(json.loads(feed.read_text())["inputs"][0]["shape"], [-1, 2])
        self.assertTrue(list(logs.glob("events.*")))
        checked = report(
            "run",
            self.reference,
            "--tf",
            graph,
            *BINDINGS,
            "--input-shapes",
            "x:[12,2]",
            "--iterations",
            "3",
            "--range",
            "-2",
            "2",
            *EXACT,
        )
        self.matched(checked, 3)
        all_layers = report("inspect", "model", "--tf", self.model, "--tf-outputs", "*")
        self.assertEqual(
            set(all_layers["output_bindings"]),
            {"x:0", "y:0", "sum/reduction_indices:0", "sum:0"},
        )

    def test_stream_cross_framework_and_replay_all_outputs(self):
        common = ["run", self.reference, "--pyt", FACTORY, "--tf", self.model, *BINDINGS]
        result = report(
            *common,
            "--name",
            "onnx",
            "--name",
            "torch",
            "--name",
            "tf",
            "--iterations",
            "4",
            "--dim",
            "batch",
            "4",
            "--warm-up",
            "1",
            "--range",
            "-3",
            "3",
            "--save-inputs",
            self.inputs,
            "--save-outputs",
            self.outputs,
            *EXACT,
        )
        self.matched(result, 4, 2)
        self.assertEqual([p["actual"] for p in result["pairs"]], ["torch", "tf"])
        self.matched(report(*common, "--stream", "--load-inputs", self.inputs, *EXACT), 4, 2)
        self.matched(report("--runs", self.outputs, *EXACT), 4, 2)

    def test_keras_saved_model_and_checkpoint(self):
        for source in [
            [self.data / "model.keras"],
            [self.data / "export", "--tf-signature", "predict"],
            [self.data / "weights", "--ckpt", "demo", *BINDINGS],
        ]:
            with self.subTest(source=source):
                result = report(
                    "run",
                    self.reference,
                    "--tf",
                    *source,
                    "--dim",
                    "batch",
                    "11",
                    "--range",
                    "-2",
                    "2",
                    "--iterations",
                    "2",
                    *EXACT,
                )
                self.matched(result, 2)

    def test_refuse_invalid_bindings_and_artifact_overwrite(self):
        args = ["inspect", "model", "--tf", self.model]
        for flags in [
            ["--tf-inputs", "x=x:0", "x=y:0"],
            ["--gpu-memory-fraction", "1.1"],
            ["--tf-device", "tpu"],
            ["--tf-threads", "0"],
            ["--save-timeline", self.root],
            ["--tf-signature", "predict"],
            ["--tf-format", "checkpoint", "--ckpt", "../demo"],
            ["--tf-outputs", "missing:0"],
            ["--tf-format", "unsupported"],
        ]:
            invalid(*args, *flags)
        self.outputs.write_bytes(b"protected")
        invalid(*args, "--save-pb", self.outputs)
        self.assertEqual(self.outputs.read_bytes(), b"protected")
        pb = self.root / "no-partial.pb"
        invalid(*args, "--save-pb", pb, "--save-tensorboard", self.root)
        self.assertFalse(pb.exists())
