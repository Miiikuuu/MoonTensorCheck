# SPDX-License-Identifier: Apache-2.0
"""Saved TensorRT networks are viewable without TensorRT, CUDA or Python ONNX."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import EXAMPLES, invoke

FORMAT = "onnx-like-trt-network"


class NetworkSnapshot(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.network = self.root / "network.json"
        sample = EXAMPLES / "trt/network.json"
        self.network.write_bytes(sample.read_bytes())
        self.output = self.root / "view.onnx"
        self.args = ["convert", self.network, "--convert-to", FORMAT, "-o", self.output]
        missing = str(self.root / "absent")
        environment = patch.dict(
            os.environ,
            MTC_TRT_BRIDGE=missing,
            MTC_CUDA_RUNTIME=missing,
            MTC_ONNXRUNTIME_LIBRARY=missing,
        )
        environment.start()
        self.addCleanup(environment.stop)

    def call(self, *args, status=0):
        result = invoke(*args)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout if not status else result.stderr

    def test_visualize_local_snapshot_and_preserve_outputs(self):
        result = json.loads(self.call(*self.args, "--json"))
        self.assertEqual(
            result, {"format": FORMAT, "name": "score", "layers": 2, "visualization_only": True}
        )
        html = self.root / "network.html"
        model = json.loads(
            self.call(
                "inspect",
                "model",
                self.output,
                "--graph",
                "--show",
                "attrs",
                "--json",
                "--save-visual",
                html,
            )
        )
        self.assertEqual(model["inputs"][0]["shape"], [-1, 4])
        self.assertEqual([v["name"] for v in model["outputs"]], ["best", "index"])
        self.assertEqual(model["outputs"][1]["dtype"], "int32")
        first, second = model["nodes"]
        self.assertEqual(first["op"], "ACTIVATION")
        self.assertEqual(second["op"], "TOPK")
        self.assertEqual(second["inputs"], first["outputs"])
        attrs = {a["name"]: a["value"] for a in second["attributes"]}
        self.assertEqual(attrs, {"op": "MAX", "axes": 2, "k": 1})
        self.assertIn("TOPK", html.read_text())
        data = self.output.read_bytes()
        self.assertIn(b"Visualization only", data)
        self.call(*self.args, status=2)
        self.assertEqual(self.output.read_bytes(), data)

    def test_invalid_descriptions_leave_no_output(self):
        for text in ("[", "{}", '{"layers":[],"layers":[]}'):
            self.network.write_text(text)
            self.call(*self.args, status=2)
            self.assertFalse(self.output.exists())
        for changes in [
            {"inputs": ["unknown"]},
            {"outputs": [{"name": "relu_out", "shape": [-2], "dtype": "float32"}]},
            {"outputs": [{"name": "relu_out", "shape": [1], "dtype": "invalid"}]},
            {"attributes": {"unsupported": {"key": 1}}},
        ]:
            info = json.loads((EXAMPLES / "trt/network.json").read_text())
            info["layers"][0].update(changes)
            self.network.write_text(json.dumps(info))
            self.call(*self.args, status=2)
            self.assertFalse(self.output.exists())

    def test_do_not_ignore_parser_or_builder_options(self):
        for args in [
            ["--fp16"],
            ["--load-inputs", "file.json"],
            ["--device", "0"],
            ["--plugins", "unused.so"],
            ["--trt-outputs", "best"],
            ["--trt-exclude-outputs", "index"],
            ["--trt-outputs-by-type", "TOPK"],
            ["--input-shapes", "scores:[4,4]"],
            ["--save-timing-cache", self.root / "cache"],
        ]:
            with self.subTest(args=args):
                self.call(*self.args, *args, status=2)
                self.assertFalse(self.output.exists())
        self.assertIn(FORMAT, self.call("convert", "--help"))
        self.assertIn("visualization", self.call("convert", "--convert-to", FORMAT, "--help"))

    def test_selection_requires_a_live_network(self):
        error = self.call(
            "run",
            "input.onnx",
            "--trt",
            "--onnx-outputs",
            "a",
            "--trt-outputs",
            "b",
            status=2,
        )
        self.assertIn("requires an ONNX runner", error)
        for args in [
            ["inspect", "model", "sample.engine", "--trt-outputs", "x"],
            ["inspect", "capability", "sample.onnx", "--trt-outputs", "x"],
            ["inspect", "runtime", "--trt", "--trt-exclude-outputs", "*"],
            ["run", "sample.engine", "--trt-outputs", "*"],
            ["run", "sample.onnx", "--onnxrt", "--trt-outputs-by-type", "ACTIVATION"],
            ["convert", "x.onnx", "-o", self.root / "a.rtx", "--trt-outputs", "x"],
            ["convert", "x.onnx", "-o", self.root / "a.engine", "--trt-outputs"],
            [
                "convert",
                "x.onnx",
                "-o",
                self.root / "a.engine",
                "--trt-outputs",
                "p",
                "--trt-outputs-by-type",
                "TOPK",
            ],
        ]:
            with self.subTest(args=args):
                self.assertNotIn("cannot load TensorRT module", self.call(*args, status=2))
        self.assertIn("--trt-outputs", self.call("run", "--help"))
        self.assertIn(
            "--trt-outputs-by-type", self.call("convert", "--convert-to", "trt", "--help")
        )
