# SPDX-License-Identifier: Apache-2.0

"""Small ONNX fixtures shared by model inspection and graph surgery tests."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from cli_support import EXAMPLES, invoke

FP = TensorProto.FLOAT
port = helper.make_tensor_value_info
node = helper.make_node


def graph(nodes, inputs, outputs, weights=(), name="example"):
    return helper.make_model(
        helper.make_graph(nodes, name, inputs, outputs, weights),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )


def polygraphy(*args):
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "from polygraphy.tools import main; raise SystemExit(main())",
            *args,
            "--silent",
        ],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )


def execute(path, feeds):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"]).run(
        None, feeds
    )


class GraphCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        models = tempfile.TemporaryDirectory()
        cls.addClassCleanup(models.cleanup)
        out = Path(models.name) / "models"
        subprocess.run([sys.executable, EXAMPLES / "onnxrt/generate.py", out], check=True)
        cls.baseline = out / "baseline.onnx"
        cls.changed = out / "changed.onnx"

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model.onnx"
        self.output = self.root / "out.onnx"

    def save(self, model, check=True):
        if check:
            onnx.checker.check_model(model)
        onnx.save(model, self.model)
        return self.model

    def call(self, *args, status=0):
        res = invoke(*args)
        self.assertEqual(res.returncode, status, f"{args!r}\n{res.stderr}\n{res.stdout}")
        if status == 2:
            self.assertIn("error:", res.stderr)
            return res.stderr
        return res.stdout

    def report(self, *args, status=0):
        return json.loads(self.call(*args, "--json", status=status))
