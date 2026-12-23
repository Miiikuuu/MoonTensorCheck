# SPDX-License-Identifier: Apache-2.0

"""Run editable ONNX templates and the upstream GraphSurgeon template."""

import shutil
import subprocess
import sys

import numpy as np
import onnx
from graph_support import GraphCase, execute, polygraphy


class OnnxTemplate(GraphCase):
    def test_export_validation_round_trip_and_script_isolation(self):
        source = self.root / '模型 "test" file.onnx'
        shutil.copy(self.baseline, source)
        script = self.root / "process.py"
        self.call("template", "onnx-gs", source, "--shape-inference", "--cleanup", "-o", script)
        target = source.with_name(source.stem + "_updated.onnx")
        subprocess.run(
            [sys.executable, "-c", "import process"], cwd=self.root, check=True, timeout=15
        )
        self.assertFalse(target.exists())
        subprocess.run([sys.executable, script], check=True, capture_output=True, timeout=15)
        onnx.checker.check_model(str(target))
        x = {"x": np.array([[1, -2], [3, 4]], dtype="f")}
        for left, right in zip(execute(target, x), execute(source, x), strict=True):
            np.testing.assert_array_equal(left, right)
        original = target.read_bytes()
        repeated = subprocess.run(
            [sys.executable, script], check=False, capture_output=True, timeout=15
        )
        self.assertNotEqual(repeated.returncode, 0)
        self.assertEqual(target.read_bytes(), original)

    def test_compare_with_polygraphy_and_fold_constants(self):
        source = self.root / "oracle.onnx"
        shutil.copy(self.baseline, source)
        upstream = self.root / "upstream.py"
        command = polygraphy("template", "onnx-gs", source, "-o", upstream)
        self.assertEqual(command.returncode, 0, command.stderr)
        subprocess.run([sys.executable, upstream], check=True, capture_output=True, timeout=20)
        ours = self.root / "ours.py"
        self.call("template", "onnx-gs", source, "--save-model", self.output, "-o", ours)
        subprocess.run([sys.executable, ours], check=True, capture_output=True, timeout=20)
        x = {"x": np.ones((4, 2), dtype="f")}
        for left, right in zip(
            execute(self.output, x), execute(self.root / "oracle_updated.onnx", x), strict=True
        ):
            np.testing.assert_array_equal(left, right)
        before = self.baseline.parent / "foldable.onnx"
        script = self.root / "fold.py"
        self.call(
            "template",
            "onnx-gs",
            before,
            "--save-model",
            self.model,
            "--fold-constants",
            "-o",
            script,
        )
        subprocess.run([sys.executable, script], check=True, capture_output=True, timeout=30)
        self.assertLess(
            len(onnx.load(self.model).graph.node), len(onnx.load(before).graph.node)
        )
