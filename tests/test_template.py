# SPDX-License-Identifier: Apache-2.0

"""Template generation must work on hosts without model SDKs."""

import ast
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI


class OfflineTemplates(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def call(self, *args, status=0):
        result = subprocess.run(
            [CLI, "template", *args],
            cwd=self.root,
            text=True,
            capture_output=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, status, result.stderr)
        return result

    def generate(self, kind, *args):
        path = self.root / f"{kind}.py"
        self.call(kind, *args, "--output", path)
        text = path.read_text(encoding="utf-8")
        compile(text, path, "exec")
        code = ast.parse(text)
        self.assertNotIn("polygraphy", text.lower())
        settings = next(
            s for s in code.body if isinstance(s, ast.Assign) and s.targets[0].id == "SETTINGS"
        )
        return ast.literal_eval(settings.value)

    def test_literal_paths_and_empty_network(self):
        name = '目录/a "quote" and \\\\ and \n"); open("side-effect","w") #.onnx'
        target = "edited 'model'.onnx"
        options = self.generate("onnx-gs", name, "--save-model", target, "--shape-inference")
        self.assertEqual(options["source"], name)
        self.assertEqual(options["destination"], target)
        self.assertTrue(options["infer_shapes"])
        options = self.generate("trt-network", "--plugins", name)
        self.assertIsNone(options["source"])
        self.assertEqual(options["plugins"], [name])
        self.assertFalse((self.root / "side-effect").exists())

    def test_profiles_and_workspace(self):
        options = self.generate(
            "trt-config",
            "--fp16",
            "--precision-constraints",
            "obey",
            "--layer-precisions",
            "a:float32",
            "--input-shapes",
            "x:[8,2]",
            "--memory-pool-limit",
            "workspace:64M",
        )
        self.assertEqual(options["workspace"], 64 * 1024**2)
        self.assertTrue(options["fp16"])
        self.assertEqual(
            options["profiles"][0]["x"], dict.fromkeys(["min", "opt", "max"], [8, 2])
        )
        self.assertEqual(options["precisions"], {"a": "float32"})

    def test_conflicts_and_invalid_options(self):
        for args in [
            ["onnx-gs"],
            ["onnx-gs", "a", "--save-model", "a"],
            ["trt-config", "--plugins", "missing"],
            ["trt-config", "--trt-outputs", "positive"],
            ["trt-network", "--fp16"],
            ["trt-config", "--calibration-cache", "cache"],
            ["trt-config", "--save-tactics", "x"],
            ["unknown"],
            ["onnx-gs", "out.py"],
        ]:
            with self.subTest(args=args):
                self.call(*args, "-o", "out.py", status=2)
                self.assertEqual(list(self.root.iterdir()), [])
        output = self.root / "out.py"
        output.write_text("preserve this")
        self.call("trt-network", "-o", output, status=2)
        self.assertEqual(output.read_text(), "preserve this")
