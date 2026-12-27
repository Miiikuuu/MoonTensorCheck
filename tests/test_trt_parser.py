# SPDX-License-Identifier: Apache-2.0
"""Check TensorRT parser behavior without creating a device or loading plugins."""

import ast
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cli_support import invoke, invoke_polygraphy

NATIVE = "NATIVE_INSTANCENORM"
OVERRIDE = "ENABLE_PLUGIN_OVERRIDE"
MASK = ("--onnx-flags", NATIVE.lower(), OVERRIDE.lower())
PLUGIN = "--plugin-instancenorm"


class Parser:
    def __init__(self, reject):
        self.flags = 5  # include an unrelated default to check preservation
        self.parsed = None
        self.reject = reject

    def clear_flag(self, option):
        if not self.reject:
            self.flags &= ~(1 << option)

    def parse_from_file(self, source):
        self.parsed = (source, self.flags)
        return True


class OfflineParser(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "model.onnx"
        self.enterContext(patch.dict(os.environ, MTC_TRT_BRIDGE=str(self.root / "missing.so")))

    def generate(self, parser, *flags):
        path = self.root / "network.py"
        path.unlink(missing_ok=True)
        result = invoke("template", "trt-network", self.model, "-o", path, *flags)
        self.assertEqual(result.returncode, 0, result.stderr)

        class Logger:
            WARNING = 2

            def __init__(self, level):
                self.level = level

        sdk = SimpleNamespace(
            Logger=Logger,
            init_libnvinfer_plugins=lambda *_: None,
            Builder=lambda _: SimpleNamespace(create_network=lambda flags: object()),
            OnnxParser=lambda *_: parser,
            OnnxParserFlag=SimpleNamespace(NATIVE_INSTANCENORM=0, ENABLE_PLUGIN_OVERRIDE=3),
        )
        with patch.dict(sys.modules, tensorrt=sdk):
            script = runpy.run_path(str(path))
        return script

    def test_mask_then_plugin_override_matches_polygraphy(self):
        path = self.root / "reference.py"
        proc = invoke_polygraphy(
            "template", "trt-network", self.model, "-o", path, *MASK, PLUGIN
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        tree = ast.parse(path.read_text(encoding="utf8"))
        (loader,) = [
            e
            for e in ast.walk(tree)
            if isinstance(e, ast.Call)
            and isinstance(e.func, ast.Name)
            and e.func.id == "NetworkFromOnnxPath"
        ]
        options = {kw.arg: kw.value for kw in loader.keywords}
        parser = Parser(False)
        script = self.generate(parser, *MASK, PLUGIN)
        settings = script["SETTINGS"]["onnx_parser"]
        self.assertEqual(settings["flags"], [f.attr for f in options["flags"].elts])
        self.assertEqual(
            settings["plugin_instancenorm"], ast.literal_eval(options["plugin_instancenorm"])
        )
        script["load_network"]()
        self.assertEqual(parser.parsed, (str(self.model), 8))

    def test_omitted_and_explicit_masks_and_sdk_errors(self):
        for flags, mask in [
            ([], 5),
            ([PLUGIN], 4),
            (MASK, 9),
            (["--onnx-flags", NATIVE, NATIVE], 1),
            (["--onnx-flags", OVERRIDE], 8),
            (["--onnx-flags", NATIVE, PLUGIN], 0),
        ]:
            with self.subTest(flags=flags):
                parser = Parser(False)
                self.generate(parser, *flags)["load_network"]()
                self.assertEqual(parser.parsed, (str(self.model), mask))
        parser = Parser(True)
        script = self.generate(parser, *MASK, PLUGIN)
        with self.assertRaisesRegex(ValueError, "rejected ONNX parser flags"):
            script["load_network"]()
        self.assertIsNone(parser.parsed)

    def test_parse_only_requests_and_builds_reach_the_optional_module(self):
        for cmd in [
            ("inspect", "model", self.model, "--trt"),
            ("inspect", "capability", self.model),
            ("convert", self.model, "-o", self.root / "out.engine"),
            (
                "convert",
                self.model,
                "--convert-to",
                "onnx-like-trt-network",
                "-o",
                self.root / "view.onnx",
            ),
            ("run", self.model, "--trt"),
        ]:
            with self.subTest(command=cmd):
                proc = invoke(*cmd, *MASK, PLUGIN)
                self.assertEqual(proc.returncode, 2)
                self.assertIn("MTC_TRT_BRIDGE", proc.stderr)
                self.assertFalse(list(self.root.iterdir()))

    def test_invalid_combinations_never_load_the_module_or_create_files(self):
        engine = self.root / "out.engine"
        script = self.root / "out.py"
        convert = ("convert", self.model, "-o", engine)
        for cmd in [
            (*convert, "--onnx-flags"),
            (*convert, *MASK, *MASK),
            (*convert, "--onnx-flags", "bad"),
            (*convert, "--onnx-flags", "REPORT_CAPABILITY_DLA"),
            (*convert, PLUGIN, "--version-compatible"),
            (*convert, PLUGIN, "--hardware-compatibility-level", "ampere_plus"),
            ("inspect", "runtime", "--trt", PLUGIN),
            ("inspect", "model", engine, *MASK),
            ("inspect", "capability", self.model, *MASK, "--fp16"),
            ("run", engine, PLUGIN),
            ("run", self.model, "--rtx", *MASK),
            ("template", "trt-network", "-o", script, PLUGIN),
            ("template", "trt-config", "-o", script, *MASK),
        ]:
            with self.subTest(command=cmd):
                proc = invoke(*cmd)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertNotIn("MTC_TRT_BRIDGE", proc.stderr)
                self.assertFalse(list(self.root.iterdir()))


if __name__ == "__main__":
    unittest.main()
