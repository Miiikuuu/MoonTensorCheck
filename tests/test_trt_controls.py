# SPDX-License-Identifier: Apache-2.0
"""Compare generated TensorRT builder controls on machines without a GPU."""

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

FLAGS = (
    "--fp8",
    "--direct-io",
    "--version-compatible",
    "--exclude-lean-runtime",
    "--disable-compilation-cache",
    "--error-on-timing-cache-miss",
    "--max-aux-streams",
    "0",
    "--hardware-compatibility-level",
    "same_compute_capability",
    "--tiling-optimization-level",
    "moderate",
    "--tactic-sources",
    "edge_mask_convolutions",
    "jit_convolutions",
)


def upstream_controls(path):
    # Read the generated constructor call. The upstream script itself imports
    # TensorRT at execution time, so parsing it keeps the test CPU-only.
    def value(node):
        if isinstance(node, ast.List):
            return [value(x) for x in node.elts]
        return node.attr if isinstance(node, ast.Attribute) else ast.literal_eval(node)

    tree = ast.parse(path.read_text(encoding="utf8"))
    (call,) = [
        e
        for e in ast.walk(tree)
        if isinstance(e, ast.Call)
        and isinstance(e.func, ast.Name)
        and e.func.id == "CreateTrtConfig"
    ]
    return {kw.arg: value(kw.value) for kw in call.keywords}


class Recorder:
    def __init__(self):
        self.flags = set()
        self.mask = None
        self.cache = None

    def set_flag(self, key):
        self.flags.add(key)

    def clear_flag(self, key):
        self.flags.discard(key)

    def get_flag(self, key):
        return key in self.flags

    def set_tactic_sources(self, mask):
        self.mask = mask
        return True

    def get_tactic_sources(self):
        return self.mask

    def create_timing_cache(self, data):
        return data

    def set_timing_cache(self, cache, ignore_mismatch):
        self.cache = cache
        return not ignore_mismatch


class OfflineControls(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.enterContext(patch.dict(os.environ, MTC_TRT_BRIDGE=str(self.root / "missing.so")))

    def generate(self, *flags):
        path = self.root / "config.py"
        path.unlink(missing_ok=True)
        result = invoke("template", "trt-config", "-o", path, *flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        names = (
            "FP16 BF16 INT8 TF32 FP8 DIRECT_IO EXCLUDE_LEAN_RUNTIME SPARSE_WEIGHTS "
            "REFIT VERSION_COMPATIBLE WEIGHT_STREAMING ERROR_ON_TIMING_CACHE_MISS "
            "DISABLE_COMPILATION_CACHE"
        ).split()
        trt = SimpleNamespace(
            BuilderFlag=SimpleNamespace(**{k: k for k in names}),
            TacticSource=SimpleNamespace(EDGE_MASK_CONVOLUTIONS=3, JIT_CONVOLUTIONS=4),
            TilingOptimizationLevel=SimpleNamespace(MODERATE=2),
            HardwareCompatibilityLevel=SimpleNamespace(SAME_COMPUTE_CAPABILITY=2),
            ProfilingVerbosity=SimpleNamespace(DETAILED=2),
        )
        with patch.dict(sys.modules, tensorrt=trt):
            return runpy.run_path(str(path))

    @staticmethod
    def load(script, recorder=None):
        class Network(list):
            num_inputs = 0

        builder = SimpleNamespace(create_builder_config=lambda: recorder or Recorder())
        return script["load_config"](builder, Network())

    def test_installed_polygraphy_template_and_recorded_calls(self):
        oracle = self.root / "upstream.py"
        result = invoke_polygraphy("template", "trt-config", "-o", oracle, *FLAGS)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        expected = upstream_controls(oracle)
        script = self.generate(*FLAGS)
        settings = script["SETTINGS"]
        self.assertEqual(
            {**settings["controls"], "version_compatible": settings["version_compatible"]},
            expected,
        )
        cfg = self.load(script)
        self.assertEqual(cfg.mask, 24)
        self.assertEqual(cfg.max_aux_streams, 0)
        self.assertEqual(cfg.cache, b"")
        self.assertEqual(cfg.tiling_optimization_level, 2)
        self.assertEqual(cfg.hardware_compatibility_level, 2)
        self.assertEqual(cfg.flags, {k.upper() for k, v in expected.items() if v is True})

    def test_omitted_empty_and_duplicate_sources(self):
        implicit = self.load(self.generate())
        self.assertIsNone(implicit.mask)
        self.assertIsNone(implicit.cache)
        self.assertFalse(hasattr(implicit, "max_aux_streams"))
        self.assertEqual(self.load(self.generate("--tactic-sources")).mask, 0)
        explicit = self.generate("--tactic-sources", "jit_convolutions", "JIT_CONVOLUTIONS")
        self.assertEqual(self.load(explicit).mask, 16)
        self.assertEqual(
            explicit["SETTINGS"]["controls"]["tactic_sources"], ["JIT_CONVOLUTIONS"]
        )

    def test_rejected_tactic_sources_are_reported(self):
        for method in ("set_tactic_sources", "get_tactic_sources"):
            with self.subTest(method=method):
                recorder = Recorder()
                setattr(recorder, method, lambda *args: False)
                with self.assertRaisesRegex(ValueError, "tactic sources"):
                    self.load(self.generate(*FLAGS), recorder)

    def test_controls_only_apply_to_tensorrt_builds(self):
        for command in [
            ("run", "saved.engine"),
            ("run", "m.onnx", "--onnxrt"),
            ("run", "m.onnx", "--rtx"),
            ("inspect", "model", "saved.engine"),
            ("inspect", "runtime", "--trt"),
            ("inspect", "capability", "example.onnx"),
        ]:
            with self.subTest(command=command):
                result = invoke(*command, "--tactic-sources", "jit_convolutions")
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("MTC_TRT_BRIDGE", result.stderr)
        output = self.root / "out.engine"
        proc = invoke("convert", "input.onnx", "-o", output, *FLAGS)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("MTC_TRT_BRIDGE", proc.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
