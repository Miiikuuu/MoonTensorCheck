# SPDX-License-Identifier: Apache-2.0

"""Compare plugin strategies using real TensorRT builds and timing caches."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import onnx
from trt_support import EXACT, invoke, report, upstream

from cli_support import EXAMPLES


class GpuAutotuning(unittest.TestCase):
    def test_polygraphy_autotuner_config_and_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "models"
            invoke(sys.executable, EXAMPLES / "plugins/generate.py", data)
            model = data / "activations.onnx"
            static = onnx.load(model)
            for port in (*static.graph.input, *static.graph.output):
                port.type.tensor_type.shape.dim[0].dim_value = 8
            onnx.save(static, model)
            config = root / "poly.yaml"
            oracle, native = root / "poly.onnx", root / "native.onnx"
            args = [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; raise SystemExit(main())",
                "plugin",
                "autotune",
                model,
                "--plugin-dir",
                EXAMPLES / "plugins/hooks",
                "--save-config-yaml",
                config,
                "--max-combinations",
                "3",
                "-o",
                oracle,
            ]
            trial = subprocess.run(args, cwd=root, capture_output=True, text=True, timeout=180)
            if trial.returncode:
                # Polygraphy 0.53.6 aborts export when greedy kept the original.
                # Only accept the explicit zero-replacement verdict. Exercise
                # the exported config through upstream replacement in that case.
                log = trial.stdout + trial.stderr
                self.assertIn("Final strategy: 0 replacements", log, log)
                self.assertIn("No optimization strategy found", log, log)
                self.assertNotIn("Failed to test replacement", log, log)
                self.assertFalse(oracle.exists())
                upstream(
                    "plugin",
                    "replace",
                    model,
                    "--plugin-dir",
                    EXAMPLES / "plugins/hooks",
                    "--config",
                    config,
                    "-o",
                    oracle,
                )
            tuned = report(
                "plugin",
                "autotune",
                model,
                "--load-config-yaml",
                config,
                "--iterations",
                "3",
                "--range",
                "-4",
                "2",
                *EXACT,
                "-o",
                native,
            )
            self.assertEqual(tuned["matches"], {"Leaky": 2})
            self.assertTrue(tuned["trials"][0]["passed"])
            # Which graph wins is hardware and noise dependent.
            for candidate in (oracle, native):
                onnx.checker.check_model(candidate, full_check=True)
                pair = report(
                    "run", model, candidate, "--iterations", "3", "--range", "-4", "2", *EXACT
                )
                self.assertEqual(pair["pairs"][0]["matched"], 3)

    def test_profiles_cache_reuse_and_validated_graph(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        data = root / "models"
        invoke(sys.executable, EXAMPLES / "plugins/generate.py", data)
        model = data / "activations.onnx"
        cache = root / "timing.cache"
        args = [
            "plugin",
            "autotune",
            model,
            "--trt",
            "--plugin-dir",
            EXAMPLES / "plugins/rules",
            "--timing-cache",
            cache,
            "--iterations",
            "3",
            "--input-shapes",
            "x:[8,32]",
            "--range",
            "-3",
            "2",
            "--repeats",
            "5",
            "--threshold",
            "0",
            *EXACT,
        ]
        original = None
        for mode in ("greedy", "exhaustive"):
            out = root / f"{mode}.onnx"
            result = report(*args, "--autotune-mode", mode, "-o", out)
            self.assertEqual(result["backend"], "trt")
            self.assertEqual(result["num_combinations_tested"], 3 if mode == "greedy" else 4)
            self.assertEqual(result["samples"], 3)
            self.assertTrue(result["trials"][0]["passed"])
            self.assertGreater(result["best_ms"], 0)
            self.assertLessEqual(result["best_ms"], result["baseline_ms"])
            self.assertGreater(cache.stat().st_size, 0)
            if original is None:
                original = cache.read_bytes()
            self.assertEqual(cache.read_bytes(), original)
            checked = report(
                "run",
                model,
                out,
                "--trt",
                "--input-shapes",
                "x:[13,32]",
                "--range",
                "-5",
                "2",
                "--iterations",
                "4",
                *EXACT,
            )
            self.assertEqual(checked["pairs"][0]["matched"], 4)
