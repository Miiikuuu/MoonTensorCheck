# SPDX-License-Identifier: Apache-2.0
"""Check Polygraphy's alternate TensorRT spellings without activating a device."""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_tactics import replay

from cli_support import EXAMPLES, invoke, invoke_polygraphy

MODEL = EXAMPLES / "ascend/changed.onnx"


class TensorRTAliases(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        absent = str(self.root / "absent.so")
        self.enterContext(
            patch.dict(os.environ, MTC_TRT_BRIDGE=absent, MTC_ONNXRUNTIME_LIBRARY=absent)
        )

    def test_saved_network_display_and_live_dispatch(self):
        reports = []
        for index, args in enumerate(
            [("--trt",), ("--display-as", "trt"), ("--convert-to", "trt")]
        ):
            page = self.root / f"network-{index}.html"
            result = invoke(
                "inspect",
                "model",
                EXAMPLES / "trt/network.json",
                *args,
                "--save-visual",
                page,
                "--json",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            reports.append((json.loads(result.stdout), page.read_bytes()))
            self.assertEqual(reports[-1], reports[0])
            live = invoke("inspect", "model", *args, MODEL, "--show", "layers")
            self.assertEqual(live.returncode, 2)
            self.assertIn("MTC_TRT_BRIDGE", live.stderr)
        for args in [
            ["--display-as"],
            ["--display-as", "onnx"],
            ["--convert-to", "trt", "--trt"],
            ["--display-as", "trt", "--convert-to", "trt"],
        ]:
            with self.subTest(args=args):
                result = invoke("inspect", "model", MODEL, *args)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn("MTC_TRT_BRIDGE", result.stderr)
                self.assertIn("--display-as trt", result.stderr)

    def test_template_workspace_matches_polygraphy(self):
        sizes = []
        for option in ["--pool-limit", "--memory-pool-limit"]:
            path = self.root / f"config{option}.py"
            args = ("template", "trt-config", option, "workspace:16M", "-o", path)
            result = invoke_polygraphy(*args)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("trt.MemoryPoolType.WORKSPACE: 16777216", path.read_text())
            path.unlink()
            result = invoke(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            settings = next(
                stmt.value
                for stmt in ast.parse(path.read_text()).body
                if isinstance(stmt, ast.Assign) and stmt.targets[0].id == "SETTINGS"
            )
            sizes.append(ast.literal_eval(settings)["workspace"])
        self.assertEqual(sizes, [16 * 1024**2] * 2)

    def test_builder_aliases_share_validation_and_tactic_paths(self):
        cache = self.root / "scales"
        cache.write_bytes(b"TRT-100000-MinMaxCalibration\nx: 3d2fe678\n")
        tactics = self.root / "replay.json"
        tactics.write_text(json.dumps(replay(3)), encoding="utf8")
        destination = self.root / "selected.json"
        engine = self.root / "out.plan"
        for alias, original, value, extra in [
            ("--pool-limit", "--memory-pool-limit", "workspace:16M", []),
            (
                "--calib-base-cls",
                "--calibration-base-class",
                "IInt8MinMaxCalibrator",
                ["--int8", "--calibration-cache", cache],
            ),
            ("--load-tactic-replay", "--load-tactics", tactics, []),
            ("--save-tactic-replay", "--save-tactics", destination, []),
            ("--tensor-dtypes", "--tensor-datatypes", "x:half", []),
            ("--all-tensor-dtypes", "--all-tensor-datatypes", "half", []),
        ]:
            with self.subTest(alias=alias):
                # Compare upstream generated code, ignoring comments and timestamps.
                programs = []
                for flag in (original, alias):
                    script = self.root / f"run{flag}.py"
                    pg = invoke_polygraphy(
                        "run", MODEL, "--trt", *extra, flag, value, "--gen-script", script
                    )
                    self.assertEqual(pg.returncode, 0, pg.stdout + pg.stderr)
                    programs.append(ast.dump(ast.parse(script.read_text(encoding="utf8"))))
                    live = invoke("convert", MODEL, *extra, flag, value, "-o", engine)
                    self.assertEqual(live.returncode, 2, live.stdout)
                    self.assertIn("MTC_TRT_BRIDGE", live.stderr)
                self.assertEqual(programs[0], programs[1])
                for first, second in [(alias, original), (original, alias)]:
                    duplicate = invoke(
                        "convert", MODEL, *extra, first, value, second, value, "-o", engine
                    )
                    self.assertEqual(duplicate.returncode, 2)
                    self.assertNotIn("MTC_TRT_BRIDGE", duplicate.stderr)
                self.assertFalse(engine.exists())
                self.assertFalse(destination.exists())
