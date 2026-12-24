# SPDX-License-Identifier: Apache-2.0
"""Offline TensorRT-RTX compilation. Run with CUDA_VISIBLE_DEVICES empty."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from rtx_support import BOUNDS, RtxCase, invoke, report, upstream

from cli_support import CLI


class OfflineBuild(RtxCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}))

    def test_runtime_onnx_and_metadata(self):
        info = report("inspect", "runtime", "--rtx")
        self.assertEqual(info["backend"], "tensorrt_rtx")
        self.assertTrue(info["version"])
        self.assertIn("SM89", info["compute_capabilities"])
        metadata = self.root / "inputs.json"
        layers = self.root / "layers.json"
        graph = report(
            "inspect",
            "model",
            self.model,
            "--rtx",
            "--show",
            "layers",
            "--save-input-metadata",
            metadata,
            "--save-layer-info",
            layers,
        )
        self.assertTrue(graph["cpu_only"])
        self.assertEqual(graph["kind"], "network")
        self.assertEqual(graph["inputs"][0]["name"], "x")
        self.assertEqual(graph["inputs"][0]["shape"], ["batch", 2])
        self.assertEqual(graph["inputs"][0]["dtype"], "float32")
        self.assertEqual([x["name"] for x in graph["outputs"]], ["y", "sum"])
        self.assertEqual(graph["num_layers"], len(graph["layers"]))
        self.assertEqual(json.loads(layers.read_text()), graph["layers"])
        self.assertEqual(json.loads(metadata.read_text())["inputs"][0]["shape"], ["batch", 2])

    def test_target_selection_profiles_and_polygraphy(self):
        built = report(
            "convert",
            self.model,
            "-o",
            self.engine,
            "--compute-capabilities",
            "8.9",
            *BOUNDS,
            "--memory-pool-limit",
            "workspace:32M",
            "--tf32",
        )
        self.assertEqual(built["targets"], ["SM89"])
        self.assertTrue(built["tf32"])
        self.assertTrue(built["cpu_only"])
        self.assertEqual(
            built["profiles"], [{"x": {"min": [1, 2], "opt": [4, 2], "max": [8, 2]}}]
        )
        self.assertEqual(built["size"], self.engine.stat().st_size)
        self.assertGreater(built["size"], 1024)
        reference = upstream(self.model, capabilities=[(8, 9)])
        self.assertGreater(len(reference), 1024)
        original = self.engine.read_bytes()
        invoke(CLI, "convert", self.changed, "-o", self.engine, status=2)
        self.assertEqual(original, self.engine.read_bytes())

    def test_default_targets_static_and_multiple_dynamic_profiles(self):
        default = report(
            "convert",
            self.model,
            "--convert-to",
            "rtx",
            "-o",
            self.root / "default.plan",
            "--input-shapes",
            "x:[3,2]",
        )
        self.assertEqual(default["targets"], [])
        self.assertFalse(default["tf32"])
        self.assertEqual(list(default["profiles"][0]["x"].values()), [[3, 2]] * 3)
        multiple = report(
            "convert",
            self.model,
            "-o",
            self.engine,
            *BOUNDS,
            "--trt-min-shapes",
            "x:[9,2]",
            "--trt-opt-shapes",
            "x:[10,2]",
            "--trt-max-shapes",
            "x:[16,2]",
            "--compute-capabilities",
            "8.9",
            "12.0",
        )
        self.assertEqual(multiple["targets"], ["SM89", "SM120"])
        self.assertEqual(multiple["profiles"][1]["x"]["max"], [16, 2])

    def test_invalid_architecture_and_shapes_do_not_write_engines(self):
        for args, message in [
            (["--compute-capabilities", "5.1"], "SM51"),
            (["--input-shapes", "x:[2,3]"], "static dimension"),
            (["--input-shapes", "x:[2]"], "rank"),
            (["--input-shapes", "bad:[3,2]"], "unknown inputs"),
        ]:
            with self.subTest(args=args):
                failure = invoke(CLI, "convert", self.model, "-o", self.engine, *args, status=2)
                self.assertIn(message, failure.stderr)
                self.assertFalse(self.engine.exists())
        bad = Path(self.root, "bad.onnx")
        bad.write_bytes(b"bad")
        failure = invoke(CLI, "convert", bad, "-o", self.engine, status=2)
        self.assertIn("parser", failure.stderr.lower())
        self.assertFalse(self.engine.exists())

    def test_unsupported_nonzero_reports_the_same_parser_failure(self):
        import onnx
        from graph_support import FP, graph, node, port
        from polygraphy.backend.trt import NetworkFromOnnxBytes
        from polygraphy.exception import PolygraphyException
        from polygraphy.logger import G_LOGGER

        model = self.root / "positions.onnx"
        onnx.save(
            graph(
                [node("NonZero", ["x"], ["y"], name="positions")],
                [port("x", FP, [2, 3])],
                [port("y", onnx.TensorProto.INT64, [2, "count"])],
            ),
            model,
        )
        # Pinned RTX 1.8.2.18 has no NonZero implementation or plugin.
        with G_LOGGER.verbosity(G_LOGGER.CRITICAL), self.assertRaises(PolygraphyException):
            NetworkFromOnnxBytes(model.read_bytes())()
        failure = invoke(CLI, "convert", model, "-o", self.engine, status=2)
        self.assertIn("NonZero", failure.stderr)
        self.assertFalse(self.engine.exists())
