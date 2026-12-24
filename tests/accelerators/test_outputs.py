# SPDX-License-Identifier: Apache-2.0
"""TensorRT output marking on the live parser, builder and Python plugin path."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import onnx
from trt_support import BOUNDS, EXACT, call, invoke, report, upstream

from cli_support import EXAMPLES

FORMAT = "onnx-like-trt-network"
ORACLE = """
import json, sys
from polygraphy import constants
from polygraphy.backend.trt import ModifyNetworkOutputs, NetworkFromOnnxPath
from polygraphy.logger import G_LOGGER
with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
    choices = []
    for options in json.loads(sys.argv[2]):
        if options.get("outputs") == ["*"]:
            options["outputs"] = constants.MARK_ALL
        build, network, parser = ModifyNetworkOutputs(NetworkFromOnnxPath(sys.argv[1]), **options)()
        choices.append([network.get_output(i).name for i in range(network.num_outputs)])
print(json.dumps(choices))
"""


class OutputSelection(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.root / "models")
        self.model = self.root / "models/changed.onnx"

    def test_selection_against_sdk_and_polygraphy(self):
        cases = [
            ({"outputs": ["s?m", "pos*", "sum"]}, ["--trt-outputs", "s?m", "pos*", "sum"]),
            ({"outputs": ["*"]}, ["--trt-outputs", "*"]),
            (
                {"outputs": ["*"], "exclude_outputs": ["s[u]m"]},
                ["--trt-outputs", "mark", "all", "--trt-exclude-outputs", "s[u]m"],
            ),
            ({"exclude_outputs": ["sum"]}, ["--trt-exclude-outputs", "sum"]),
            (
                {"mark_layer_types": ["reduce", "activation"]},
                ["--trt-outputs-by-type", "reduce", "activation"],
            ),
        ]
        oracle = invoke(
            sys.executable, "-c", ORACLE, self.model, json.dumps([case[0] for case in cases])
        )
        expected = json.loads(oracle.stdout.strip().splitlines()[-1])
        for (_, args), outputs in zip(cases, expected, strict=True):
            with self.subTest(args=args):
                network = report("inspect", "model", self.model, "--trt", *args)
                self.assertEqual(network["selected_outputs"], outputs)
                self.assertEqual([port["name"] for port in network["outputs"]], outputs)
        self.assertIn("positive", expected[1])
        self.assertNotIn("bias", expected[1])

    def test_engine_matches_upstream_and_onnx_intermediate_values(self):
        plan = self.root / "native.engine"
        oracle = self.root / "poly.engine"
        flags = ["--trt-outputs", "positive", "sum", *BOUNDS]
        built = report("convert", self.model, "--convert-to", "trt", "-o", plan, *flags)
        self.assertEqual(built["selected_outputs"], ["positive", "sum"])
        info = report("inspect", "model", plan)
        self.assertEqual([port["name"] for port in info["outputs"]], ["positive", "sum"])
        upstream("convert", self.model, "--convert-to", "trt", "-o", oracle, *flags)
        options = ["--shape", "x", "5,2", "--iterations", "3", "--stream", *EXACT]
        pair = report("run", plan, oracle, *options)["pairs"][0]
        self.assertEqual(pair["matched"], 3)
        native = report(
            "run",
            self.model,
            plan,
            "--onnx-outputs",
            "positive",
            "sum",
            "--threads",
            "1",
            *options,
        )
        self.assertEqual(native["pairs"][0]["matched"], 3)
        active = report(
            "run",
            self.model,
            "--onnxrt",
            "--trt",
            "--threads",
            "1",
            "--onnx-outputs",
            "positive",
            "sum",
            "--trt-outputs-by-type",
            "ACTIVATION",
            "REDUCE",
            *options,
        )
        self.assertEqual(active["pairs"][0]["matched"], 3)

    def test_plugin_snapshot_replay_and_engine(self):
        trust = ["--python-plugins", EXAMPLES / "plugins/qdp/copy_plugin.py", "--allow-python"]
        flags = ["--trt-outputs", "pos*", *trust]
        args = ["--convert-to", FORMAT]
        live, replay = self.root / "live.onnx", self.root / "replay.onnx"
        call("convert", self.model, *args, "-o", live, *flags)
        result = call(
            "inspect", "model", self.model, "--trt", "--show", "layers", "--json", *flags
        )
        saved = self.root / "network.json"
        saved.write_text(result)
        call("convert", saved, *args, "-o", replay)
        self.assertEqual(live.read_bytes(), replay.read_bytes())
        self.assertEqual([o.name for o in onnx.load(live).graph.output], ["positive"])
        plan = self.root / "engine.plan"
        built = report("convert", self.model, "-o", plan, *flags, *BOUNDS)
        self.assertEqual(built["selected_outputs"], ["positive"])
        self.assertEqual(report("inspect", "model", plan)["outputs"][0]["name"], "positive")

    def test_invalid_requests_never_publish_a_partial_engine(self):
        for args in [
            ["--trt-outputs", "x"],
            ["--trt-outputs", "not_a_port"],
            ["--trt-outputs", "nothing*"],
            ["--trt-outputs", "positive", "--trt-exclude-outputs", "*"],
            ["--trt-exclude-outputs", "absent"],
            ["--trt-outputs-by-type", "Relu"],
            ["--trt-outputs", "positive", "--trt-outputs-by-type", "REDUCE"],
        ]:
            with self.subTest(args=args):
                dst = self.root / "invalid.engine"
                cache = self.root / "invalid.cache"
                call(
                    "convert",
                    self.model,
                    "-o",
                    dst,
                    "--save-timing-cache",
                    cache,
                    *args,
                    status=2,
                )
                self.assertFalse(dst.exists())
                self.assertFalse(cache.exists())
