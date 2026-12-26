# SPDX-License-Identifier: Apache-2.0
"""Check both TensorRT graph sources against Polygraphy's GraphData."""

import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from consumer_support import blocks
from trt_support import BOUNDS, call, invoke, report
from viewer_support import payload

from cli_support import CLI, EXAMPLES, ROOT

# The optional SDK and the MoonBit processes run one at a time.
ORACLE = """
import json, sys
from pathlib import Path
from polygraphy.backend.trt import EngineFromBytes, NetworkFromOnnxPath
from polygraphy.logger import G_LOGGER
from polygraphy.tools.inspect.subtool.model.extractors import (
    graph_data_from_trt_engine, graph_data_from_trt_network,
)

with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
    path = Path(sys.argv[1])
    if path.suffix == ".onnx":
        builder, network, parser = NetworkFromOnnxPath(str(path))()
        graph = graph_data_from_trt_network(network)
    else:
        engine = EngineFromBytes(path.read_bytes())()
        context = engine.create_execution_context()
        graph = graph_data_from_trt_engine(
            engine, context, combine_tensor_info=sys.argv[2] if len(sys.argv) > 2 else None
        )
    layers = []
    for node in graph.nodes:
        layers.append({
            "name": node.name, "op": node.op_type,
            "inputs": [p.name for p in node.inputs], "outputs": [p.name for p in node.outputs],
            "ports": [[p.name, p.shape, p.docstring] for p in node.inputs + node.outputs],
            "tactic": node.tactic,
        })
    profiles = [{p.name: {"min": p.min_shape, "opt": p.opt_shape, "max": p.max_shape}
                 for p in profile.tensor_infos if p.is_input} for profile in graph.profiles]
print(json.dumps({"layers":layers,"profiles":profiles, "device_memory":graph.device_memory_bytes}))
"""


class EngineViewer(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.plan = self.work / "plan.engine"
        self.values = self.work / "values.json"
        self.page = self.work / "engine.html"
        self.network = self.work / "network.html"

    def assert_graph(self, graph, path, *values):
        ref = json.loads(invoke(sys.executable, "-c", ORACLE, path, *values).stdout)
        self.assertGreater(len(graph["nodes"]), 0)
        for actual, expected in zip(graph["nodes"], ref["layers"], strict=True):
            for key in ("name", "inputs", "outputs"):
                self.assertEqual(actual[key], expected[key])
            attrs = {a["name"]: a["value"] for a in actual["attributes"]}
            if path.suffix == ".onnx":
                # Polygraphy specializes ILayer before reading .type, so
                # IActivationLayer reports ActivationType instead of LayerType.
                if actual["op"] == "ACTIVATION":
                    self.assertEqual(expected["op"], "ActivationType." + attrs["type"])
                else:
                    self.assertEqual(expected["op"], "LayerType." + actual["op"])
                continue
            self.assertEqual(actual["op"], expected["op"])
            self.assertEqual(
                attrs.get("TacticValue", attrs.get("TacticName", "Unknown")), expected["tactic"]
            )
            for observed, (name, shape, text) in zip(
                actual["input_ports"] + actual["output_ports"], expected["ports"], strict=True
            ):
                self.assertEqual(observed["name"], name)
                self.assertEqual(observed["shape"], shape)
                if observed["statistics"] is not None:
                    stats = observed["statistics"]
                    summary = ", min={min:.2f}, max={max:.2f}, avg={avg:.2f}".format(**stats)
                    self.assertIn(summary, text)
        if path.suffix != ".onnx":
            self.assertEqual(graph["device_memory"], ref["device_memory"])
            self.assertEqual(graph["profiles"], ref["profiles"])

    def test_live_views_and_replay(self):
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.work / "models")
        model = self.work / "models/changed.onnx"
        network = report("inspect", "model", model, "--trt", "--save-visual", self.network)
        self.assert_graph(payload(self.network), model)
        call(
            "convert",
            model,
            "-o",
            self.plan,
            *BOUNDS,
            "--profiling-verbosity",
            "detailed",
            "--builder-optimization-level",
            "0",
        )
        call(
            "run",
            self.plan,
            "--shape",
            "x",
            "2,2",
            "--save-outputs",
            self.values,
            "--polygraphy",
        )
        live = report(
            "inspect",
            "model",
            self.plan,
            "--save-visual",
            self.page,
            "--combine-tensor-info",
            self.values,
        )
        graph = payload(self.page)
        self.assertTrue(any(p["statistics"] for n in graph["nodes"] for p in n["output_ports"]))
        self.assert_graph(graph, self.plan, self.values)
        for document, original in [(live, self.page), (network, self.network)]:
            saved = original.with_suffix(".json")
            saved.write_text(json.dumps(document))
            copy = original.with_suffix(".replay.html")
            report("inspect", "model", saved, "--trt", "--save-visual", copy)
            self.assertEqual(payload(original), payload(copy))
        metadata, layers = self.work / "meta.json", self.work / "layers.json"
        call(
            "inspect",
            "model",
            self.plan,
            "--save-input-metadata",
            metadata,
            "--save-layer-info",
            layers,
            "--save-visual",
            self.work / "absent" / "fail.html",
            status=2,
        )
        self.assertFalse(metadata.exists())
        self.assertFalse(layers.exists())

    def test_multiple_profiles_share_one_complete_layer_list(self):
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.work / "models")
        call(
            "convert",
            self.work / "models/changed.onnx",
            "-o",
            self.plan,
            *BOUNDS,
            "--trt-min-shapes",
            "x:[1,2]",
            "--trt-opt-shapes",
            "x:[8,2]",
            "--trt-max-shapes",
            "x:[16,2]",
            "--builder-optimization-level",
            "0",
            "--profiling-verbosity",
            "detailed",
        )
        live = report(
            "inspect", "model", self.plan, "--profile", "1", "--save-visual", self.page
        )
        graph = payload(self.page)
        self.assertEqual(len(graph["profiles"]), 2)
        self.assertEqual(graph["profiles"][1]["x"]["opt"], [8, 2])
        self.assertEqual(len(graph["nodes"]), live["num_layers"])
        self.assertEqual(
            [n["name"] for n in graph["nodes"]],
            [layer["Name"] for layer in live["inspector"]["Layers"]],
        )
        ref = json.loads(invoke(sys.executable, "-c", ORACLE, self.plan).stdout)
        self.assertEqual(graph["profiles"], ref["profiles"])

    def test_gpu_guide(self):
        en = (ROOT / "docs/TRT_VIEWER.md").read_text(encoding="utf8").split("## 简体中文\n")[0]
        (self.work / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        (self.work / "target").mkdir()
        for line in blocks(en, "sh")[1].splitlines():
            command, *args = shlex.split(line)
            self.assertIn(command, ("python", "$cli"))
            binary = CLI if command == "$cli" else sys.executable
            if ">" in args:
                self.assertEqual(args[-2:], [">", "target/plan.json"])
                result = invoke(binary, *args[:-2], directory=self.work)
                (self.work / args[-1]).write_text(result.stdout)
            else:
                invoke(binary, *args, directory=self.work)
        target = self.work / "target"
        self.assertEqual(payload(target / "plan.html"), payload(target / "restored.html"))
        self.assertIn(
            "REDUCE", [node["op"] for node in payload(target / "parsed.html")["nodes"]]
        )
