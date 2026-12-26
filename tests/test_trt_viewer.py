# SPDX-License-Identifier: Apache-2.0
"""View saved network or engine reports with no GPU libraries installed."""

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import unittest
from html import escape
from pathlib import Path
from unittest.mock import patch

from consumer_support import blocks
from viewer_support import payload

from cli_support import CLI, EXAMPLES, ROOT, invoke

LAYERS = EXAMPLES / "trt/layers.json"
SAMPLES = EXAMPLES / "runs/three.json"
NETWORK = EXAMPLES / "trt/network.json"


class TensorRTViewer(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.page = self.root / "graph.html"
        self.saved = self.root / "saved.json"
        absent = str(self.root / "unavailable.so")
        self.enterContext(
            patch.dict(
                os.environ,
                MTC_TRT_BRIDGE=absent,
                MTC_CUDA_RUNTIME=absent,
                MTC_ONNXRUNTIME_LIBRARY=absent,
            )
        )

    def write(self, value, name="input.json"):
        path = self.root / name
        path.write_text(json.dumps(value), encoding="utf8")
        return path

    def view(self, source, *args, page=None):
        result = invoke(
            "inspect",
            "model",
            source,
            "--trt",
            "--save-visual",
            page or self.page,
            *args,
            "--json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def reject(self, source, *args, page=None):
        result = invoke(
            "inspect", "model", source, "--trt", "--save-visual", page or self.page, *args
        )
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertNotIn("unavailable.so", result.stderr)
        self.assertFalse(self.saved.exists())
        self.assertFalse(self.page.exists())

    def test_measured_graph_and_byte_identical_replay(self):
        result = self.view(
            LAYERS, "--combine-tensor-info", SAMPLES, "--save-layer-info", self.saved
        )
        self.assertEqual(json.loads(self.saved.read_text()), result["inspector"])
        graph = payload(self.page)
        self.assertEqual(
            graph["sample"], {"runner": "reference", "iteration": 0, "unmatched_tensors": []}
        )
        self.assertEqual(graph["bindings"], ["logits", "scores", "label"])
        self.assertEqual((graph["inputs"], graph["outputs"], graph["profiles"]), ([], [], []))
        producer, consumer = graph["nodes"]
        self.assertEqual([producer["op"], consumer["op"]], ["Activation", "TopK"])
        self.assertEqual(producer["outputs"], consumer["inputs"])
        self.assertEqual(producer["output_ports"], consumer["input_ports"])
        self.assertIsNone(producer["input_ports"][0]["statistics"])
        self.assertEqual(producer["output_ports"][0]["statistics"]["avg"], 2.5)
        for source in [self.saved, self.write(result)]:
            replay = source.with_suffix(".html")
            self.assertEqual(self.view(source, page=replay), result)
            self.assertEqual(self.page.read_bytes(), replay.read_bytes())

    def test_profiles_are_separate_from_dynamic_and_measured_shapes(self):
        layers = json.loads(LAYERS.read_text())
        first, second = layers["Layers"]
        first["Inputs"][0]["Dimensions"] = [-1]
        first["Outputs"][0]["Dimensions"] = [-1]
        first["TacticValue"] = "0x0020"
        first["StreamId"] = 0
        first["Metadata"] = "[ONNX Layer: relu]"
        first["Weights"] = "sensitive-weight-data"
        second["Inputs"] = [
            {"Name": "scores", "Format": "HWC8", "Datatype": "Half", "Dimensions": [2]}
        ]
        layers["Layers"].insert(0, {"LayerType": "shape_call", "Outputs": None})
        port = {"name": "logits", "dtype": "float32", "shape": [-1], "format": "FP32 linear"}
        ranges = [
            {"logits": {"min": [1], "opt": [2], "max": [16]}},
            {"logits": {"min": [4], "opt": [8], "max": [32]}},
        ]
        report = {
            "name": "demo",
            "device_memory": 128,
            "inspector": layers,
            "inputs": [port],
            "profiles": ranges,
            "unrelated": "private-details",
        }
        self.view(self.write(report), "--combine-tensor-info", SAMPLES)
        graph = payload(self.page)
        self.assertEqual(graph["profiles"], ranges)
        self.assertEqual(graph["device_memory"], 128)
        self.assertEqual(graph["inputs"], [port])
        control, first, second = graph["nodes"]
        self.assertEqual(control["outputs"], [])
        self.assertEqual(first["output_ports"][0]["shape"], [-1])
        self.assertEqual(first["output_ports"][0]["dtype"], "Float")
        self.assertEqual(first["output_ports"][0]["statistics"]["shape"], [2])
        self.assertEqual(second["input_ports"][0]["dtype"], "Half HWC8")
        attrs = {a["name"]: a["value"] for a in first["attributes"]}
        self.assertEqual(
            attrs, {"TacticValue": "0x0020", "StreamId": 0, "Metadata": "[ONNX Layer: relu]"}
        )
        self.assertNotIn("private-details", self.page.read_text())
        self.assertNotIn("sensitive-weight-data", self.page.read_text())

    def test_parsed_network_direct_view(self):
        self.assertEqual(self.view(NETWORK), json.loads(NETWORK.read_text()))
        graph = payload(self.page)
        self.assertEqual(graph["name"], "score")
        self.assertEqual([n["op"] for n in graph["nodes"]], ["ACTIVATION", "TOPK"])
        self.assertEqual(graph["inputs"][0]["shape"], [-1, 4])
        self.assertEqual(graph["nodes"][1]["inputs"], graph["nodes"][0]["outputs"])
        self.assertEqual([t["name"] for t in graph["outputs"]], ["best", "index"])
        self.assertIn('data-kind="network"', self.page.read_text())

    def test_all_strings_are_data(self):
        text = "图</script><script>throw 42</script>__KIND____TITLE____MODEL____VIEWER_JS__"
        layers = json.loads(LAYERS.read_text())
        layer = layers["Layers"][0]
        layer["Name"] = layer["Metadata"] = layer["Inputs"][0]["Name"] = text
        layers["Bindings"][0] = text
        self.view(self.write(layers))
        html = self.page.read_text()
        self.assertNotIn(text, html)
        self.assertNotIn("innerHTML", html)
        self.assertNotIn("<script src=", html)
        self.assertIn("default-src 'none'", html)
        self.assertEqual(html.count("</script>"), 2)
        self.assertEqual(payload(self.page)["nodes"][0]["name"], text)
        self.assertEqual(payload(self.page)["bindings"][0], text)
        if shutil.which("node"):
            script = re.search(r"<script>(.*?)</script>", html, re.S)[1]
            subprocess.run(["node", "--check"], input=script, text=True, check=True, timeout=15)

    def test_invalid_documents_fail_without_writing(self):
        raw = json.loads(LAYERS.read_text())
        for doc in [
            {},
            {"Layers": ["names only"]},
            {"Layers": [{"Name": "shape_call"}]},
            {"Layers": [{"Inputs": [{"Name": "x", "Dimensions": False}]}]},
            {"Layers": [{"Inputs": [{"Name": "x", "Dimensions": [1.5]}]}]},
            {"Layers": [{"Inputs": [{"Name": "x", "TensorStatistics": {}}]}]},
            {**raw, "layers": []},
            {**raw, "TensorInfo": {}},
            {**raw, "Bindings": [None]},
            {"inspector": raw, "inputs": ["scores"]},
            {"inspector": raw, "profiles": [{"x": {"min": []}}]},
            {"inspector": raw, "outputs": {}},
            {"inspector": raw, "device_memory": []},
            {"inspector": raw, "device_memory": -1},
            {"inspector": raw, "name": 7},
        ]:
            with self.subTest(doc=doc):
                self.reject(self.write(doc), "--save-layer-info", self.saved)

    def test_inconsistent_statistics_are_rejected(self):
        raw = json.loads(LAYERS.read_text())
        port = raw["Layers"][0]["Outputs"][0]
        sample = {"min": 1, "avg": 1.5, "max": 2, "count": 2, "shape": [2], "dtype": "float32"}
        for changes in (
            {"count": 1},
            {"shape": [-1]},
            {"min": None},
            {"avg": "oops"},
            {"dtype": ""},
        ):
            with self.subTest(changes=changes):
                port["TensorStatistics"] = {**sample, **changes}
                self.reject(self.write(raw))

    def test_conflicts_and_rollback(self):
        sentinel = self.root / "existing.html"
        sentinel.write_text("keep")
        for args in [
            ["--save-visual", self.root / "other.html"],
            ["--save-layer-info", self.page],
            ["--device", 0],
            ["--plugins", "missing.so"],
            ["--save-input-metadata", self.saved],
        ]:
            with self.subTest(args=args):
                self.reject(LAYERS, *map(str, args))
        self.reject(NETWORK, "--combine-tensor-info", SAMPLES)
        self.reject(NETWORK, "--save-layer-info", self.saved)
        for target in [sentinel, self.root / "missing" / "graph.html", self.saved]:
            self.reject(LAYERS, "--save-layer-info", self.saved, page=target)
        self.assertEqual(sentinel.read_text(), "keep")

    def test_interaction_in_isolated_browser(self):
        browser = shutil.which("google-chrome") or shutil.which("chromium")
        if not browser:
            self.skipTest("no local Chromium browser")
        layers = json.loads(LAYERS.read_text())
        layers["Layers"][0]["Name"] = '</script><p id="unexpected">not markup</p>'
        layers["Layers"].extend([{"Outputs": [{"Name": "shared"}]}] * 2)
        layers["Bindings"].append("shared")
        samples = {
            "tensors": [
                {"name": "scores", "dtype": "float32", "shape": [2], "data": [1, "NaN"]},
                {"name": "label", "dtype": "int32", "shape": [0], "data": []},
                {"name": "unused", "dtype": "int32", "shape": [], "data": [1]},
            ]
        }
        self.view(
            self.write(layers), "--combine-tensor-info", self.write(samples, "values.json")
        )
        script = (ROOT / "tests/viewer/controls.js").read_text(encoding="utf8")
        html = self.page.read_text(encoding="utf8")
        # Headless Chrome may start at zero width or clamp the outer window to
        # 500 px. Exercise the actual viewer in a fixed-size browsing context.
        viewer = html.replace("</body>", f"<script>{script}</script></body>")
        self.page.write_text(
            '<!doctype html><meta charset="utf-8"><body>'
            f'<iframe width="480" height="750" srcdoc="{escape(viewer)}" '
            'onload="document.body.dataset.check=this.contentDocument.body.dataset.check">'
            "</iframe></body>",
            encoding="utf8",
        )
        result = subprocess.run(
            [
                browser,
                "--headless",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--no-first-run",
                "--disable-sync",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-extensions",
                f"--user-data-dir={self.root / 'profile'}",
                "--dump-dom",
                self.page.as_uri(),
            ],
            text=True,
            capture_output=True,
            check=True,
            timeout=30,
        )
        body = re.search(r"<body[^>]*>", result.stdout)
        self.assertIsNotNone(body, result.stderr[-400:])
        self.assertEqual(body[0], '<body data-check="passed">')

    def test_guide(self):
        en, zh = (ROOT / "docs/TRT_VIEWER.md").read_text(encoding="utf8").split("## 简体中文\n")
        self.assertEqual(blocks(en, "sh"), blocks(zh, "sh"))
        (self.root / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        setup, *commands = blocks(en, "sh")[0].splitlines()
        self.assertEqual(setup, "moon build --release -j 1")
        self.assertEqual(
            commands.pop(0),
            "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe",
        )
        self.assertEqual(commands.pop(0), "mkdir -p target")
        (self.root / "target").mkdir()
        for line in commands:
            command, *args = shlex.split(line)
            self.assertEqual(command, "$cli")
            subprocess.run(
                [CLI, *args], cwd=self.root, check=True, capture_output=True, timeout=15
            )
        engine = self.root / "target/engine.html"
        self.assertEqual(engine.read_bytes(), (self.root / "target/replay.html").read_bytes())
        self.assertEqual(payload(self.root / "target/network.html")["name"], "score")
