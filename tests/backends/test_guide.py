# SPDX-License-Identifier: Apache-2.0

"""Run the CPU model walkthrough in an isolated directory."""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI, EXAMPLES, ROOT


class ModelWalkthrough(unittest.TestCase):
    def test_saved_baseline_and_regression(self):
        text = (ROOT / "docs/BACKENDS.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        pattern = r"```sh\n(.*?)\n```"
        snippets = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(snippets, re.findall(pattern, chinese, re.DOTALL))
        with tempfile.TemporaryDirectory() as work:
            commands = "\n".join(snippets[1:4]).splitlines()
            self.assertEqual(len(commands), 8)
            for i, line in enumerate(commands):
                if i == 0:
                    self.assertTrue(line.startswith("python examples/onnxrt/generate.py "))
                    args = [sys.executable, EXAMPLES / "onnxrt/generate.py", "target/mtc-demo"]
                else:
                    prefix = "moon run cmd/moontensorcheck -- "
                    self.assertTrue(line.startswith(prefix))
                    args = [CLI, *shlex.split(line.removeprefix(prefix))]
                proc = subprocess.run(
                    args, cwd=work, capture_output=True, text=True, timeout=20
                )
                self.assertEqual(proc.returncode, 1 if i == 5 else 0, line + proc.stderr)
                if i == 2:
                    blobs = sorted(Path(work, "target/mtc-demo/blobs").glob("*/x.bin"))
                    self.assertEqual(len(blobs), 7)
                    for index, blob in enumerate(blobs):
                        self.assertEqual(blob.parent.name, f"{index:010}")
                        self.assertEqual(blob.stat().st_size, 24)
                if i >= 3:
                    report = json.loads(proc.stdout)
                    self.assertEqual(report["passed"], i != 5)
                    if i == 5:
                        self.assertEqual(report["first_failure"], "y")
                    if i == 3:
                        self.assertEqual(report["pairs"][0]["matched"], 7)
                    if i == 4:
                        self.assertEqual(len(report["validation"]["checks"]), 14)
                        for item in report["accuracy"]["comparisons"]:
                            self.assertEqual(item["pairs"][0]["matched"], 7)

    def test_priority_walkthrough(self):
        probe, run = self.run_guide("BACKENDS", containing="--execution-providers")
        self.assertEqual(json.loads(probe)["selected_providers"], ["CPUExecutionProvider"])
        (runner,) = json.loads(run)["runners"]
        expected = json.loads((EXAMPLES / "ascend/expected.json").read_text(encoding="utf8"))
        rows = expected["runners"][0]["iterations"]
        self.assertEqual([{"outputs": it["outputs"]} for it in runner["iterations"]], rows)

    def test_graph_walkthrough(self):
        results = self.run_guide("GRAPH")
        (cut,) = [i + 1 for i, out in enumerate(results) if "symbolic.onnx nodes=" in out]
        (positive,) = json.loads(results[cut])["inputs"]
        self.assertEqual(positive["name"], "positive")
        self.assertEqual(positive["shape"], ["batch", 2])
        (cast,) = [i + 1 for i, out in enumerate(results) if "integer.onnx nodes=" in out]
        integer = json.loads(results[cast])
        self.assertEqual(integer["inputs"][0]["dtype"], "float32")
        self.assertEqual(
            [(p["name"], p["dtype"], p["shape"]) for p in integer["outputs"]],
            [("y", "int64", ["batch", 2]), ("sum", "int64", ["batch"])],
        )
        (sample,) = [i + 1 for i, out in enumerate(results) if "range5.onnx nodes=" in out]
        graph = json.loads(results[sample])
        self.assertEqual(graph["inputs"][0]["shape"], [])
        self.assertEqual(graph["outputs"][0]["shape"], [5])
        self.assertTrue(json.loads(results[sample + 1])["passed"])
        graphs = [
            json.loads(row)
            for row in results
            if "affine.onnx.data." in row and row.startswith("{")
        ]
        self.assertEqual(
            [[w["external_data"] for w in graph["initializers"]] for graph in graphs],
            [
                ["split-affine.onnx.data.0", "split-affine.onnx.data.1"],
                ["split-affine.onnx.data.1"],
            ],
        )
        (index,) = [i for i, out in enumerate(results) if '"unbounded_dds"' in out]
        self.assertEqual(json.loads(results[index])["unbounded_dds"], ["limit"])
        self.assertTrue(json.loads(results[index + 2])["passed"])
        result = json.loads(results[index + 3])
        out = result["runners"][0]["iterations"][0]["outputs"]["tensors"][0]
        self.assertEqual(out["data"], [0, 1, 2, 3])

    def test_shard_walkthrough(self):
        results = self.run_guide("SHARD")
        self.assertEqual(len(json.loads(results[-2])["outputs"]), 2)
        self.assertEqual(results[-1].count("passed on both simulated ranks"), 2)

    def test_pluginref_walkthrough(self):
        results = self.run_guide("PLUGINREF")
        self.assertEqual(json.loads(results[0])["tensors"][0]["data"], [-1, 2, 3, -0.5])
        self.assertEqual(json.loads(results[-1])["pairs"][0]["matched"], 5)

    def test_plugin_walkthrough(self):
        results = self.run_guide("PLUGINS")
        self.assertEqual(json.loads(results[1])["matches"], {"Leaky": 2})
        self.assertEqual(json.loads(results[4])["pairs"][0]["matched"], 3)
        self.assertTrue(json.loads(results[5])["trials"][0]["passed"])
        self.assertEqual(json.loads(results[6])["pairs"][0]["matched"], 3)

    def test_template_walkthrough(self):
        results = self.run_guide("TEMPLATES")
        self.assertIn("foldable_updated.onnx", results[2])
        self.assertIn("config.py", results[5])
        self.assertEqual(results[6], "")
        combined = json.loads(results[-1])
        self.assertTrue(combined["passed"])
        self.assertEqual(combined["accuracy"]["criteria"], ["simple", "l2"])

    def test_input_loader_walkthrough(self):
        outputs = self.run_guide("INPUT_SCRIPTS")
        self.assertEqual(outputs[1].strip(), "PASS inputs=2")
        lint, validation, joint = [json.loads(line) for line in outputs[3:]]
        self.assertTrue(lint["passed"])
        self.assertEqual(len(validation["checks"]), 3)
        self.assertTrue(joint["passed"])
        for result in joint["accuracy"]["comparisons"]:
            self.assertEqual(result["pairs"][0]["matched"], 3)

    def test_debug_walkthrough(self):
        outputs = self.run_guide("DEBUG")
        self.assertIn("passed=2 failed=1", outputs[1])
        self.assertIn("passed=3 failed=1 replayed=3", outputs[2])
        self.assertIn("nodes=1/3", outputs[3])
        self.assertIn(" Add ", outputs[4])
        self.assertIn(" Relu ", outputs[5])

    def run_guide(self, name, containing=None):
        outputs = []
        text = (ROOT / f"docs/{name}.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        snippets = re.findall(pattern, english, re.DOTALL)
        self.assertTrue(snippets)
        self.assertEqual(snippets, re.findall(pattern, chinese, re.DOTALL))
        if containing is not None:
            snippets = [block for block in snippets if containing in block]
            self.assertEqual(len(snippets), 1)
        prefix = "moon run cmd/moontensorcheck -- "
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            for block in snippets:
                for line in block.splitlines():
                    if line.startswith(prefix):
                        args = [CLI, *shlex.split(line.removeprefix(prefix))]
                    elif line == "moon run examples/pluginref":
                        args = [
                            ROOT
                            / "_build/native/release/build/examples/pluginref/pluginref.exe"
                        ]
                    else:
                        self.assertIn(
                            line,
                            {
                                f"python examples/onnxrt/generate.py target/{name.lower()}-demo",
                                "python examples/onnxrt/limits.py target/limits-demo/original.onnx",
                                "python examples/onnxrt/limits.py target/graph-demo/range.onnx",
                                "python examples/shard/demo.py generate target/shard-demo",
                                "python examples/shard/demo.py verify target/shard-demo",
                                "python target/templates-demo/edit.py",
                                "python target/templates-demo/replay.py",
                                "python examples/plugins/generate.py target/pluginref-demo",
                                "python examples/plugins/generate.py target/plugins-demo",
                            },
                        )
                        args = [sys.executable, *shlex.split(line)[1:]]
                    result = subprocess.run(
                        args,
                        cwd=work,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        env={**os.environ, "MTC_CLI": str(CLI)},
                    )
                    self.assertEqual(result.returncode, 0, line + result.stderr + result.stdout)
                    outputs.append(result.stdout)
        return outputs
