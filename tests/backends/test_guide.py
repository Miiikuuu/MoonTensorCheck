# SPDX-License-Identifier: Apache-2.0

"""Run the CPU model walkthrough in an isolated directory."""

import json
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
            commands = (snippets[1] + "\n" + snippets[2]).splitlines()
            self.assertEqual(len(commands), 7)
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
                self.assertEqual(proc.returncode, 1 if i == 4 else 0, line + proc.stderr)
                if i >= 3:
                    report = json.loads(proc.stdout)
                    self.assertEqual(report["passed"], i != 4)
                    if i == 4:
                        self.assertEqual(report["first_failure"], "y")
                    if i == 3:
                        self.assertEqual(report["pairs"][0]["matched"], 7)

    def test_graph_walkthrough(self):
        self.run_guide("GRAPH")

    def test_debug_walkthrough(self):
        outputs = self.run_guide("DEBUG")
        self.assertIn("passed=2 failed=1", outputs[1])
        self.assertIn("passed=3 failed=1 replayed=3", outputs[2])
        self.assertIn("nodes=1/3", outputs[3])
        self.assertIn(" Add ", outputs[4])
        self.assertIn(" Relu ", outputs[5])

    def run_guide(self, name):
        outputs = []
        text = (ROOT / f"docs/{name}.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        snippets = re.findall(pattern, english, re.DOTALL)
        self.assertTrue(snippets)
        self.assertEqual(snippets, re.findall(pattern, chinese, re.DOTALL))
        prefix = "moon run cmd/moontensorcheck -- "
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            for block in snippets:
                for line in block.splitlines():
                    if line.startswith(prefix):
                        args = [CLI, *shlex.split(line.removeprefix(prefix))]
                    else:
                        self.assertEqual(
                            line,
                            f"python examples/onnxrt/generate.py target/{name.lower()}-demo",
                        )
                        args = [sys.executable, *shlex.split(line)[1:]]
                    result = subprocess.run(
                        args, cwd=work, capture_output=True, text=True, timeout=30
                    )
                    self.assertEqual(result.returncode, 0, line + result.stderr + result.stdout)
                    outputs.append(result.stdout)
        return outputs
