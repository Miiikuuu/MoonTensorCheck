# SPDX-License-Identifier: Apache-2.0

"""Run the CPU model walkthrough in an isolated directory."""

import json
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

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
