# SPDX-License-Identifier: Apache-2.0
"""Run the complete bilingual framework example without a shell."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from fw_support import invoke

from cli_support import CLI, EXAMPLES, ROOT


class FrameworkGuide(unittest.TestCase):
    def test_three_runners_and_packed_model(self):
        guide = (ROOT / "docs/FRAMEWORKS.md").read_text(encoding="utf8")
        english, chinese = guide.split("## 简体中文\n")
        pattern = r"\x60{3}(sh|bash)\n(.*?)\n\x60{3}"
        examples = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(examples, re.findall(pattern, chinese, re.DOTALL))
        self.assertEqual([kind for kind, _ in examples], ["bash", "sh", "sh"])
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            results = []
            for line in examples[1][1].splitlines():
                args = shlex.split(line)
                if args[:3] == ["moon", "run", "cmd/moontensorcheck"]:
                    self.assertEqual(args[3], "--")
                    cmd = [CLI, *args[4:]]
                elif line == "moon run examples/frameworks":
                    cmd = [CLI.parents[2] / "examples/frameworks/frameworks.exe"]
                else:
                    self.assertIn(
                        line,
                        [
                            "python examples/onnxrt/generate.py target/framework-demo",
                            "python examples/frameworks/generate.py target/framework-demo/model.pb",
                        ],
                    )
                    cmd = [sys.executable, *args[1:]]
                results.append(invoke(*cmd, cwd=work).stdout)
            self.assertEqual(len(results), 10)
            self.assertEqual(json.loads(results[2])["backend"], "pyt")
            self.assertEqual(json.loads(results[3])["backend"], "tf")
            for i, count in [(4, 2), (5, 1), (6, 1)]:
                pairs = json.loads(results[i])["pairs"]
                self.assertEqual(len(pairs), count)
                self.assertTrue(all(p["matched"] == 5 for p in pairs))
            self.assertIn("Int64 limits", results[7])
            self.assertEqual(json.loads(results[8])["opset"], 17)
            self.assertEqual(json.loads(results[9])["pairs"][0]["matched"], 5)
            self.assertEqual(len(list((work / "target/framework-demo/timeline").iterdir())), 5)
