# SPDX-License-Identifier: Apache-2.0
"""Keep the two walkthroughs in sync and exercise their actual commands."""

import json
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI, EXAMPLES, ROOT


class PerceptualGuide(unittest.TestCase):
    def test_pixel_shift_example(self):
        guide = (ROOT / "docs/PERCEPTUAL.md").read_text(encoding="utf8")
        english, chinese = guide.split("## 简体中文\n")
        pattern = r"\x60{3}(sh|bash)\n(.*?)\n\x60{3}"
        commands = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(commands, re.findall(pattern, chinese, re.DOTALL))
        self.assertEqual([lang for lang, _ in commands], ["bash", "sh"])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            lines = [commands[0][1].splitlines()[-1], *commands[1][1].splitlines()]
            results = []
            for line, code in zip(lines, [0, 0, 0, 0, 1, 0], strict=True):
                args = shlex.split(line)
                if args[:4] == ["moon", "run", "cmd/moontensorcheck", "--"]:
                    cmd = [CLI, *args[4:]]
                elif line == "moon run examples/perceptual":
                    cmd = [CLI.parents[2] / "examples/perceptual/perceptual.exe"]
                else:
                    self.assertIn(
                        line,
                        [
                            "python examples/perceptual/prepare.py --download -o target/perceptual/alex.onnx",
                            "python examples/perceptual/generate.py target/perceptual",
                        ],
                    )
                    cmd = [sys.executable, *(arg for arg in args[1:] if arg != "--download")]
                proc = subprocess.run(cmd, cwd=tmp, text=True, capture_output=True, timeout=120)
                self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout[:400])
                results.append(proc.stdout)
            value = json.loads(results[2])["checks"][0]["metric"]["value"]
            self.assertAlmostEqual(value, 0.07995, places=5)
            mean = json.loads(results[3])["pairs"][0]["averages"][0]["metric"]["value"]
            self.assertAlmostEqual(mean, value / 2)
            self.assertEqual(json.loads(results[4])["pairs"][0]["mismatched"], 1)
            self.assertIn("exact=true shifted=false", results[5])
