# SPDX-License-Identifier: Apache-2.0
"""Run English and Chinese RTX walkthroughs from fresh output directories."""

import json
import os
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rtx_support import invoke

from cli_support import CLI, EXAMPLES, ROOT


def walkthrough(case, device):
    guide = (ROOT / "docs/RTX.md").read_text(encoding="utf8")
    english, chinese = guide.split("## 简体中文\n")
    pattern = r"\x60{3}(sh|bash)\n(.*?)\n\x60{3}"
    groups = re.findall(pattern, english, re.DOTALL)
    case.assertEqual(groups, re.findall(pattern, chinese, re.DOTALL))
    case.assertEqual([kind for kind, _ in groups], ["bash", "sh", "sh"])
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        lines = groups[1][1].splitlines()
        if device:
            lines += groups[2][1].splitlines()
        outputs = []
        for line in lines:
            argv = shlex.split(line)
            if argv[:4] == ["moon", "run", "cmd/moontensorcheck", "--"]:
                cmd = [CLI, *argv[4:]]
            elif argv[:3] == ["moon", "run", "examples/rtx"]:
                case.assertIn(argv[3:], [[], ["--", "--gpu"], ["--", "--gpu", "--memory"]])
                cmd = [CLI.parents[2] / "examples/rtx/rtx.exe", *argv[4:]]
            else:
                case.assertEqual(
                    line, "python examples/onnxrt/generate.py target/rtx-demo/models"
                )
                cmd = [sys.executable, *argv[1:]]
            outputs.append(invoke(*cmd, cwd=directory).stdout)
        case.assertEqual(json.loads(outputs[1])["backend"], "tensorrt_rtx")
        case.assertEqual(json.loads(outputs[2])["inputs"][0]["name"], "x")
        case.assertEqual(json.loads(outputs[3])["targets"], ["SM89", "SM120"])
        case.assertIn("Compiled", outputs[4])
        if device:
            case.assertEqual(len(outputs), 10)
            case.assertEqual(json.loads(outputs[6])["kind"], "engine")
            for item in (outputs[5], outputs[7]):
                (pair,) = json.loads(item)["pairs"]
                case.assertEqual(pair["matched"], 3)
            case.assertIn("retained outputs", outputs[8])
            case.assertIn("retained outputs", outputs[9])
        else:
            case.assertEqual(len(outputs), 5)


class OfflineWalkthrough(unittest.TestCase):
    def test_offline_example(self):
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}):
            walkthrough(self, device=False)
