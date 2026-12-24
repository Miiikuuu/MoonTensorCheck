# SPDX-License-Identifier: Apache-2.0

"""Execute both language versions of the direct TensorRT walkthrough."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

from trt_support import invoke

from cli_support import CLI, EXAMPLES, ROOT


class HardwareGuide(unittest.TestCase):
    def test_examples(self):
        text = (ROOT / "docs/TENSORRT.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        blocks = r"\x60{3}sh\n(.*?)\n\x60{3}"
        cases = re.findall(blocks, english, re.DOTALL)
        self.assertEqual(cases, re.findall(blocks, chinese, re.DOTALL))
        self.assertEqual(len(cases), 4)
        prefix = "moon run cmd/moontensorcheck -- "
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            commands = [
                cases[0].splitlines()[-1],
                *cases[1].splitlines(),
                *cases[2].splitlines(),
            ]
            results = []
            for line in commands:
                if line.startswith(prefix):
                    args = [CLI, *shlex.split(line.removeprefix(prefix))]
                else:
                    self.assertEqual(line, "python examples/onnxrt/generate.py target/trt-demo")
                    args = [sys.executable, *shlex.split(line)[1:]]
                results.append(invoke(*args, directory=work).stdout)
            self.assertEqual(json.loads(results[5])["pairs"][0]["matched"], 5)
            self.assertEqual(json.loads(results[6])["pairs"][0]["matched"], 3)
            self.assertEqual(json.loads(results[-1])["candidates"], {})

    def test_packed_memory_example(self):
        example = ROOT / "_build/native/release/build/examples/trt/trt.exe"
        source = json.loads(invoke(example, "--inspect").stdout)["deserialization"]
        self.assertEqual(source["mode"], "memory")
        self.assertGreater(source["size"], 0)
        first = json.loads(invoke(example).stdout)
        self.assertEqual(first["data"], [0, 2, 0, 4])
        self.assertEqual(json.loads(invoke(example, "--large").stdout), [131073, 2])

    def run_guide(self, name):
        text = (ROOT / "docs" / name).read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        blocks = r"\x60{3}sh\n(.*?)\n\x60{3}"
        commands = re.findall(blocks, english, re.DOTALL)
        self.assertEqual(commands, re.findall(blocks, chinese, re.DOTALL))
        lines = "\n".join(commands).splitlines()
        self.assertEqual(lines[:2], ["moon build --release", f"cli={CLI.relative_to(ROOT)}"])
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            results = []
            for line in lines[2:]:
                args = [CLI if arg == "$cli" else arg for arg in shlex.split(line)]
                results.append(invoke(*args, directory=work).stdout)
            return results

    def test_debug_workflow(self):
        results = self.run_guide("ENGINE_DEBUG.md")
        self.assertEqual(json.loads(results[1])["passed"], 2)
        self.assertEqual(json.loads(results[2])["layers"], ["add"])
        self.assertTrue(json.loads(results[3])["passed"])

    def test_calibration_workflow(self):
        results = self.run_guide("CALIBRATION.md")
        self.assertEqual(json.loads(results[-3])["calibration"]["batches"], 4)
        self.assertTrue(json.loads(results[-2])["calibration"]["reused"])
        self.assertEqual(json.loads(results[-1])["pairs"][0]["matched"], 4)
