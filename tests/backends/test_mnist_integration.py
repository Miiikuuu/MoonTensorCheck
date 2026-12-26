# SPDX-License-Identifier: Apache-2.0
"""Keep the integration's output checks and offline behavior under test without downloads."""

import hashlib
import json
import re
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from cli_support import CLI, EXAMPLES

EXAMPLE = EXAMPLES / "integrations/onnxruntime-mnist"


class MnistIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.example = runpy.run_path(str(EXAMPLE / "mnist.py"))
        self.stage = runpy.run_path(str(EXAMPLE / "run.py"))

    def test_score_check_catches_the_expected_error_and_rejects_another(self):
        reference = np.arange(10, dtype=np.float32).reshape(1, 10)
        reference[0, 7] = 12
        np.savez(self.root / "reference.npz", **{self.example["OUTPUT"]: reference})
        compare = self.example["compare"]
        self.assertEqual(compare(CLI, self.root, reference), 0)
        self.assertTrue(json.loads((self.root / "ort.json").read_text())["passed"])
        for cls in (3, 4):
            changed = reference.copy()
            changed[0, cls] += 0.0005
            self.assertEqual(changed.argmax(), 7)
            if cls == 3:
                self.assertGreater(compare(CLI, self.root, changed, perturbed=True), 0.0001)
                with self.assertRaisesRegex(SystemExit, "Unexpected CLI exit 1"):
                    compare(CLI, self.root, changed)
            else:
                with self.assertRaisesRegex(ValueError, "Wrong failure location"):
                    compare(CLI, self.root, changed, perturbed=True)
        with self.assertRaisesRegex(SystemExit, "Unexpected CLI exit 0"):
            compare(CLI, self.root, reference, perturbed=True)

    def test_offline_cache_never_fetches_missing_or_damaged_sources(self):
        stage = self.stage["stage"]
        cache = self.root / "cache"
        cache.mkdir()
        source = cache / "ort_test_dir_utils.py"
        with patch.dict(stage.__globals__, urlopen=self.fail):
            with self.assertRaisesRegex(SystemExit, "Missing offline input"):
                stage(cache, self.root / "first", True)
            source.write_text("unverified")
            for offline in (True, False):
                with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                    stage(cache, self.root / f"bad-{offline}", offline)
        self.assertEqual(source.read_text(), "unverified")

    def test_license_and_bilingual_commands_stay_in_sync(self):
        digest = hashlib.sha256((EXAMPLE / "LICENSE.onnxruntime").read_bytes()).hexdigest()
        self.assertEqual(digest, self.stage["FILES"]["LICENSE"][1])
        english, chinese = (EXAMPLE / "README.md").read_text().split("## 简体中文\n")
        pattern = r"```sh\n(.*?)\n```"
        commands = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands, re.findall(pattern, chinese, re.DOTALL))
