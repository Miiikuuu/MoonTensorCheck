# SPDX-License-Identifier: Apache-2.0

"""Keep the small Ascend example reproducible on CPU-only CI."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_ascend import fake_runtime

from cli_support import EXAMPLES, invoke

HERE = EXAMPLES / "ascend"


class AscendOnnx(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_example_graph_regenerates_and_ort_matches_every_saved_output(self):
        out = self.work / "graphs"
        subprocess.run([sys.executable, EXAMPLES / "onnxrt/generate.py", out], check=True)
        self.assertEqual(
            (out / "changed.onnx").read_bytes(), (HERE / "changed.onnx").read_bytes()
        )
        result = invoke(
            "run",
            out / "changed.onnx",
            "--threads",
            "1",
            "--stream",
            "--load-inputs",
            HERE / "inputs.json",
            "--load-outputs",
            HERE / "expected.json",
            "--pair",
            "1",
            "0",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        pair = json.loads(result.stdout)["pairs"][0]
        self.assertEqual(pair["matched"], 5)
        self.assertEqual(
            sum(item["stats"]["count"] for row in pair["iterations"] for item in row["checks"]),
            30,
        )

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux AscendCL loader")
    def test_mixed_cpu_and_npu_selection_changes_only_the_npu_device(self):
        library = fake_runtime(self.work)
        with patch.dict(
            os.environ, MTC_ASCENDCL_LIBRARY=str(library), MTC_FAKE_ACL_CASE="batch"
        ):
            for first in [True, False]:
                models = [HERE / "changed.onnx", self.work / "model.om"]
                if not first:
                    models.reverse()
                result = invoke(
                    "run",
                    *models,
                    "--provider",
                    "cpu",
                    "--threads",
                    "1",
                    "--device",
                    "1",
                    "--load-inputs",
                    HERE / "inputs.json",
                    "--atol",
                    "0",
                    "--rtol",
                    "0",
                    "--json",
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                pair = json.loads(result.stdout)["pairs"][0]
                self.assertEqual(pair["matched"], 5)
                self.assertEqual(pair["reference"], "onnxrt-0" if first else "ascend-0")
                self.assertEqual(pair["actual"], "ascend-1" if first else "onnxrt-1")
