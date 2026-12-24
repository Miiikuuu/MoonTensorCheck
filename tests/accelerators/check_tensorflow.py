# SPDX-License-Identifier: Apache-2.0
"""Opt-in conversion checks with a separate TensorFlow environment per worker."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from trt_support import BOUNDS, EXACT, call, invoke, report

from cli_support import EXAMPLES

BINDINGS = ["--tf-inputs", "x=x:0", "--tf-outputs", "y=y:0", "sum=sum:0"]


class TensorFlowEngines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.model = root / "model.pb"
        cls.feeds = root / "inputs"
        cls.outputs = root / "golden.json"
        cls.feeds.mkdir()
        invoke(os.environ["MTC_TF_PYTHON"], EXAMPLES / "frameworks/generate.py", cls.model)
        for i, batch in enumerate([1, 9, 4, 64, 2]):
            x = (np.arange(batch * 2, dtype="f").reshape(batch, 2) - 3) / 8
            np.savez(cls.feeds / f"{i}.npz", x=x)
        # Let the TF process exit before allocating either SDK's runtime.
        call(
            "run",
            "--tf",
            cls.model,
            *BINDINGS,
            "--load-inputs",
            cls.feeds,
            "--save-outputs",
            cls.outputs,
        )

    def build_plan(self, extension, *options):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        plan = root / ("direct." + extension)
        args = [
            "convert",
            "--tf",
            self.model,
            *BINDINGS,
            "--opset",
            "17",
            *options,
            *BOUNDS,
            "-o",
            plan,
        ]
        summary = report(*args)
        self.assertGreater(plan.stat().st_size, 0)
        self.assertEqual(list(root.iterdir()), [plan])
        before = plan.read_bytes()
        self.assertIn("exists", call(*args, status=2))
        self.assertEqual(plan.read_bytes(), before)
        return plan, summary

    def check_execution(self, plan):
        replay = report(
            "run",
            plan,
            "--load-inputs",
            self.feeds,
            "--load-outputs",
            self.outputs,
            "--stream",
            *EXACT,
        )
        self.assertTrue(replay["passed"])
        (pair,) = replay["pairs"]
        self.assertEqual((pair["matched"], pair["mismatched"], pair["total"]), (5, 0, 5))

    def test_trt(self):
        plan, _ = self.build_plan("engine")
        self.check_execution(plan)

    def test_rtx_offline(self):
        _, metadata = self.build_plan(
            "rtx", "--convert-to", "rtx", "--compute-capabilities", "8.9"
        )
        self.assertTrue(metadata["cpu_only"])
        self.assertEqual(metadata["targets"], ["SM89"])

    def test_rtx_device(self):
        plan, metadata = self.build_plan("rtx", "--use-gpu")
        self.assertEqual(metadata["targets"], ["CURRENT"])
        self.check_execution(plan)


if __name__ == "__main__":
    unittest.main()
