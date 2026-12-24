# SPDX-License-Identifier: Apache-2.0
"""Optional three-way comparison with the native TensorRT SDK and LPIPS."""

import os
import tempfile
import unittest
from pathlib import Path

import onnx
from graph_support import FP, graph, node, port
from rtx_support import report


class ThreeBackends(unittest.TestCase):
    def test_onnxrt_trt_and_rtx_share_images(self):
        if not os.environ.get("MTC_TRT_BRIDGE") or not os.environ.get("MTC_LPIPS_MODEL"):
            self.fail("set MTC_TRT_BRIDGE and MTC_LPIPS_MODEL for the mixed SDK test")
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "image.onnx"
            shape = [1, 3, 32, 64]
            onnx.save(
                graph(
                    [node("Relu", ["input"], ["image"], name="relu")],
                    [port("input", FP, shape)],
                    [port("image", FP, shape)],
                ),
                model,
            )
            for mode in [[], ["--stream"]]:
                result = report(
                    "run",
                    model,
                    "--onnxrt",
                    "--trt",
                    "--rtx",
                    "--threads",
                    "1",
                    "--use-gpu",
                    "--iterations",
                    "2",
                    "--range",
                    "-1",
                    "1",
                    "--metric",
                    "lpips",
                    "--threshold",
                    "0",
                    *mode,
                )
                pairs = result["pairs"]
                self.assertEqual(
                    [(pair["reference"], pair["actual"]) for pair in pairs],
                    [("onnxrt-0", "trt-1"), ("trt-1", "rtx-2")],
                )
                for pair in pairs:
                    self.assertEqual(pair["matched"], 2)
                    for row in pair["iterations"]:
                        self.assertEqual(row["checks"][0]["metric"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
