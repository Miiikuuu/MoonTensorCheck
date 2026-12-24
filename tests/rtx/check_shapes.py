# SPDX-License-Identifier: Apache-2.0
"""Opt-in RTX shape inputs, zero-sized results and changing output ownership."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, graph, node, port
from onnx import TensorProto as T
from rtx_support import EXACT, RtxCase, invoke, report

from cli_support import CLI


class DynamicShapes(RtxCase):
    def test_multiple_unaligned_outputs_shared_and_socket_only(self):
        model = self.root / "branches.onnx"
        shape = [1, "width"]
        onnx.save(
            graph(
                [
                    node("Relu", ["x"], ["positive"], name="positive"),
                    node("Neg", ["x"], ["negative"], name="negative"),
                    node("Abs", ["x"], ["absolute"], name="absolute"),
                ],
                [port("x", FP, shape)],
                [port(name, FP, shape) for name in ["positive", "negative", "absolute"]],
            ),
            model,
        )
        report(
            "convert",
            model,
            "-o",
            self.engine,
            "--use-gpu",
            "--trt-min-shapes",
            "x:[1,1]",
            "--trt-opt-shapes",
            "x:[1,8192]",
            "--trt-max-shapes",
            "x:[1,262145]",
        )
        folder = self.root / "feeds"
        folder.mkdir()
        widths = [8191, 8192, 8193, 262145, 11, 131079]
        for i, width in enumerate(widths):
            feed = np.arange(width, dtype=np.float32).reshape(1, width) % 101 - i * 8
            np.savez(folder / f"{i}.npz", x=feed)
        for mode in ["1", "0"]:
            with self.subTest(shared=mode), patch.dict(os.environ, MTC_WORKER_SHM=mode):
                report_data = report(
                    "run", model, self.engine, "--load-inputs", folder, "--stream", *EXACT
                )
                pair = report_data["pairs"][0]
                self.assertEqual(pair["matched"], len(widths))
                for row, width in zip(pair["iterations"], widths, strict=True):
                    self.assertEqual(
                        [c["actual"]["shape"] for c in row["checks"]], [[1, width]] * 3
                    )

    def test_zero_and_growing_slice_across_iterations(self):
        model = self.root / "slice.onnx"
        onnx.save(
            graph(
                [node("Slice", ["x", "starts", "end", "axes"], ["y"], name="crop")],
                [port("x", FP, [2, 6]), port("end", T.INT64, [1])],
                [port("y", FP, [2, "count"])],
                [
                    onnx.helper.make_tensor("starts", T.INT64, [1], [0]),
                    onnx.helper.make_tensor("axes", T.INT64, [1], [1]),
                ],
            ),
            model,
        )
        report(
            "convert",
            model,
            "-o",
            self.engine,
            "--use-gpu",
            "--trt-min-shapes",
            "end:[0]",
            "--trt-opt-shapes",
            "end:[3]",
            "--trt-max-shapes",
            "end:[6]",
        )
        folder = self.root / "feeds"
        folder.mkdir()
        for i, columns in enumerate([3, 0, 6, 2]):
            np.savez(
                folder / f"{i}.npz",
                x=np.arange(12, dtype=np.float32).reshape(2, 6),
                end=np.array([columns], dtype=np.int64),
            )
        for mode in [[], ["--stream"]]:
            result = report("run", model, self.engine, "--load-inputs", folder, *mode, *EXACT)
            records = result["pairs"][0]["iterations"]
            self.assertEqual(
                [s["checks"][0]["actual"]["shape"] for s in records],
                [[2, 3], [2, 0], [2, 6], [2, 2]],
            )

    def test_host_shape_values_and_rejected_range(self):
        model = self.root / "reshape.onnx"
        onnx.save(
            graph(
                [node("Reshape", ["x", "shape"], ["y"], name="reshape")],
                [port("x", FP, [6]), port("shape", T.INT64, [2])],
                [port("y", FP, ["rows", "cols"])],
            ),
            model,
        )
        report(
            "convert",
            model,
            "-o",
            self.engine,
            "--trt-min-shapes",
            "shape:[1,1]",
            "--trt-opt-shapes",
            "shape:[2,3]",
            "--trt-max-shapes",
            "shape:[6,6]",
        )
        for dims in [(3, 2), (2, 3), (1, 6), (6, 1)]:
            result = report(
                "run", model, self.engine, "--values", "shape", f"{dims[0]},{dims[1]}", *EXACT
            )
            self.assertEqual(
                result["pairs"][0]["iterations"][0]["checks"][0]["actual"]["shape"], list(dims)
            )
        error = invoke(CLI, "run", self.engine, "--values", "shape", "7,1", status=2)
        self.assertIn("profile", error.stderr.lower())


if __name__ == "__main__":
    unittest.main()
