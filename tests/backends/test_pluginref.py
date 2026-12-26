# SPDX-License-Identifier: Apache-2.0

"""Use the same typed samples in Polygraphy, ONNX Runtime and MoonBit."""

import os
from unittest.mock import patch

import numpy as np
import onnx_graphsurgeon as gs
from graph_support import FP, GraphCase, graph, node, port
from onnx import TensorProto as T
from onnx import helper
from polygraphy.backend.pluginref import PluginRefRunner
from polygraphy.json import load_json

from examples.plugins.generate import normalization


class ReferenceKernels(GraphCase):
    def check_parity(self, model, x, check=True):
        self.save(model, check=check)
        np.savez(self.root / "input.npz", x=x)
        output = self.root / "runs.json"
        with PluginRefRunner(gs.import_onnx(model)) as runner:
            expected = runner.infer({"x": x})
        with patch.dict(os.environ, {"MTC_ONNXRUNTIME_LIBRARY": str(self.root / "missing.so")}):
            self.call(
                "run",
                self.model,
                "--pluginref",
                "--load-inputs",
                self.root / "input.npz",
                "--save-outputs",
                output,
                "--polygraphy",
            )
        result = load_json(str(output))["pluginref-0"][0]
        output.unlink()
        self.assertEqual(list(result.keys()), list(expected.keys()))
        for name, ref in expected.items():
            self.assertEqual(ref.dtype, result[name].dtype)
            self.assertEqual(result[name].shape, ref.shape)
            np.testing.assert_allclose(result[name], ref, atol=4e-6, rtol=1e-5)

    def test_normalization_matches_pluginref_and_ort(self):
        model = normalization()
        for size in (1, 2, 5):
            x = np.random.RandomState(8).normal(size=(size, 3, 4, 5)).astype("f")
            self.check_parity(model, x)
        args = (
            "run",
            self.model,
            "--onnxrt",
            "--pluginref",
            "--dim",
            "batch",
            "2",
            "--iterations",
            "5",
            "--atol",
            "0.000005",
            "--rtol",
            "0.00001",
        )
        for mode in (["--warm-up", "2"], ["--stream"], ["--use-subprocess"]):
            report = self.report(*args, *mode)
            pair = report["pairs"][0]
            self.assertEqual(pair["matched"], 5)
            self.assertEqual([pair["reference"], pair["actual"]], ["onnxrt-0", "pluginref-1"])

    def test_rank_and_axis_layouts(self):
        for typ, dtype in [(FP, "f"), (T.DOUBLE, "d")]:
            for axes in (None, [0], [1, 3], [2, 0], [0, 1, 2, 3], [-1], []):
                with self.subTest(typ=typ, axes=axes):
                    x = np.random.RandomState(4).normal(size=(2, 3, 4, 5)).astype(dtype)
                    n = node("MeanVarianceNormalization", ["x"], ["y"])
                    if axes is not None:
                        n.attribute.append(helper.make_attribute("axes", axes, attr_type=7))
                    model = graph([n], [port("x", typ, x.shape)], [port("y", typ, x.shape)])
                    self.check_parity(model, x)

    def test_long_rows_odd_tails_and_irregular_reduced_axes(self):
        for shape in ((2, 3, 1, 23), (3, 3, 5, 9), (2, 3, 8, 729)):
            for dims in ([0, 2, 3], [2, 3], [1, 3]):
                with self.subTest(shape=shape, axes=dims):
                    model = normalization()
                    for boundary in [*model.graph.input, *model.graph.output]:
                        for d, size in zip(
                            boundary.type.tensor_type.shape.dim, shape, strict=True
                        ):
                            d.dim_value = size
                    model.graph.node[2].attribute[0].ints[:] = dims
                    x = np.random.RandomState(9).normal(size=shape).astype("f")
                    self.check_parity(model, x)

    def test_constant_and_empty_inputs(self):
        self.check_parity(normalization(), np.ones((3, 3, 4, 5), dtype="f"))
        for dtype, typ in [("i4", T.INT32), ("f", FP), ("?", T.BOOL), ("f2", T.FLOAT16)]:
            for shape in [(0, 3), (2, 3), ()]:
                with self.subTest(shape=shape, dtype=dtype):
                    m = graph(
                        [node("Identity", ["x"], ["y"])],
                        [port("x", typ, shape)],
                        [port("y", typ, shape)],
                    )
                    x = np.ones(shape, dtype=dtype)
                    self.check_parity(m, x)
        self.save(normalization())
        np.savez(self.root / "empty.npz", x=np.empty((0, 3, 4, 5), dtype="f"))
        report = self.report(
            "run", self.model, "--pluginref", "--load-inputs", self.root / "empty.npz"
        )
        for tensor in report["runners"][0]["iterations"][0]["outputs"]["tensors"]:
            self.assertEqual(tensor["data"], [])

    def test_outputs_follow_graph_selection_and_provider_expansion(self):
        self.save(normalization())
        args = (
            "run",
            self.model,
            "--pluginref",
            "--provider",
            "cpu",
            "--provider",
            "cpu",
            "--dim",
            "batch",
            "3",
            "--onnx-outputs",
            "copy",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--iterations",
            "2",
        )
        result = self.report(*args)
        self.assertEqual([p["matched"] for p in result["pairs"]], [2, 2])
        self.assertEqual(result["pairs"][1]["actual"], "pluginref-2")

    def test_bad_kernel_metadata_fails_before_results_are_written(self):
        self.save(normalization())
        for opts in (
            ["--threads", "1"],
            ["--device", "0"],
            ["--trt", "other.onnx"],
            ["--pluginref"],
        ):
            self.call("run", self.model, "--pluginref", *opts, status=2)
        self.call("run", "plan.engine", "--pluginref", status=2)
        error = self.call("run", self.baseline, "--pluginref", "--dim", "batch", "2", status=2)
        self.assertIn("no reference implementation", error)
        self.assertIn("Relu", error)
        for kind in ("axis", "epsilon", "weights"):
            m = normalization()
            if kind == "axis":
                m.graph.node[-1].attribute[0].ints[:] = [0, 4]
            elif kind == "epsilon":
                m.graph.node[1].attribute[0].f = -0.5
            else:
                m.graph.initializer[0].dims[:] = [1, 3]
            self.save(m, check=False)
            self.call(
                "run",
                self.model,
                "--pluginref",
                "--dim",
                "batch",
                "2",
                "--save-outputs",
                self.output,
                status=2,
            )
            self.assertFalse(self.output.exists())
