# SPDX-License-Identifier: Apache-2.0

"""Exercise FP16 transforms with shared boundaries and mixed-precision operators."""

import os
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto, helper, numpy_helper

HALF = TensorProto.FLOAT16


class HalfPrecision(GraphCase):
    def convert(self, *args, model=None, verify=True):
        self.call(
            "convert",
            model or self.model,
            "--fp-to-fp16",
            "-o",
            self.output,
            *args,
            *(["--verify"] if verify else []),
        )
        onnx.checker.check_model(self.output, full_check=True)
        return onnx.load(self.output)

    def test_intermediate_output_keeps_one_internal_fp16_definition(self):
        m = self.convert(model=self.changed)
        self.assertTrue(
            all(v.type.tensor_type.elem_type == FP for v in [*m.graph.input, *m.graph.output])
        )
        add = next(n for n in m.graph.node if n.op_type == "Add")
        reduce = next(n for n in m.graph.node if n.op_type == "ReduceSum")
        self.assertEqual(add.output[0], reduce.input[0])
        self.assertNotEqual(add.output[0], "y")
        self.assertEqual([w.data_type for w in m.graph.initializer], [HALF, TensorProto.INT64])
        x = np.arange(-8, 8, dtype="f").reshape(8, 2) / 8
        y, s = execute(self.output, {"x": x})
        expected = np.maximum(x, 0) + 0.125
        np.testing.assert_array_equal(y, expected, strict=True)
        np.testing.assert_array_equal(s, expected.sum(axis=1), strict=True)
        self.call(
            "run",
            self.changed,
            self.output,
            "--threads",
            "1",
            "--iterations",
            "4",
            "--dim",
            "batch",
            "64",
            "--range",
            "-2",
            "2",
            "--atol",
            "0.005",
            "--rtol",
            "0",
        )
        self.call(
            "run",
            self.changed,
            "--threads",
            "1",
            "--fp-to-fp16",
            "--save-outputs",
            self.root / "feeds.json",
            "--iterations",
            "3",
        )
        self.call(
            "run",
            self.output,
            "--name",
            "reloaded",
            "--threads",
            "1",
            "--load-outputs",
            self.root / "feeds.json",
            "--iterations",
            "3",
            "--atol",
            "0",
            "--rtol",
            "0",
        )

    def test_matrix_initializer_and_execution_match_upstream(self):
        source = self.baseline.with_name("matrix.onnx")
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent")):
            transformed = self.convert("--no-shape-inference", model=source, verify=False)
        self.assertEqual(len(transformed.graph.node), 3)
        oracle = self.root / "polygraphy.onnx"
        proc = polygraphy("convert", source, "--fp-to-fp16", "-o", oracle)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        onnx.checker.check_model(oracle, full_check=True)
        expected = numpy_helper.to_array(onnx.load(oracle).graph.initializer[0])
        actual = numpy_helper.to_array(transformed.graph.initializer[0])
        np.testing.assert_array_equal(actual, expected, strict=True)
        for batch in (1, 7, 63):
            data = {"x": np.random.default_rng(batch).normal(size=(batch, 8)).astype("f")}
            np.testing.assert_array_equal(
                execute(self.output, data)[0], execute(oracle, data)[0], strict=True
            )

    def test_shared_precision_boundaries_and_blocked_consumer(self):
        w = numpy_helper.from_array(np.array([1, 2, 3], dtype="f"), "w")
        m = graph(
            [
                node("Mul", ["x", "w"], ["scaled"]),
                node("Add", ["x", "scaled"], ["a"]),
                node("Min", ["scaled", "w"], ["b"]),
                node("Add", ["a", "b"], ["z"]),
            ],
            [port("x", FP, ["n", 3])],
            [port("z", FP, ["n", 3])],
            [w],
        )
        self.save(m)
        changed = self.convert()
        self.assertEqual(changed.graph.initializer[0].data_type, FP)
        casts = [n for n in changed.graph.node if n.op_type == "Cast"]
        self.assertEqual(sum(n.input[0] == "x" for n in casts), 1)
        self.assertEqual(sum(n.input[0] == "w" for n in casts), 1)
        data = {"x": np.arange(-6, 6, dtype="f").reshape(4, 3)}
        np.testing.assert_array_equal(
            execute(self.model, data)[0], execute(self.output, data)[0], strict=True
        )

    def test_constant_attributes_and_storage_boundaries(self):
        raw = np.array(
            [1e-9, -1e-9, 0, -0.0, 20000, -20000, np.inf, -np.inf, np.nan], dtype="f"
        )
        typed = helper.make_tensor("", FP, [len(raw)], raw)
        m = graph(
            [node("Constant", [], ["coef"], value=typed), node("Mul", ["coef", "x"], ["z"])],
            [port("x", FP, [len(raw)])],
            [port("z", FP, [len(raw)])],
        )
        m.graph.value_info.append(port("coef", FP, [len(raw)]))
        self.save(m)
        result = self.convert("--no-shape-inference")
        constant = next(n for n in result.graph.node if n.op_type == "Constant")
        expected = np.array(
            [1e-7, -1e-7, 0, -0.0, 10000, -10000, np.inf, -np.inf, np.nan], dtype="e"
        )
        actual = numpy_helper.to_array(constant.attribute[0].t)
        np.testing.assert_array_equal(actual, expected, strict=True)
        self.assertTrue(np.signbit(actual[3]))

    def test_existing_half_and_missing_metadata_are_rejected_before_writing(self):
        self.call(
            "convert",
            self.baseline,
            "--fp-to-fp16",
            "--no-shape-inference",
            "-o",
            self.output,
            status=2,
        )
        self.assertFalse(self.output.exists())
        self.convert(model=self.baseline)
        dest = self.root / "twice.onnx"
        self.assertIn(
            "already", self.call("convert", self.output, "-o", dest, "--fp-to-fp16", status=2)
        )
        self.assertFalse(dest.exists())
