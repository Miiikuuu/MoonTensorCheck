# SPDX-License-Identifier: Apache-2.0

"""Exercise rewritten graphs with the ONNX checker, CPU and Polygraphy."""

import os
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto, helper, numpy_helper


class Surgery(GraphCase):
    def edit(self, command, *args, model=None, path=None, verify=True):
        path = path or self.output
        self.call(
            "surgeon",
            command,
            model or self.baseline,
            "-o",
            path,
            *args,
            *(["--verify"] if verify else []),
        )
        onnx.checker.check_model(path, full_check=True)
        return onnx.load(path)

    def reference(self, command, *args):
        path = self.root / "reference.onnx"
        oracle = polygraphy(
            "surgeon",
            command,
            self.baseline,
            "-o",
            path,
            "--no-onnxruntime-shape-inference",
            *args,
        )
        self.assertEqual(oracle.returncode, 0, oracle.stderr + oracle.stdout)
        return path

    def test_cut_and_rejoin_on_a_symbolic_axis(self):
        raw = self.baseline.read_bytes()
        first = self.root / "first.onnx"
        a = self.edit("extract", "--outputs", "positive:auto", path=first)
        b = self.edit("extract", "--inputs", "positive:auto:auto")
        self.assertEqual(len(a.graph.node), 1)
        self.assertEqual(len(a.graph.initializer), 0)
        self.assertEqual(len(b.graph.node), 2)
        self.assertEqual(a.graph.output[0].type, b.graph.input[0].type)
        self.assertEqual(a.graph.output[0].type.tensor_type.shape.dim[0].dim_param, "batch")
        ref = self.reference("extract", "--outputs", "positive:auto")
        for n in (1, 2, 17):
            feeds = {"x": np.random.default_rng(n).normal(size=(n, 2)).astype("f")}
            (intermediate,) = execute(first, feeds)
            np.testing.assert_array_equal(intermediate, execute(ref, feeds)[0], strict=True)
            expected = execute(self.baseline, feeds)
            actual = execute(self.output, {"positive": intermediate})
            for x, y in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(x, y, strict=True)
        self.assertEqual(self.baseline.read_bytes(), raw)

    def test_offline_explicit_input_and_shape_override(self):
        tail = self.root / "tail.onnx"
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent")):
            self.edit(
                "extract",
                "--inputs",
                "positive:[batch,2]:float32",
                "--no-shape-inference",
                verify=False,
                path=tail,
            )
            self.call(
                "surgeon",
                "extract",
                self.baseline,
                "--inputs",
                "positive",
                "--no-shape-inference",
                "-o",
                self.output,
                status=2,
            )
        m = self.edit("sanitize", "--shape", "positive", "3,2", model=tail)
        self.assertEqual(m.graph.input[0].type.tensor_type.shape.dim[0].dim_value, 3)
        self.assertEqual(m.graph.output[1].type.tensor_type.shape.dim[0].dim_value, 3)

    def test_shape_change_replaces_stale_fixed_axes_and_keeps_docstrings(self):
        m = graph(
            [node("Relu", ["x"], ["middle"]), node("Neg", ["middle"], ["y"])],
            [port("x", FP, [2, 2])],
            [port("y", FP, [2, 2])],
        )
        m.graph.value_info.append(port("middle", FP, [2, 2]))
        m.graph.output[0].doc_string = "keep output"
        m.graph.value_info[0].doc_string = "keep value"
        updated = self.edit("sanitize", "--shape", "x", "5,6", model=self.save(m))
        for entry in [
            updated.graph.input[0],
            updated.graph.output[0],
            updated.graph.value_info[0],
        ]:
            self.assertEqual([d.dim_value for d in entry.type.tensor_type.shape.dim], [5, 6])
        self.assertEqual(updated.graph.output[0].doc_string, "keep output")
        self.assertEqual(updated.graph.value_info[0].doc_string, "keep value")
        data = np.arange(-15, 15, dtype="f").reshape(5, 6)
        np.testing.assert_array_equal(
            execute(self.output, {"x": data})[0], -np.maximum(data, 0)
        )

    def test_insert_after_output_and_preserve_other_consumers(self):
        args = ["--inputs", "y", "--outputs", "y", "--name", "flip", "--op", "Neg"]
        model = self.edit("insert", *args)
        self.assertEqual([n.name for n in model.graph.node], ["relu", "add", "flip", "sum"])
        self.assertEqual([x.name for x in model.graph.output], ["y", "sum"])
        oracle = self.reference("insert", *args)
        feed = {"x": np.array([[-1, 0.25], [1.5, 3]], dtype="f")}
        for x, y, z in zip(
            execute(self.output, feed),
            execute(oracle, feed),
            execute(self.baseline, feed),
            strict=True,
        ):
            np.testing.assert_array_equal(x, y, strict=True)
            np.testing.assert_array_equal(x, -z, strict=True)

    def test_replace_an_operation_and_encode_float_attributes(self):
        model = self.edit(
            "insert",
            "--inputs",
            "x",
            "--outputs",
            "positive",
            "--name",
            "new",
            "--op",
            "LeakyRelu",
            "--attrs",
            "alpha=0.25",
        )
        self.assertEqual(
            [n.op_type for n in model.graph.node], ["LeakyRelu", "Add", "ReduceSum"]
        )
        feed = {"x": np.array([[-4, 3]], dtype="f")}
        actual = execute(self.output, feed)
        np.testing.assert_array_equal(actual[0], [[-1, 3]])
        np.testing.assert_array_equal(actual[1], [2])

    def test_integer_scalar_and_list_attributes(self):
        a = self.root / "softmax.onnx"
        model = self.edit(
            "insert",
            "--inputs",
            "y",
            "--outputs",
            "y",
            "--op",
            "Softmax",
            "--attrs",
            "axis=-1",
            path=a,
        )
        attr = model.graph.node[2].attribute[0]
        self.assertEqual(helper.get_attribute_value(attr), -1)
        model = self.edit(
            "insert",
            "--inputs",
            "y",
            "--outputs",
            "y",
            "--op",
            "Transpose",
            "--attrs",
            "perm=[0,1]",
        )
        self.assertEqual(helper.get_attribute_value(model.graph.node[2].attribute[0]), [0, 1])

    def test_mark_all_and_select_live_outputs(self):
        model = self.edit("sanitize", "--outputs", "mark", "all")
        oracle = self.reference("sanitize", "--outputs", "mark", "all")
        self.assertEqual([x.name for x in model.graph.output], ["positive", "y", "sum"])
        x = np.array([[0.25, -3], [3, 7]], dtype="f")
        for a, b in zip(execute(self.output, {"x": x}), execute(oracle, {"x": x}), strict=True):
            np.testing.assert_array_equal(a, b, strict=True)
        for args, names in [
            (["--onnx-outputs", "*", "--onnx-exclude-outputs", "s*"], ["positive", "y"]),
            (["--onnx-outputs-by-type", "Add", "rElU"], ["y", "positive"]),
            (["--onnx-outputs", "[p-r]*", "su?"], ["positive", "sum"]),
        ]:
            result = self.report("run", self.baseline, *args, "--threads", "1")
            tensors = result["runners"][0]["iterations"][0]["outputs"]["tensors"]
            self.assertEqual([t["name"] for t in tensors], names)
        path = self.root / "only.onnx"
        selected = self.edit("sanitize", "--outputs-by-type", "rElU", "--cleanup", path=path)
        self.assertEqual(len(selected.graph.node), 1)

    def test_cleanup_and_sort_preserve_unknown_fields_and_metadata(self):
        source = onnx.load(self.baseline)
        source.graph.node.reverse()
        source.graph.node.append(node("Abs", ["unused"], ["dead"], name="spare"))
        source.graph.initializer.append(
            numpy_helper.from_array(np.ones(2, dtype="f"), "unused")
        )
        helper.set_model_props(source, {"test": "retained"})
        source.graph.input[0].doc_string = "bound"
        self.save(source, check=False)
        opaque = b"\x82\x10\x03raw"
        self.model.write_bytes(self.model.read_bytes() + opaque)
        out = self.edit("sanitize", "--toposort", "--cleanup", model=self.model)
        self.assertEqual([n.name for n in out.graph.node], ["relu", "add", "sum"])
        self.assertEqual(len(out.graph.initializer), 2)
        self.assertEqual(out.metadata_props[0].value, "retained")
        self.assertEqual(out.graph.input[0].doc_string, "bound")
        self.assertIn(opaque, self.output.read_bytes())

    def test_lexical_captures_are_real_dependencies(self):
        sub = helper.make_graph(
            [node("Abs", ["parent"], ["v"])], "sub", [], [port("v", FP, [2])]
        )
        source = graph(
            [
                node("If", ["cond"], ["y"], then_branch=sub, else_branch=sub),
                node("Neg", ["x"], ["parent"]),
            ],
            [port("x", FP, [2]), port("cond", TensorProto.BOOL, [])],
            [port("y", FP, [2])],
        )
        self.save(source, check=False)
        out = self.edit(
            "sanitize", "--toposort", "--cleanup", "--trim-inputs", model=self.model
        )
        self.assertEqual([n.op_type for n in out.graph.node], ["Neg", "If"])
        self.assertEqual(len(out.graph.input), 2)
        result = execute(
            self.output, {"x": np.array([-2, 3], dtype="f"), "cond": np.array(True)}
        )
        np.testing.assert_array_equal(result[0], [2, 3])

    def test_fresh_names_preserve_nested_definitions_across_graph_edits(self):
        def branch(port_name):
            return helper.make_graph(
                [
                    node("Identity", [port_name], ["left__original"]),
                    node("Identity", ["left__original"], ["pair__fp16"]),
                    node("Identity", ["pair__fp16"], ["left__unused"]),
                ],
                "local",
                [],
                [port("left__unused", FP, [1])],
            )

        source = graph(
            [
                node("Split", ["pair"], ["left", "right"]),
                node(
                    "If",
                    ["cond"],
                    ["result"],
                    then_branch=branch("left"),
                    else_branch=branch("right"),
                ),
            ],
            [port("pair", FP, [2]), port("cond", TensorProto.BOOL, [])],
            [port("left", FP, [1]), port("right", FP, [1]), port("result", FP, [1])],
        )
        self.save(source)
        for operation, options, want in [
            ("insert", ["--op", "Neg", "--inputs", "left", "--outputs", "left"], -2),
            (
                "extract",
                ["--inputs", "pair", "left", "cond", "--outputs", "right", "result"],
                8,
            ),
            ("sanitize", ["--fp-to-fp16", "--no-shape-inference"], 2),
        ]:
            path = self.root / f"{operation}.onnx"
            with self.subTest(operation=operation):
                edited = self.edit(operation, *options, model=self.model, path=path)
                outer = {port for op in edited.graph.node for port in op.output}
                self.assertFalse(outer & {"left__original", "pair__fp16", "left__unused"})
                for condition in [True, False]:
                    feed = {"pair": np.array([2, 5], dtype="f"), "cond": np.array(condition)}
                    if operation == "extract":
                        feed["left"] = np.array([8], dtype="f")
                    actual = execute(path, feed)
                    self.assertEqual(actual[-1].item(), want if condition else 5)
        error = self.call(
            "surgeon",
            "insert",
            self.model,
            "--op",
            "Neg",
            "--inputs",
            "left__original",
            "--outputs",
            "right",
            "-o",
            self.output,
            status=2,
        )
        self.assertIn("unknown input", error)
        self.assertFalse(self.output.exists())

    def test_bad_cuts_and_cycles_leave_no_result(self):
        for args in [
            ("extract", "--inputs", "--outputs", "sum"),
            ("extract", "--outputs", "missing"),
            ("sanitize", "--outputs", "u*"),
            ("sanitize", "--outputs", "*", "--exclude-outputs", "*"),
            ("sanitize", "--shape", "x", "1,-4"),
            ("sanitize", "--inputs", "y"),
            ("insert", "--inputs", "sum", "--outputs", "positive", "--op", "Neg"),
            (
                "insert",
                "--inputs",
                "x",
                "--outputs",
                "y",
                "--op",
                "Transpose",
                "--attrs",
                'perm=[1,"x"]',
            ),
            (
                "insert",
                "--inputs",
                "x",
                "--outputs",
                "y",
                "--op",
                "Transpose",
                "--attrs",
                "axis=0",
                "axis=1",
            ),
        ]:
            with self.subTest(args=args):
                self.call(
                    "surgeon", args[0], self.baseline, *args[1:], "-o", self.output, status=2
                )
                self.assertFalse(self.output.exists())
        self.output.write_text("keep")
        self.call("surgeon", "sanitize", self.baseline, "-o", self.output, status=2)
        self.assertEqual(self.output.read_text(), "keep")
