# SPDX-License-Identifier: Apache-2.0
"""Static ONNX shape inference, with the native runtime deliberately unavailable."""

import os
import sys
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import numpy_helper
from test_fallback_shapes import contract

from cli_support import invoke

STATIC = "--no-onnxruntime-shape-inference"


class StaticShapes(GraphCase):
    def setUp(self):
        super().setUp()
        self.tmp = self.root / "scratch space"
        self.tmp.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                MTC_ONNXRUNTIME_LIBRARY=str(self.root / "no-runtime.so"),
                MTC_PYTHON=sys.executable,
                TMPDIR=str(self.tmp),
            )
        )

    def tearDown(self):
        self.assertEqual(list(self.tmp.iterdir()), [])
        super().tearDown()

    def edit(self, *args, model=None, dest=None):
        path = dest or self.output
        self.call("surgeon", args[0], model or self.baseline, STATIC, *args[1:], "-o", path)
        onnx.checker.check_model(path, full_check=True)
        return onnx.load(path)

    def reference(self, *args):
        path = self.root / "oracle.onnx"
        # Polygraphy leaves temporary ONNX copies behind on this code path.
        # Keep the directory used to check our own cleanup independent.
        with patch.dict(os.environ, TMPDIR=str(self.root)):
            result = polygraphy(
                "surgeon", args[0], self.baseline, STATIC, *args[1:], "-o", path
            )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        return onnx.load(path)

    def test_preserve_symbolic_batch_and_infer_cut_points_without_a_runtime(self):
        got = self.edit("sanitize")
        expected = self.reference("sanitize")
        self.assertEqual(contract(got), contract(expected))
        self.assertEqual(contract(got)["positive"], port("positive", FP, ["batch", 2]).type)
        tail = self.root / "tail.onnx"
        args = ["extract", "--shape-inference", "--inputs", "positive:auto:auto"]
        actual = self.edit(*args, dest=tail)
        self.assertEqual(contract(actual), contract(self.reference(*args)))
        for n in (1, 7):
            x = np.arange(n * 2, dtype="f").reshape(n, 2) - 2
            for left, right in zip(
                execute(tail, {"positive": np.maximum(x, 0)}),
                execute(self.baseline, {"x": x}),
                strict=True,
            ):
                np.testing.assert_array_equal(left, right, strict=True)
        self.call(
            "surgeon",
            "sanitize",
            self.baseline,
            "--shape-inference",
            "-o",
            self.root / "native.onnx",
            status=2,
        )

    def test_clear_stale_shapes_and_keep_input_aliases_and_docs(self):
        model = graph(
            [node("Relu", ["x"], ["middle"]), node("Neg", ["middle"], ["y"])],
            [port("x", FP, [1, 2])],
            [port("y", FP, [1, 2]), port("x", FP, [1, 2])],
        )
        model.graph.value_info.append(port("middle", FP, [1, 2]))
        model.graph.value_info[0].doc_string = "intermediate"
        model.graph.output[0].doc_string = "out"
        self.save(model)
        before = self.model.read_bytes()
        got = self.edit("sanitize", "--override-inputs", "x:[rows,4]", model=self.model)
        for entry in [*got.graph.input, *got.graph.value_info, *got.graph.output]:
            self.assertEqual(entry.type, port(entry.name, FP, ["rows", 4]).type)
        self.assertEqual(got.graph.value_info[0].doc_string, "intermediate")
        self.assertEqual(got.graph.output[0].doc_string, "out")
        self.assertEqual(self.model.read_bytes(), before)

    def test_explicit_cut_shape_replaces_old_output_and_retained_dimensions(self):
        model = graph(
            [
                node("Relu", ["x"], ["cut"]),
                node("Neg", ["cut"], ["middle"]),
                node("Abs", ["middle"], ["y"]),
            ],
            [port("x", FP, [1, 2])],
            [port("y", FP, [1, 2])],
        )
        model.graph.value_info.append(port("middle", FP, [1, 2]))
        self.save(model)
        x = np.arange(-5, 5, dtype="f").reshape(5, 2)
        for dtype in ("auto", "float32"):
            dest = self.root / f"{dtype}.onnx"
            edited = self.edit(
                "extract", "--inputs", f"cut:[5,2]:{dtype}", model=self.model, dest=dest
            )
            for key in ("cut", "middle", "y"):
                self.assertEqual(contract(edited)[key], port(key, FP, [5, 2]).type)
            np.testing.assert_array_equal(execute(dest, {"cut": x})[0], np.abs(x))

    def test_convert_external_weight_and_infer_without_executing_model(self):
        data = np.arange(8, dtype="f").reshape(2, 4)
        source = graph(
            [node("MatMul", ["x", "w"], ["z"]), node("Relu", ["z"], ["y"])],
            [port("x", FP, ["rows", 2])],
            [port("y", FP, ["rows", 4])],
            [numpy_helper.from_array(data, "w")],
        )
        onnx.save_model(
            source,
            self.model,
            save_as_external_data=True,
            location="weights.bin",
            size_threshold=0,
        )
        self.call(
            "convert",
            self.model,
            self.output,
            "--do-shape-inference",
            STATIC,
            "--save-external-data",
            "result.bin",
            "--external-data-size-threshold",
            "0",
        )
        onnx.checker.check_model(self.output, full_check=True)
        got = onnx.load(self.output)
        self.assertEqual(contract(got)["z"], port("z", FP, ["rows", 4]).type)
        self.assertEqual((self.root / "result.bin").read_bytes(), data.tobytes())
        x = np.array([[1, -1], [2, 0]], dtype="f")
        np.testing.assert_array_equal(
            execute(self.output, {"x": x})[0], np.maximum(0, x @ data)
        )

    def test_conversion_and_insert_do_not_request_a_native_shape_probe(self):
        got = self.edit("sanitize", "--fp-to-fp16")
        self.assertTrue(any(n.op_type == "Cast" for n in got.graph.node))
        output = self.root / "negated.onnx"
        inserted = self.edit(
            "insert", "--op", "Neg", "--inputs", "y", "--outputs", "y", dest=output
        )
        self.assertEqual(contract(inserted)["sum"], port("sum", FP, ["batch"]).type)
        x = np.array([[-1, 0.5], [1, 2]], dtype="f")
        np.testing.assert_array_equal(execute(output, {"x": x})[0], -np.maximum(0, x))

    def test_insert_cast_reinfers_output_and_consumers_but_keeps_input_alias(self):
        model = graph(
            [
                node("Relu", ["x"], ["y"]),
                node("Identity", ["y"], ["middle"]),
                node("Identity", ["middle"], ["z"]),
            ],
            [port("x", FP, ["batch", 2])],
            [port(key, FP, ["batch", 2]) for key in ("y", "z", "x")],
        )
        model.graph.value_info.append(port("middle", FP, ["batch", 2]))
        model.graph.value_info[0].doc_string = "retained"
        model.graph.output[0].doc_string = "converted"
        self.save(model)
        got = self.edit(
            "insert",
            "--op",
            "Cast",
            "--attrs",
            "to=7",
            "--inputs",
            "y",
            "--outputs",
            "y",
            model=self.model,
        )
        types = contract(got)
        for key in ("y", "middle", "z"):
            self.assertEqual(types[key], port(key, onnx.TensorProto.INT64, ["batch", 2]).type)
        self.assertEqual(types["x"], port("x", FP, ["batch", 2]).type)
        self.assertEqual(len(types), len(got.graph.value_info) + 3)
        self.assertEqual(got.graph.output[0].doc_string, "converted")
        self.assertIn("retained", [v.doc_string for v in got.graph.value_info])
        x = np.array([[-1, 0.5], [1.5, 2]], dtype="f")
        y, z, original = execute(self.output, {"x": x})
        np.testing.assert_array_equal(y, np.maximum(0, x).astype(np.int64), strict=True)
        np.testing.assert_array_equal(z, y, strict=True)
        np.testing.assert_array_equal(original, x, strict=True)

    def test_extract_with_a_new_input_type_reinfers_downstream_types(self):
        self.save(
            graph(
                [node("Relu", ["x"], ["cut"]), node("Identity", ["cut"], ["y"])],
                [port("x", FP, [1, 2])],
                [port("y", FP, [1, 2])],
            )
        )
        got = self.edit("extract", "--inputs", "cut:auto:int64", model=self.model)
        self.assertEqual(contract(got)["y"], port("y", onnx.TensorProto.INT64, [1, 2]).type)
        x = np.array([[2, -3]], dtype=np.int64)
        np.testing.assert_array_equal(execute(self.output, {"cut": x})[0], x, strict=True)

    def test_invalid_options_and_python_errors_leave_no_graph(self):
        python = self.root / "broken python"
        marker = self.root / "started"
        python.write_text(
            f"#!{sys.executable}\nfrom pathlib import Path\n"
            "Path(__file__).with_name('started').touch()\n"
            "raise ImportError('onnx unavailable for test')\n"
        )
        python.chmod(0o700)
        with patch.dict(os.environ, MTC_PYTHON=str(python)):
            for flag in [
                STATIC,
                "--ignore-external-data",
                "--no-shape-inference",
                "--force-fallback-shape-inference",
            ]:
                with self.subTest(flag=flag):
                    self.call(
                        "surgeon",
                        "sanitize",
                        self.changed,
                        STATIC,
                        flag,
                        "-o",
                        self.output,
                        status=2,
                    )
                    self.assertFalse(marker.exists())
            plain = self.root / "copy.onnx"
            self.call("surgeon", "sanitize", self.changed, "-o", plain)
            self.assertFalse(marker.exists())
            fail = invoke("surgeon", "sanitize", self.changed, STATIC, "-o", self.output)
            self.assertEqual(fail.returncode, 2, fail.stdout + fail.stderr)
            self.assertTrue(marker.exists())
            self.assertIn("ONNX shape inference failed", fail.stderr)
            self.assertIn("onnx unavailable for test", fail.stderr)
            self.assertFalse(self.output.exists())

    def test_verification_still_needs_a_runtime_and_respects_existing_files(self):
        args = ["surgeon", "sanitize", self.baseline, STATIC, "-o", self.output]
        self.call(*args, "--verify", status=2)
        self.assertFalse(self.output.exists())
        self.output.write_bytes(b"keep")
        self.call(*args, status=2)
        self.assertEqual(self.output.read_bytes(), b"keep")
