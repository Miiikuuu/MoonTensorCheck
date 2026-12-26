# SPDX-License-Identifier: Apache-2.0
"""Compare one-sample shape specialization with Polygraphy and CPU execution."""

import json
import os
import sys
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto as T
from onnx import helper
from polygraphy.json import save_json

from cli_support import EXAMPLES, invoke

FORCE = "--force-fallback-shape-inference"


def contract(model):
    g = model.graph
    return {p.name: p.type for p in [*g.input, *g.output, *g.value_info]}


def coords():
    return graph(
        [
            node("NonZero", ["x"], ["indices"], name="find"),
            node("Transpose", ["indices"], ["coords"], name="rows", perm=[1, 0]),
        ],
        [port("x", FP, ["batch", 2])],
        [port("coords", T.INT64, ["count", 2])],
    )


class FallbackInference(GraphCase):
    def edit(self, command, *args, model=None, dest=None):
        path = dest or self.output
        self.call("surgeon", command, model or self.model, FORCE, *args, "--verify", "-o", path)
        onnx.checker.check_model(path, full_check=True)
        return onnx.load(path)

    def reference(self, command, *args, model=None):
        path = self.root / "reference.onnx"
        ref = polygraphy("surgeon", command, model or self.model, FORCE, *args, "-o", path)
        self.assertEqual(ref.returncode, 0, ref.stderr + ref.stdout)
        return onnx.load(path)

    def test_same_input_shape_different_output_lengths_and_first_saved_feed(self):
        model = coords()
        model.graph.output[0].doc_string = "coordinates"
        self.save(model)
        original = self.model.read_bytes()
        values = np.array([[1, 0], [0, -1], [2, 3]], dtype=np.float32)
        for n, x in [(4, values), (0, np.zeros_like(values))]:
            with self.subTest(n=n):
                feeds = self.root / f"feeds{n}.json"
                save_json([{"x": x}, {"x": np.ones((5, 2), dtype=np.float32)}], str(feeds))
                args = ["--load-inputs", feeds]
                dest = self.root / f"shapes{n}.onnx"
                got = self.edit("sanitize", *args, dest=dest)
                oracle = self.reference("sanitize", *args)
                self.assertEqual(contract(got), contract(oracle))
                self.assertEqual(contract(got)["x"], port("x", FP, [3, 2]).type)
                self.assertEqual(
                    contract(got)["indices"], port("indices", T.INT64, [2, n]).type
                )
                self.assertEqual(contract(got)["coords"], port("coords", T.INT64, [n, 2]).type)
                self.assertEqual(got.graph.output[0].doc_string, "coordinates")
                np.testing.assert_array_equal(
                    execute(dest, {"x": x})[0], np.argwhere(x), strict=True
                )
        self.assertEqual(self.model.read_bytes(), original)

    def test_indexed_probe_reads_only_the_first_record(self):
        self.save(coords())
        data = self.root / "indexed.json"
        row = {"name": "x", "shape": [1, 2], "dtype": "float32", "data": [1, 0]}
        # The next record is valid JSON with an invalid tensor contract.
        # A full-file check must reject it. A shape probe never requests it.
        second = {"tensors": [{**row, "shape": [3, 2]}]}
        rows = [{"tensors": [row]}, second]
        data.write_text(json.dumps({"inputs": rows}) + " " * 262144)
        self.call("inspect", "data", data, status=2)
        got = self.edit("sanitize", "--load-inputs", data)
        self.assertEqual(contract(got)["coords"], port("coords", T.INT64, [1, 2]).type)

    def test_extract_generated_original_feed_and_keep_explicit_cut_metadata(self):
        options = ["--model-input-shapes", "x:[3,2]", "--inputs", "positive:auto:auto"]
        got = self.edit("extract", *options, model=self.baseline)
        oracle = self.reference("extract", *options, model=self.baseline)
        self.assertEqual(contract(got), contract(oracle))
        self.assertEqual(contract(got)["positive"], port("positive", FP, [3, 2]).type)
        x = np.arange(-3, 3, dtype="f").reshape(3, 2)
        for left, right in zip(
            execute(self.output, {"positive": np.maximum(0, x)}),
            execute(self.baseline, {"x": x}),
            strict=True,
        ):
            np.testing.assert_array_equal(left, right, strict=True)
        options[-1] = "positive:[rows,2]:float32"
        explicit = self.edit(
            "extract", *options, model=self.baseline, dest=self.root / "symbol.onnx"
        )
        self.assertEqual(contract(explicit)["positive"], port("positive", FP, ["rows", 2]).type)

    def test_symbolic_inputs_static_sample_and_stale_value_info(self):
        model = onnx.load(self.baseline)
        model.graph.value_info.append(port("positive", FP, [99, 2]))
        self.save(model)
        got = self.edit("sanitize", "--override-input-shapes", "x:[4,2]", "--seed", "7")
        self.assertEqual(contract(got)["positive"], port("positive", FP, [4, 2]).type)
        self.assertEqual(contract(got)["sum"], port("sum", FP, [4]).type)
        oracle = self.reference("sanitize", "--override-inputs", "x:[4,2]", model=self.baseline)
        self.assertEqual(contract(got), contract(oracle))

    def test_subset_probe_invalidates_stale_internal_and_former_output_shapes(self):
        model = graph(
            [
                node("Relu", ["x"], ["positive"]),
                node("Neg", ["positive"], ["former"]),
                node("Abs", ["former"], ["y"]),
            ],
            [port("x", FP, [1, 2])],
            [port("former", FP, [1, 2]), port("y", FP, [1, 2])],
        )
        model.graph.value_info.append(port("positive", FP, [1, 2]))
        model.graph.value_info[0].doc_string = "keep intermediate"
        model.graph.output[0].doc_string = "keep former output"
        self.save(model)
        original = self.model.read_bytes()
        got = self.edit("extract", "--shape", "x", "3,2", "--outputs", "y")
        self.assertEqual(contract(got)["y"], port("y", FP, [3, 2]).type)
        internal = {v.name: v for v in got.graph.value_info}
        self.assertEqual(internal["positive"].doc_string, "keep intermediate")
        self.assertEqual(internal["former"].doc_string, "keep former output")
        for entry in internal.values():
            self.assertEqual(entry.type.tensor_type.elem_type, FP)
            self.assertFalse(entry.type.tensor_type.HasField("shape"))
        inferred = onnx.shape_inference.infer_shapes(got, strict_mode=True)
        for name in ["positive", "former"]:
            self.assertEqual(contract(inferred)[name], port(name, FP, [3, 2]).type)
        x = np.arange(-3, 3, dtype="f").reshape(3, 2)
        np.testing.assert_array_equal(execute(self.output, {"x": x})[0], np.maximum(x, 0))
        self.assertEqual(self.model.read_bytes(), original)

    def test_trusted_loader_reads_one_row_without_lookahead(self):
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))
        self.save(coords())
        script = self.root / "feed data.py"
        script.write_text(
            "import numpy as np\n"
            "def rows():\n"
            "    yield {'x': np.array([[0, -2]], dtype=np.float32)}\n"
            "    raise AssertionError('read past the first sample')\n"
        )
        got = self.edit("sanitize", "--data-loader-script", f"{script}:rows")
        self.assertEqual(contract(got)["coords"], port("coords", T.INT64, [1, 2]).type)
        script.write_text("def load_data():\n    return []\n")
        self.assertIn("no samples", self.fail_edit("--data-loader-script", script))

    def test_scalar_output_and_no_inputs_or_no_layers(self):
        self.save(
            graph(
                [node("ReduceSum", ["x"], ["y"], keepdims=0)],
                [port("x", FP, ["batch", 2])],
                [port("y", FP, [])],
            )
        )
        got = self.edit("sanitize", "--dim", "batch", "2", "--values", "x", "1,2,3,4")
        self.assertEqual(contract(got)["y"], port("y", FP, []).type)
        constant = helper.make_tensor("data", T.INT64, [2], [4, 5])
        self.save(
            graph(
                [node("Constant", [], ["c"], value=constant)], [], [port("c", T.INT64, [None])]
            )
        )
        got = self.edit("sanitize", dest=self.root / "constant.onnx")
        self.assertEqual(contract(got)["c"], port("c", T.INT64, [2]).type)
        x = port("x", FP, ["batch", 2])
        self.save(graph([], [x], [x]))
        got = self.edit(
            "sanitize",
            "--load-input-data",
            EXAMPLES / "ascend/inputs.json",
            dest=self.root / "identity.onnx",
        )
        self.assertEqual(contract(got)["x"], port("x", FP, [1, 2]).type)

    def fail_edit(self, *args, command="sanitize", force=True):
        dest = self.root / "invalid.onnx"
        flags = [FORCE] if force else []
        proc = invoke("surgeon", command, self.model, *flags, *args, "-o", dest)
        self.assertEqual(proc.returncode, 2, f"{args}\n{proc.stdout}\n{proc.stderr}")
        self.assertIn("error:", proc.stderr)
        self.assertFalse(dest.exists())
        return proc.stderr

    def test_invalid_options_fail_before_executing_a_loader(self):
        self.save(coords())
        script = self.root / "unwanted.py"
        marker = self.root / "executed"
        script.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\n")
        for args in [
            [FORCE],
            ["--no-shape-inference"],
            ["--do-shape-inference"],
            ["--ignore-external-data"],
            ["--seed", "9"],
            ["--load-inputs", "absent.json"],
            ["--override-inputs", "x:[2,2]", "x:[3,2]"],
            ["--shape", "x", "2,2", "--override-input-shapes", "x:[1,2]"],
            ["--outputs", "missing"],
        ]:
            with self.subTest(args=args):
                self.fail_edit(*args, "--data-loader-script", script)
        self.fail_edit("--data-loader-script", script, force=False)
        self.fail_edit(
            "--op",
            "Neg",
            "--inputs",
            "x",
            "--outputs",
            "x",
            "--data-loader-script",
            script,
            command="insert",
        )
        self.fail_edit("--model-inputs", "x:[2,2]", command="extract", force=False)
        self.fail_edit("--load-inputs")
        self.assertFalse(marker.exists())

    def test_bad_feed_and_runtime_failure_never_publish_a_graph(self):
        self.save(coords())
        for i, feed in enumerate(
            [
                {"x": np.zeros((1, 3), dtype="f")},
                {"x": np.zeros((1, 2), dtype=np.int32)},
                {"wrong": np.zeros((1, 2), dtype="f")},
            ]
        ):
            data = self.root / f"bad{i}.json"
            save_json([feed], str(data))
            self.fail_edit("--load-inputs", data)
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "missing.so")):
            self.fail_edit()
        self.save(
            graph(
                [node("Gather", ["x", "i"], ["out"])],
                [port("x", FP, [2]), port("i", T.INT64, [1])],
                [port("out", FP, [1])],
            )
        )
        self.fail_edit("--values", "i", "2")
