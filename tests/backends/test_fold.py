# SPDX-License-Identifier: Apache-2.0

"""Check constant folding against ONNX, ONNX Runtime and Polygraphy."""

import json

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto, numpy_helper
from polygraphy.json import load_json


def vector(name, *values):
    return numpy_helper.from_array(np.array(values, dtype="f"), name)


class ConstantFolding(GraphCase):
    def fold(self, *args, path=None):
        path = path or self.output
        self.call(
            "surgeon", "sanitize", self.model, "--fold-constants", *args, "--verify", "-o", path
        )
        onnx.checker.check_model(path, full_check=True)
        return onnx.load(path).graph

    def test_no_input_model_keeps_zero_feeds_and_exact_outputs(self):
        self.save(
            graph(
                [node("Add", ["a", "a"], ["z"])], [], [port("z", FP, [2])], [vector("a", 1, 3)]
            )
        )
        folded = self.fold("--num-passes", "1")
        self.assertEqual(len(folded.node), 0)
        self.assertEqual([t.name for t in folded.initializer], ["z"])
        np.testing.assert_array_equal(execute(self.output, {})[0], [2, 6])
        for stream, poly in [(True, True), (False, False)]:
            feeds = self.root / f"saved-{stream}.json"
            runs = self.call(
                "run",
                self.model,
                "--json",
                "--threads",
                "1",
                "--iterations",
                "3",
                "--save-inputs",
                feeds,
                *(["--polygraphy"] if poly else []),
                *(["--stream"] if stream else []),
            )
            rows = [
                r
                for line in runs.splitlines()
                for r in json.loads(line)["runners"][0]["iterations"]
            ]
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["outputs"]["tensors"][0]["data"], [2, 6])
            if poly:
                self.assertEqual(
                    [load_json(str(f)) for f in sorted(feeds.iterdir())], [[{}]] * 3
                )
            else:
                self.assertEqual(
                    json.loads(feeds.read_text()), {"inputs": [{"tensors": []}] * 3}
                )
            self.call(
                "run",
                self.model,
                self.output,
                "--threads",
                "1",
                "--load-inputs",
                feeds,
                "--atol",
                "0",
                "--rtol",
                "0",
                *(["--stream"] if not stream else []),
            )

    def test_untyped_constant_region_feeding_dynamic_computation(self):
        self.save(
            graph(
                [node("Add", ["a", "b"], ["total"]), node("Mul", ["total", "x"], ["y"])],
                [port("x", FP, ["N", 2])],
                [port("y", FP, ["N", 2])],
                [vector("a", 1, 3), vector("b", 3, 4)],
            )
        )
        raw = self.model.read_bytes()
        folded = self.fold("--fold-size-threshold", "8")
        self.assertEqual([n.op_type for n in folded.node], ["Mul"])
        self.assertEqual([t.name for t in folded.initializer], ["total"])
        np.testing.assert_array_equal(numpy_helper.to_array(folded.initializer[0]), [4, 7])
        ref = self.root / "reference.onnx"
        oracle = polygraphy(
            "surgeon",
            "sanitize",
            self.model,
            "-o",
            ref,
            "--fold-constants",
            "--no-onnxruntime-shape-inference",
        )
        self.assertEqual(oracle.returncode, 0, oracle.stderr + oracle.stdout)
        self.assertEqual(len(onnx.load(ref).graph.node), 1)
        for n in (1, 3, 67):
            data = {"x": np.random.default_rng(n).uniform(-5, 5, (n, 2)).astype("f")}
            expected = execute(self.model, data)[0]
            for candidate in (ref, self.output):
                np.testing.assert_array_equal(
                    execute(candidate, data)[0], expected, strict=True
                )
        limited = self.fold("--fold-size-threshold", "7", path=self.root / "limited.onnx")
        self.assertEqual(len(limited.node), 2)
        self.assertEqual(self.model.read_bytes(), raw)

    def test_static_slice_of_a_dynamic_shape_and_shape_consumers(self):
        self.save(
            graph(
                [
                    node("Shape", ["x"], ["s"], start=-2),
                    node("Add", ["s", "s"], ["double"]),
                    node("Shape", ["x"], ["all"]),
                ],
                [port("x", FP, ["batch", 3, 4])],
                [port("double", TensorProto.INT64, [2]), port("all", TensorProto.INT64, [3])],
            )
        )
        folded = self.fold("--fold-size-threshold", "1K")
        self.assertEqual([n.op_type for n in folded.node], ["Shape"])
        self.assertEqual([w.name for w in folded.initializer], ["double"])
        for n in (1, 17):
            double, shape = execute(self.output, {"x": np.zeros((n, 3, 4), dtype="f")})
            np.testing.assert_array_equal(double, [6, 8])
            np.testing.assert_array_equal(shape, [n, 3, 4])
        untouched = self.fold("--no-fold-shapes", path=self.root / "skip.onnx")
        self.assertEqual(len(untouched.node), 3)
        fixed = self.fold("--shape", "x", "5,3,4", path=self.root / "fixed.onnx")
        self.assertEqual(len(fixed.node), 0)
        self.assertEqual(len(fixed.input), 1)
        static = self.fold(
            "--shape",
            "x",
            "5,3,4",
            "--no-onnxruntime-shape-inference",
            path=self.root / "schema.onnx",
        )
        self.assertEqual(len(static.node), 0)
        for lhs, rhs in zip(fixed.initializer, static.initializer, strict=True):
            self.assertEqual(lhs.name, rhs.name)
            np.testing.assert_array_equal(
                numpy_helper.to_array(lhs), numpy_helper.to_array(rhs), strict=True
            )

    def test_random_values_and_overridable_initializers_remain_live(self):
        self.save(
            graph(
                [
                    node("RandomUniform", [], ["sample"], shape=[2], dtype=FP),
                    node("Add", ["a", "a"], ["z"]),
                ],
                [port("a", FP, [2])],
                [port("sample", FP, [2]), port("z", FP, [2])],
                [vector("a", 1, 3)],
            )
        )
        folded = self.fold()
        self.assertEqual([n.op_type for n in folded.node], ["RandomUniform", "Add"])
        self.assertEqual([t.name for t in folded.initializer], ["a"])
        np.testing.assert_array_equal(
            execute(self.output, {"a": np.array([7, 3], dtype="f")})[1], [14, 6]
        )

    def test_invalid_limits_do_not_write_output(self):
        for args in [
            ("--fold-size-threshold", "1M"),
            ("--fold-constants", "--num-passes", "0"),
            ("--fold-constants", "--fold-size-threshold", "2G"),
            ("--fold-constants", "--fold-size-threshold", "-1"),
            ("--fold-constants", "--fold-size-threshold", "1x"),
        ]:
            self.call("surgeon", "sanitize", self.baseline, *args, "-o", self.output, status=2)
            self.assertFalse(self.output.exists())
