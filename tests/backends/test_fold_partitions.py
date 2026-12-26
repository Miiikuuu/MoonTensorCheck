# SPDX-License-Identifier: Apache-2.0
"""Check isolated ONNX constant folding against Polygraphy and real ORT failures."""

import os
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import numpy_helper
from test_fold import vector

from cli_support import invoke


def branches(index):
    # "safe" is independent. An invalid Gather should only block "picked".
    return graph(
        [
            node("Mul", ["a", "b"], ["prefix"], name="product"),
            node("Gather", ["prefix", "idx"], ["picked"], name="pick"),
            node("Add", ["a", "b"], ["safe"], name="sum"),
            node("Add", ["x", "picked"], ["out"], name="use_pick"),
            node("Add", ["x", "safe"], ["other"], name="use_sum"),
        ],
        [port("x", FP, [2])],
        [port("out", FP, [2]), port("other", FP, [2])],
        [
            vector("a", 2, 3),
            vector("b", 4, 5),
            numpy_helper.from_array(np.array([index], dtype=np.int64), "idx"),
        ],
    )


def repair(model, dest):
    (idx,) = [t for t in model.graph.initializer if t.name == "idx"]
    idx.CopyFrom(numpy_helper.from_array(np.array([1], dtype=np.int64), "idx"))
    onnx.save(model, dest)
    onnx.checker.check_model(dest, full_check=True)


def constants(model):
    return {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}


class FoldPartitions(GraphCase):
    def fold(self, mode, out, *extra):
        return (
            "surgeon",
            "sanitize",
            self.model,
            "--fold-constants",
            "--partitioning",
            mode,
            "--num-passes",
            "1",
            *extra,
            "-o",
            out,
        )

    def assert_same_outputs(self, reference, candidate):
        for x in [[-8, 0], [0, 1], [0.25, 4]]:
            data = {"x": np.array(x, dtype="f")}
            expected = execute(reference, data)
            actual = execute(candidate, data)
            for a, b in zip(expected, actual, strict=True):
                np.testing.assert_array_equal(a, b, strict=True)

    def test_valid_branches_in_both_modes_match_polygraphy(self):
        self.save(branches(1))
        for mode in ["basic", "recursive"]:
            with self.subTest(mode=mode):
                out = self.root / f"{mode}.onnx"
                ref = self.root / f"reference-{mode}.onnx"
                oracle = polygraphy(*self.fold(mode, ref, "--no-onnxruntime-shape-inference"))
                self.assertEqual(oracle.returncode, 0, oracle.stderr + oracle.stdout)
                self.call(*self.fold(mode, out, "--verify"))
                onnx.checker.check_model(out, full_check=True)
                ours = constants(onnx.load(out))
                upstream = constants(onnx.load(ref))
                self.assertEqual(ours.keys(), {"safe", "picked"})
                self.assertEqual(ours.keys(), upstream.keys())
                for name, tensor in ours.items():
                    np.testing.assert_array_equal(tensor, upstream[name], strict=True)
                self.assert_same_outputs(self.model, out)
                self.assert_same_outputs(ref, out)

    def test_invalid_gather_keeps_only_the_failing_path(self):
        self.save(branches(7))
        original = self.model.read_bytes()
        fixed = self.root / "fixed.onnx"
        repair(onnx.load(self.model), fixed)
        self.call(
            "surgeon", "sanitize", self.model, "--fold-constants", "-o", self.output, status=2
        )
        self.assertFalse(self.output.exists())
        for mode in ["basic", "recursive"]:
            with self.subTest(mode=mode):
                out = self.root / f"{mode}.onnx"
                proc = invoke(*self.fold(mode, out))
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("warning:", proc.stderr)
                self.assertIn("picked", proc.stderr)
                self.assertNotIn("warning:", proc.stdout)
                model = onnx.load(out)
                vals = constants(model)
                np.testing.assert_array_equal(vals["safe"], [6, 8])
                self.assertNotIn("picked", vals)
                self.assertIn("Gather", [n.op_type for n in model.graph.node])
                if mode == "recursive":
                    np.testing.assert_array_equal(vals["prefix"], [8, 15])
                    self.assertNotIn("Mul", [n.op_type for n in model.graph.node])
                else:
                    self.assertNotIn("prefix", vals)
                    self.assertIn("Mul", [n.op_type for n in model.graph.node])
                repaired = self.root / f"fixed-{mode}.onnx"
                repair(model, repaired)
                self.assert_same_outputs(fixed, repaired)
        self.assertEqual(self.model.read_bytes(), original)

    def test_partitioning_survives_unsupported_shape_probe_but_verification_stays_strict(self):
        model = branches(1)
        model.opset_import.append(onnx.helper.make_opsetid("example.custom", 1))
        model.graph.node.extend(
            [
                node("Shape", ["x"], ["dims"], name="shape"),
                node("Unknown", ["x"], ["extra"], name="opaque", domain="example.custom"),
            ]
        )
        model.graph.output.extend(
            [
                port("dims", onnx.TensorProto.INT64, [1]),
                port("extra", FP, [2]),
            ]
        )
        self.save(model)
        proc = invoke(*self.fold("recursive", self.output))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("using declared shapes", proc.stderr)
        result = onnx.load(self.output)
        onnx.checker.check_model(result)
        self.assertIn("Unknown", [n.op_type for n in result.graph.node])
        self.assertEqual(constants(result).keys(), {"dims", "picked", "safe"})
        np.testing.assert_array_equal(constants(result)["dims"], [2])
        verified = self.root / "verified.onnx"
        self.call(*self.fold("recursive", verified, "--verify"), status=2)
        self.assertFalse(verified.exists())

    def test_threshold_configuration_and_no_runtime(self):
        self.save(branches(1))
        limit = self.root / "limited.onnx"
        self.call(*self.fold("recursive", limit, "--fold-size-threshold", "4", "--verify"))
        values = constants(onnx.load(limit))
        self.assertNotIn("safe", values)
        self.assertIn("picked", values)
        self.assert_same_outputs(self.model, limit)
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent.so")):
            self.call(*self.fold("basic", self.output), status=2)
        for flags in [
            ["--partitioning", "basic"],
            ["--fold-constants", "--partitioning", "invalid"],
            ["--fold-constants", "--partitioning", "recursive", "--partitioning", "basic"],
            ["--fold-constants", "--partitioning"],
            ["--fold-constants", "--partitioning", "basic", "--ignore-external-data"],
        ]:
            with self.subTest(flags=flags):
                self.call(
                    "surgeon", "sanitize", self.model, "-o", self.output, *flags, status=2
                )
                self.assertFalse(self.output.exists())
