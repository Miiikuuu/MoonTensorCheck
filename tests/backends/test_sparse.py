# SPDX-License-Identifier: Apache-2.0

"""Differential checks for 2:4 pruning and weightless ONNX files."""

import ml_dtypes
import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import helper, numpy_helper


def matrix(values, typed=False):
    raw = numpy_helper.from_array(values, "w")
    dtype = raw.data_type
    if typed:
        raw = helper.make_tensor("w", dtype, values.shape, values.flatten())
    return graph(
        [node("MatMul", ["x", "w"], ["y"], name="product")],
        [port("x", dtype, ["N", values.shape[0]])],
        [port("y", dtype, ["N", values.shape[1]])],
        [raw],
    )


def weight(path):
    return numpy_helper.to_array(onnx.load(path).graph.initializer[0])


def pruned(data, axis):
    result = np.moveaxis(data, axis, -1).copy()
    groups = result.reshape(-1, 4)
    indices = np.argsort(np.abs(groups.astype("d")), axis=-1, kind="stable")
    np.put_along_axis(groups, indices[:, :2], 0, axis=-1)
    return np.moveaxis(result, -1, axis)


class Sparsity(GraphCase):
    def upstream(self, action, source, name):
        out = self.root / (name + ".onnx")
        proc = polygraphy("surgeon", action, source, "-o", out)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        return out

    def test_matrix_pruning_agrees_with_polygraphy_and_is_idempotent(self):
        for dtype in ("f", "e"):
            with self.subTest(dtype=dtype):
                values = np.random.default_rng(42).integers(-8, 8, size=(32, 13)).astype(dtype)
                values[:4, 0] = [1, -1, 1, -1]
                model = matrix(values)
                model.doc_string = "retain this description"
                model.graph.initializer[0].doc_string = "retain this tensor"
                self.save(model)
                raw = self.model.read_bytes()
                report = self.report(
                    "inspect", "sparsity", self.model, "--require-sparse", status=1
                )
                self.assertEqual((report["eligible"], report["sparse"]), (1, 0))
                self.assertEqual(report["weights"][0]["groups"], 104)
                self.assertGreater(report["weights"][0]["violations"], 0)
                result = self.root / f"{dtype}.onnx"
                ref = self.upstream("prune", self.model, f"ref-{dtype}")
                self.call("surgeon", "prune", self.model, "-o", result, "--verify")
                onnx.checker.check_model(result, full_check=True)
                report = self.report("inspect", "sparsity", result, "--require-sparse")
                self.assertEqual(report["weights"][0]["violations"], 0)
                np.testing.assert_array_equal(weight(result), pruned(values, 0), strict=True)
                np.testing.assert_array_equal(weight(result), weight(ref), strict=True)
                feed = {"x": np.arange(64, dtype=dtype).reshape(2, 32)}
                np.testing.assert_array_equal(
                    execute(result, feed)[0], execute(ref, feed)[0], strict=True
                )
                new = onnx.load(result)
                self.assertEqual(new.doc_string, model.doc_string)
                self.assertEqual(new.graph.initializer[0].doc_string, "retain this tensor")
                again = self.root / f"again-{dtype}.onnx"
                self.call("surgeon", "prune", result, "-o", again)
                self.assertEqual(result.read_bytes(), again.read_bytes())
                self.assertEqual(self.model.read_bytes(), raw)

    def test_bfloat_and_typed_storage_preserve_shape_and_bits(self):
        for i, dtype in enumerate((np.float32, np.float16, ml_dtypes.bfloat16)):
            for typed in [True, False]:
                with self.subTest(dtype=dtype, typed=typed):
                    data = np.arange(-16, 16).reshape(8, 4).astype(dtype)
                    self.save(matrix(data, typed=typed))
                    path = self.root / f"{i}-{typed}.onnx"
                    self.call("surgeon", "prune", self.model, "-o", path)
                    onnx.checker.check_model(path)
                    np.testing.assert_array_equal(
                        weight(path).view(f"u{data.itemsize}"),
                        pruned(data, 0).view(f"u{data.itemsize}"),
                        strict=True,
                    )
                    self.call("inspect", "sparsity", path, "--require-sparse")

    def test_conv_gemm_and_transpose_trace_correct_axes(self):
        conv = np.arange(1, 2 * 8 * 3 * 3 + 1, dtype="f").reshape(2, 8, 3, 3)
        gemm = np.arange(1, 25, dtype="f").reshape(3, 8)
        m = graph(
            [
                node("Conv", ["x", "filter"], ["y"]),
                node("Gemm", ["a", "w"], ["b"], transB=1),
                node("Transpose", ["other"], ["wt"], perm=[1, 0]),
                node("MatMul", ["a", "wt"], ["c"]),
            ],
            [port("x", FP, [1, 8, 4, 4]), port("a", FP, [2, 8])],
            [port("y", FP, [1, 2, 2, 2]), port("b", FP, [2, 3]), port("c", FP, [2, 3])],
            [
                numpy_helper.from_array(conv, "filter"),
                numpy_helper.from_array(gemm, "w"),
                numpy_helper.from_array(-gemm, "other"),
            ],
        )
        self.save(m)
        report = self.report("inspect", "sparsity", self.model)
        self.assertEqual([w["axis"] for w in report["weights"]], [1, 1, 1])
        self.call("surgeon", "prune", self.model, "-o", self.output, "--verify")
        expected = self.upstream("prune", self.model, "ref")
        for a, b in zip(
            onnx.load(self.output).graph.initializer,
            onnx.load(expected).graph.initializer,
            strict=True,
        ):
            np.testing.assert_array_equal(
                numpy_helper.to_array(a), numpy_helper.to_array(b), strict=True
            )

    def test_batched_matmul_and_non_involutive_permutation(self):
        w = np.arange(1, 49, dtype="f").reshape(3, 2, 8)
        self.save(
            graph(
                [
                    node("Transpose", ["w"], ["wt"], perm=[1, 2, 0]),
                    node("MatMul", ["x", "wt"], ["y"]),
                ],
                [port("x", FP, [2, 1, 8])],
                [port("y", FP, [2, 1, 3])],
                [numpy_helper.from_array(w, "w")],
            )
        )
        self.assertEqual(
            self.report("inspect", "sparsity", self.model)["weights"][0]["axis"], 2
        )
        self.call("surgeon", "prune", self.model, "-o", self.output, "--verify")
        np.testing.assert_array_equal(weight(self.output), pruned(w, 2))

    def test_skips_ineligible_conflicting_and_explicitly_excluded_weights(self):
        self.save(matrix(np.ones((6, 3), "f")))
        report = self.report("inspect", "sparsity", self.model, "--require-sparse", status=1)
        self.assertEqual(report["eligible"], 0)
        self.assertIn("four", report["skipped"]["w"])
        m = matrix(np.ones((4, 4), "f"))
        m.graph.node.append(node("MatMul", ["w", "y"], ["z"]))
        m.graph.output.append(port("z", FP, [4, 4]))
        self.save(m)
        self.assertIn(
            "conflicting", self.report("inspect", "sparsity", self.model)["skipped"]["w"]
        )
        self.save(matrix(np.ones((4, 3), "f")))
        exclude = self.root / "exclude.txt"
        exclude.write_text("w\n")
        for action in ["prune", "weight-strip"]:
            path = self.root / (action + ".onnx")
            self.call("surgeon", action, self.model, "--exclude-list", exclude, "-o", path)
            self.assertEqual(path.read_bytes(), self.model.read_bytes())
        exclude.write_text("missing\n")
        self.call(
            "surgeon",
            "prune",
            self.model,
            "--exclude-list",
            exclude,
            "-o",
            self.output,
            status=2,
        )
        self.assertFalse(self.output.exists())

    def test_nonfinite_prune_fails_before_writing(self):
        for x in [np.nan, np.inf, -np.inf]:
            self.save(matrix(np.full((4, 3), x, dtype="f")))
            error = self.call("surgeon", "prune", self.model, "-o", self.output, status=2)
            self.assertIn("nonfinite", error)
            self.assertFalse(self.output.exists())


class Weightless(GraphCase):
    def test_strip_and_reconstruct_with_polygraphy_in_both_directions(self):
        values = np.random.default_rng(42).normal(size=(128, 64)).astype("f")
        for sparse in [False, True]:
            with self.subTest(sparse=sparse):
                m = matrix(pruned(values, 0) if sparse else values)
                m.doc_string = "local graph"
                self.save(m)
                base = self.root / str(sparse)
                base.mkdir()
                stripped = base / "stripped.onnx"
                self.call("surgeon", "weight-strip", self.model, "-o", stripped)
                self.assertLess(stripped.stat().st_size, self.model.stat().st_size // 10)
                template = onnx.load(stripped)
                self.assertEqual(template.doc_string, "local graph-TRT_WEIGHTLESS")
                w = template.graph.initializer[0]
                self.assertEqual(w.raw_data, b"")
                self.assertEqual(
                    w.doc_string, "TRT_WEIGHTLESS/" + ("SPARSE_2_4" if sparse else "")
                )
                upstream = base / "upstream.onnx"
                cross = base / "cross.onnx"
                for action, source, result in [
                    ("weight-strip", self.model, upstream),
                    ("weight-reconstruct", stripped, cross),
                ]:
                    proc = polygraphy("surgeon", action, source, "-o", result)
                    self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
                self.assertEqual(
                    onnx.load(upstream).graph.initializer[0].doc_string, w.doc_string
                )
                onnx.checker.check_model(cross, full_check=True)
                self.assertEqual(weight(cross).shape, values.shape)
                self.assertEqual(
                    self.report("inspect", "sparsity", cross)["sparse"], int(sparse)
                )
                expected = np.random.RandomState(42).randn(*values.shape).astype("f")
                if sparse:
                    expected = pruned(expected, 0)
                for i, source in enumerate((upstream, stripped)):
                    output = base / f"reconstructed-{i}.onnx"
                    self.call(
                        "surgeon",
                        "weight-reconstruct",
                        source,
                        "-o",
                        output,
                        "--seed",
                        "42",
                        "--verify",
                    )
                    onnx.checker.check_model(output, full_check=True)
                    np.testing.assert_array_equal(weight(output), expected, strict=True)
                    self.assertEqual(onnx.load(output).doc_string, "local graph")
                    self.assertEqual(onnx.load(output).graph.initializer[0].doc_string, "")
                    np.testing.assert_array_equal(
                        execute(output, {"x": np.eye(128, dtype="f")})[0], expected, strict=True
                    )

    def test_typed_fields_removed_and_unrelated_payloads_survive(self):
        weights = np.arange(24, dtype="f").reshape(8, 3)
        m = matrix(weights, typed=True)
        m.graph.node[0].output[0] = "mid"
        m.graph.node.append(node("Add", ["mid", "bias"], ["y"]))
        m.graph.initializer.append(helper.make_tensor("bias", FP, [], [0.25]))
        self.save(m)
        self.call("surgeon", "weight-strip", self.model, "-o", self.output)
        w, bias = onnx.load(self.output).graph.initializer
        self.assertEqual(len(w.float_data), 0)
        self.assertEqual(w.raw_data, b"")
        self.assertEqual(bias, m.graph.initializer[1])
        restored = self.root / "restored.onnx"
        self.call("surgeon", "weight-reconstruct", self.output, "-o", restored, "--verify")
        self.assertEqual(onnx.load(restored).graph.initializer[1], bias)
        self.assertFalse(np.array_equal(weight(restored), weights))

    def test_limits_missing_axes_and_invalid_markers_never_overwrite_payloads(self):
        m = matrix(np.ones((4, 4), "f"))
        self.save(m)
        stripped = self.root / "stripped.onnx"
        self.call("surgeon", "weight-strip", self.model, "-o", stripped)
        self.assertIn(
            "byte limit",
            self.call(
                "surgeon",
                "weight-reconstruct",
                stripped,
                "--max-bytes",
                "63",
                "-o",
                self.output,
                status=2,
            ),
        )
        m.graph.initializer[0].doc_string = "TRT_WEIGHTLESS/"
        self.save(m)
        self.assertIn(
            "existing data",
            self.call("surgeon", "weight-reconstruct", self.model, "-o", self.output, status=2),
        )
        m = onnx.load(stripped)
        m.graph.initializer[0].doc_string = "TRT_WEIGHTLESS/UNKNOWN"
        self.save(m, check=False)
        self.assertIn(
            "unknown weightless",
            self.call("surgeon", "weight-reconstruct", self.model, "-o", self.output, status=2),
        )
        m.graph.initializer[0].doc_string = "TRT_WEIGHTLESS/SPARSE_2_4"
        m.graph.node[0].op_type = "Add"
        self.save(m, check=False)
        self.assertIn(
            "reduction axis",
            self.call("surgeon", "weight-reconstruct", self.model, "-o", self.output, status=2),
        )
        self.assertFalse(self.output.exists())
