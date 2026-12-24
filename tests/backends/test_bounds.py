# SPDX-License-Identifier: Apache-2.0
"""Value limits on operators with data-dependent output sizes."""

import subprocess
import sys

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from polygraphy.backend.onnx import SetUpperBound
from polygraphy.backend.onnx.util import get_unbounded_dds_tensors

from cli_support import EXAMPLES

BOUNDS = "--set-unbounded-dds-upper-bound"


def shape_graph():
    inputs = [port("x", FP, [1])]
    values, nodes, outputs = [], [], []
    source = {
        "limit": [],
        "pads": [2],
        "repeat": [1],
        "expand": [1],
        "sizes": [1],
    }
    for key, dims in source.items():
        inputs.append(port(key + "_in", T.INT64, dims))
        values.append(port(key, T.INT64, dims))
        nodes.append(node("Identity", [key + "_in"], [key], name=key + "_producer"))
    for op, args, key in [
        ("Range", ["start", "limit", "step"], "indices"),
        ("Pad", ["x", "pads"], "padded"),
        ("Tile", ["x", "repeat"], "tiled"),
        ("Expand", ["x", "expand"], "expanded"),
        ("Resize", ["x", "", "", "sizes"], "resized"),
        ("Tile", ["x", "repeat"], "tiled_twice"),
    ]:
        nodes.append(node(op, args, [key], name=key + "_operator"))
        outputs.append(port(key, T.INT64 if op == "Range" else FP, [key + "_extent"]))
    model = graph(
        nodes,
        inputs,
        outputs,
        [
            helper.make_tensor("start", T.INT64, [], [0]),
            helper.make_tensor("step", T.INT64, [], [1]),
        ],
    )
    model.graph.value_info.extend(values)
    return model


def limits(model):
    weights = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    return {
        n.output[0]: weights[n.input[1]].item() for n in model.graph.node if n.op_type == "Min"
    }


def feed(n):
    return {
        "x": np.array([3.5], dtype=np.float32),
        "limit_in": np.array(n, dtype=np.int64),
        "pads_in": np.array([1, n], dtype=np.int64),
        **{name + "_in": np.array([n], np.int64) for name in ("repeat", "sizes", "expand")},
    }


class ShapeBounds(GraphCase):
    def sanitize(self, *args, src=None, out=None, status=0):
        return self.call(
            "surgeon",
            "sanitize",
            src or self.model,
            "-o",
            out or self.output,
            *args,
            status=status,
        )

    def test_list_controls_with_and_without_clipping(self):
        m = shape_graph()
        self.save(m)
        expected = [x.name for x in get_unbounded_dds_tensors(gs.import_onnx(m))]
        self.assertEqual(set(expected), {"limit", "repeat", "sizes", "expand", "pads"})
        listing = "--list-unbounded-dds"
        actual = self.report("inspect", "model", self.model, listing)
        self.assertEqual(actual["unbounded_dds"], expected)
        self.assertIn("unbounded_dds=", self.call("inspect", "model", self.model, listing))
        data = self.report("inspect", "model", self.model, "--graph")
        self.assertNotIn("unbounded_dds", data)
        self.sanitize(BOUNDS, "5")
        limited = self.report("inspect", "model", self.output, "--show", "weights", listing)
        self.assertEqual(limited["unbounded_dds"], [])
        self.assertIn("weights", limited)
        self.call("inspect", "model", self.model, listing, listing, status=2)

    def test_five_controls_and_shared_producer_match_polygraphy(self):
        src = shape_graph()
        self.save(src)
        original = self.model.read_bytes()
        self.sanitize(BOUNDS, "3", "repeat:4", "--verify")
        native = onnx.load(self.output)
        onnx.checker.check_model(native, full_check=True)
        self.assertEqual(self.model.read_bytes(), original)
        compare = SetUpperBound(src, {"": 3, "repeat": 4}, copy=True)()
        self.assertEqual(
            limits(native), {"limit": 3, "pads": 3, "repeat": 4, "sizes": 3, "expand": 3}
        )
        self.assertEqual(limits(native), limits(compare))
        self.assertEqual(sum(n.op_type == "Min" for n in native.graph.node), 5)
        oracle = self.root / "reference.onnx"
        onnx.save(compare, oracle)
        for n in [1, 3, 8]:
            expected = execute(oracle, feed(n))
            actual = execute(self.output, feed(n))
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
            if n <= 3:
                for a, b in zip(actual, execute(self.model, feed(n)), strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                self.assertEqual([len(x) for x in actual], [3, 5, 4, 3, 3, 4])
        replay = self.root / "again.onnx"
        self.sanitize(BOUNDS, "2", src=self.output, out=replay)
        self.assertEqual(replay.read_bytes(), self.output.read_bytes())

    def test_captured_split_outputs_keep_names_without_shadowing_subgraphs(self):
        def branch(name, local):
            return helper.make_graph(
                [node("Identity", [name], [local])], name, [], [port(local, T.INT64, [1])]
            )

        source = graph(
            [
                node(
                    "If",
                    ["select"],
                    ["result"],
                    name="choose",
                    then_branch=branch("left", "left_copy"),
                    else_branch=branch("right", "right_upper_bound"),
                ),
                node("Split", ["pair"], ["left", "right"], name="split"),
            ],
            [port("pair", T.INT64, [2]), port("select", T.BOOL, [])],
            [
                port("result", T.INT64, [1]),
                port("left", T.INT64, [1]),
                port("right", T.INT64, [1]),
            ],
        )
        # The input is deliberately unordered. The branches capture the two
        # outputs by name, and use local names that the edit might generate.
        self.save(source, check=False)
        self.sanitize(BOUNDS, "right:4", "left:3")
        output = onnx.load(self.output)
        onnx.checker.check_model(output, full_check=True)
        self.assertEqual(limits(output), {"left": 3, "right": 4})
        self.assertEqual(
            [op.op_type for op in output.graph.node], ["Split", "Min", "Min", "If"]
        )
        for choice in (False, True):
            values = execute(
                self.output,
                {"pair": np.array([8, 9], dtype=np.int64), "select": np.array(choice)},
            )
            self.assertEqual([x.item() for x in values], [3 if choice else 4, 3, 4])

    def test_cli_named_bounds_and_runtime_example(self):
        subprocess.run(
            [sys.executable, EXAMPLES / "onnxrt/limits.py", self.model], check=True, timeout=30
        )
        self.sanitize(BOUNDS, "limit:4", "--verify")
        oracle = self.root / "oracle.onnx"
        res = polygraphy("surgeon", "sanitize", self.model, BOUNDS, "limit:4", "-o", oracle)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(limits(onnx.load(oracle)), limits(onnx.load(self.output)))
        for n in [0, 2, 4, 7]:
            values = {"requested": np.array(n, dtype=np.int64)}
            (actual,) = execute(self.output, values)
            np.testing.assert_array_equal(actual, np.arange(min(n, 4)))
            np.testing.assert_array_equal(actual, execute(oracle, values)[0])

    def test_run_and_convert_share_an_in_memory_upper_bound(self):
        subprocess.run(
            [sys.executable, EXAMPLES / "onnxrt/limits.py", self.model], check=True, timeout=30
        )
        original = self.model.read_bytes()
        self.call("convert", self.model, "-o", self.output, BOUNDS, "2", "--verify")
        saved = self.root / "outputs.json"
        self.call("run", self.output, "--values", "requested", "8", "--save-outputs", saved)
        result = self.report(
            "run",
            self.model,
            BOUNDS,
            "9",
            "limit:2",
            "--values",
            "requested",
            "8",
            "--load-outputs",
            saved,
            "--stream",
            "--atol",
            "0",
            "--rtol",
            "0",
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["pairs"][0]["matched"], 1)
        self.assertEqual(self.model.read_bytes(), original)
        for args in [[BOUNDS], [BOUNDS, "3", BOUNDS, "2"], [BOUNDS, "missing:3"]]:
            self.call("run", self.model, *args, status=2)

    def test_ignore_direct_inputs_existing_bounds_and_preexisting_symbols(self):
        model = shape_graph()
        # No producer, a constant, an existing Min and a symbol from an input.
        model.graph.node[5].input[1] = "limit_in"
        model.graph.node[6].input[1] = "fixed"
        model.graph.initializer.append(helper.make_tensor("fixed", T.INT64, [2], [1, 1]))
        model.graph.node[3].op_type = "Min"
        model.graph.node[3].input.append("expand_in")
        model.graph.input.add().CopyFrom(port("known", FP, ["resized_extent"]))
        self.save(model)
        self.sanitize(BOUNDS, "5")
        changed = onnx.load(self.output)
        self.assertEqual(
            [
                n.output[0]
                for n in changed.graph.node
                if n.op_type == "Min" and n.output[0] != "expand"
            ],
            ["repeat"],
        )

    def test_explicit_typed_bounds_preserve_output_names_and_avoid_collisions(self):
        high = 9007199254740993
        for kind, typ, limit, value in [
            (T.INT64, np.int64, high, high + 10),
            (T.INT32, np.int32, 5, 7),
            (T.FLOAT, np.float32, 3, 3.25),
        ]:
            with self.subTest(dtype=kind):
                tag = "branch:0"
                model = graph(
                    [node("Identity", ["x"], [tag], name=tag + "_min")],
                    [port("x", kind, [2, 1]), port(tag + "_copy", kind, [1])],
                    [port(tag, kind, [2, 1])],
                    [helper.make_tensor(tag + "_upper_bound", kind, [], [1])],
                )
                self.save(model)
                path = self.root / f"{kind}.onnx"
                self.sanitize(BOUNDS, f"{tag}:{limit}", out=path)
                changed = onnx.load(path)
                onnx.checker.check_model(changed, full_check=True)
                self.assertEqual(limits(changed), {tag: limit})
                (actual,) = execute(
                    path,
                    {
                        "x": np.array([[1], [value]], dtype=typ),
                        tag + "_copy": np.array([1], dtype=typ),
                    },
                )
                np.testing.assert_array_equal(actual, np.array([[1], [limit]], dtype=typ))

    def test_invalid_bound_does_not_create_model(self):
        self.save(shape_graph())
        for args in [
            [],
            ["a"],
            ["1", "2"],
            ["limit:4", "limit:5"],
            ["unknown:3"],
            ["x:7"],
            ["step:3"],
            ["repeat:1.5"],
            [":1"],
            ["9223372036854775808"],
        ]:
            with self.subTest(args=args):
                self.sanitize(BOUNDS, *args, status=2)
                self.assertFalse(self.output.exists())
        self.call("surgeon", "extract", self.model, BOUNDS, "1", "-o", self.output, status=2)
        self.assertFalse(self.output.exists())

    def test_missing_type_unsupported_opset_and_inexact_target(self):
        model = shape_graph()
        del model.graph.value_info[:]
        self.save(model)
        error = self.sanitize(BOUNDS, "repeat:2", status=2)
        self.assertIn("type", error)
        self.assertFalse(self.output.exists())
        self.sanitize("--shape-inference", BOUNDS, "repeat:2", "--verify")
        self.assertEqual(limits(onnx.load(self.output)), {"repeat": 2})
        for kind, opset, bound in [
            (T.INT64, 11, "5"),
            (T.BOOL, 17, "1"),
            (T.INT32, 17, "2147483648"),
            (T.FLOAT, 17, "16777217"),
            (T.FLOAT16, 17, "65536"),
            (T.UINT64, 17, "-1"),
        ]:
            with self.subTest(kind=kind):
                model = graph(
                    [node("Identity", ["x"], ["y"], name="copy")],
                    [port("x", kind, [2])],
                    [port("y", kind, [2])],
                )
                model.opset_import[0].version = opset
                self.save(model)
                out = self.root / "invalid.onnx"
                self.sanitize(BOUNDS, f"y:{bound}", out=out, status=2)
                self.assertFalse(out.exists())
