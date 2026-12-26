# SPDX-License-Identifier: Apache-2.0

"""Cross-read hints and compare simulated model outputs with unmodified CPU runs."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnx_graphsurgeon as gs
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from examples.shard.demo import attention, mlp, simulate

TWO = ["--gpus", "2", "--nb-rank", "2"]
AXES = ["--k-idx", "2", "--v-idx", "1", "--kv-rank", "3"]
TP = ["--parallelism", "TP", *TWO]


def attributes(n):
    return {a.name: helper.get_attribute_value(a) for a in n.attribute}


def nodes(model, op):
    return [n for n in model.graph.node if n.op_type == op]


def upstream_schedule(path):
    # Upstream appends producers after consumers and leaves the disconnected
    # attention nodes in the fused graph. Keep live nodes with original attrs.
    model = onnx.load(path)
    raw = {n.name: n for n in model.graph.node}
    ordered = gs.import_onnx(model).cleanup().toposort().nodes
    del model.graph.node[:]
    model.graph.node.extend(raw[n.name] for n in ordered)
    return model


def projection_plugin(stacked):
    rng = np.random.RandomState(13)
    entries = []
    weights = []
    for key, size in [("q", (8, 8)), ("k", (8, 4)), ("v", (8, 4)), ("o", (8, 8))]:
        weights.append(numpy_helper.from_array(rng.normal(size=size).astype("f"), key + "w"))
        if key != "o":
            entries.append(node("MatMul", ["x", key + "w"], [key], name=key + "proj"))
    qkv = ["q", "k", "v"]
    if stacked:
        entries.append(node("Concat", qkv, ["qkv"], name="concat", axis=-1))
        qkv = ["qkv"]
    entries.append(
        node(
            "AttentionPlugin",
            [*qkv, "past", "a", "b", "c", "d"],
            ["ctx", "present"],
            num_q_heads=4,
            num_kv_heads=2,
            name="attention",
        )
    )
    entries.append(node("MatMul", ["ctx", "ow"], ["out"], name="output"))
    return graph(
        entries,
        [
            port("x", FP, [1, 2, 8]),
            port("past", FP, [1, 2, 2, "past", 2]),
            *[port(k, T.INT32, [1]) for k in "abcd"],
        ],
        [port("out", FP, [1, 2, 8]), port("present", FP, [1, 2, 2, "present", 2])],
        weights,
    )


class ModelShards(GraphCase):
    def upstream(self, *args):
        result = polygraphy(*args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def compare_hints(self, *args):
        ours = self.root / "ours.json"
        other = self.root / "other.json"
        flags = ("template", "shard-hints", self.model, *args, "-o")
        self.upstream(*flags, other)
        self.call(*flags, ours)
        documents = [json.loads(f.read_text()) for f in (other, ours)]
        for d in documents:
            for key in ("inputs", "outputs"):
                d[key].sort(key=lambda p: p["name"])
        self.assertEqual(*documents)
        self.upstream(
            "multi-device", "shard", self.model, "--hint", ours, "-o", self.root / "oracle.onnx"
        )
        info = self.report(
            "multi-device", "shard", self.model, "--hint", other, "-o", self.output
        )
        return [Path(p) for p in info["outputs"]]

    def test_context_parallel_interop_and_numerics(self):
        self.save(attention())
        self.assertEqual(self.compare_hints(*TWO, *AXES), [self.output])
        original = onnx.load(self.output)
        self.assertEqual(original.graph.output[0].name, "context")
        rng = np.random.RandomState(7)
        for length in (2, 6, 18):
            feeds = {k: rng.normal(size=(1, length, 4)).astype("f") for k in "qkv"}
            feeds["k"] = feeds["k"].transpose(0, 2, 1)
            expected = execute(self.model, feeds)[0]
            for m in (original, upstream_schedule(self.root / "oracle.onnx")):
                self.assertEqual(
                    Counter(n.op_type for n in m.graph.node),
                    {"MatMul": 2, "Softmax": 1, "DistCollective": 6, "Transpose": 12},
                )
                for actual in simulate([m, m], feeds):
                    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)

    def test_fused_causal_attention(self):
        self.save(attention())
        self.compare_hints(
            *TWO, "--cp-type", "fused", "--is-causal", "--k-shuffle", "0", "2", "1"
        )
        ours = onnx.load(self.output)
        other = upstream_schedule(self.root / "oracle.onnx")
        self.assertEqual(
            Counter(n.op_type for n in ours.graph.node),
            Counter(n.op_type for n in other.graph.node),
        )
        self.assertEqual(
            attributes(nodes(ours, "Attention")[0]), attributes(nodes(other, "Attention")[0])
        )
        self.assertEqual(len(nodes(ours, "Transpose")), 9)
        self.assertFalse(nodes(ours, "MatMul"))

    def test_tensor_parallel_weights_and_numerics(self):
        self.save(mlp())
        outputs = self.compare_hints(*TP)
        self.assertEqual(outputs, [self.root / f"out_tp2_rank{i}.onnx" for i in range(2)])
        refs = []
        ours = []
        for index, path in enumerate(outputs):
            data = Path(str(path) + ".data")
            self.assertEqual(data.stat().st_size, 3 * 32 * 32 * 4)
            other = onnx.load(self.root / f"oracle_tp2_rank{index}.onnx")
            rank = onnx.load(path)
            self.assertEqual(rank.graph.output[0].name, "y")
            refs.append(other)
            ours.append(rank)
            self.assertEqual(
                attributes(nodes(rank, "DistCollective")[0]),
                attributes(nodes(other, "DistCollective")[0]),
            )
            weights = {w.name: numpy_helper.to_array(w) for w in rank.graph.initializer}
            for w in other.graph.initializer:
                np.testing.assert_array_equal(weights[w.name], numpy_helper.to_array(w))
        for length in (1, 6, 19):
            feeds = {
                "x": np.random.RandomState(length).normal(size=(1, length, 32)).astype("f")
            }
            expected = execute(self.model, feeds)[0]
            for ranks in (refs, ours):
                for result in simulate(ranks, feeds):
                    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-5)

    def test_attention_plugin_cache_and_heads(self):
        for stacked in (False, True):
            with self.subTest(stacked=stacked):
                self.save(projection_plugin(stacked), check=False)
                name = str(stacked)
                hint = self.root / f"{name}.json"
                self.call("template", "shard-hints", self.model, *TP, "-o", hint)
                args = ("multi-device", "shard", self.model, "--hint", hint, "-o")
                self.upstream(*args, self.root / f"{name}.ref.onnx")
                info = self.report(*args, self.root / f"{name}.onnx")
                for i, path in enumerate(info["outputs"]):
                    m = onnx.load(path)
                    other = onnx.load(self.root / f"{name}.ref_tp2_rank{i}.onnx")
                    self.assertEqual(
                        attributes(nodes(m, "AttentionPlugin")[0]),
                        {"num_q_heads": 2, "num_kv_heads": 1},
                    )
                    self.assertEqual(
                        attributes(nodes(m, "AttentionPlugin")[0]),
                        attributes(nodes(other, "AttentionPlugin")[0]),
                    )
                    for ports in (
                        m.graph.input,
                        m.graph.output,
                        other.graph.input,
                        other.graph.output,
                    ):
                        cache = next(p for p in ports if p.name in ("past", "present"))
                        self.assertEqual(cache.type.tensor_type.shape.dim[2].dim_value, 1)
                    expected = {
                        w.name: numpy_helper.to_array(w) for w in other.graph.initializer
                    }
                    for w in m.graph.initializer:
                        np.testing.assert_array_equal(
                            numpy_helper.to_array(w), expected[w.name]
                        )

    def test_subbyte_transposed_projection_preserves_per_block_scales(self):
        m = mlp(8, 12)
        m.opset_import[0].version = 23
        m.ir_version = 11
        w = m.graph.initializer[0]
        w.name = "fp4"
        w.data_type = T.FLOAT4E2M1
        w.dims[:] = [12, 8]
        w.raw_data = bytes(range(48))
        scales = helper.make_tensor("fp8", T.FLOAT8E4M3FN, [12, 2], bytes(range(24)), raw=True)
        m.graph.initializer.extend([scales, helper.make_tensor("scale", FP, [], [0.01])])
        for n in reversed(
            [
                node("DequantizeLinear", ["fp8", "scale"], ["blocks"]),
                node("DequantizeLinear", ["fp4", "blocks"], ["matrix"], axis=1, block_size=4),
                node("Transpose", ["matrix"], ["gateW"], perm=[1, 0]),
            ]
        ):
            m.graph.node.insert(0, n)
        self.save(m)
        results = self.report(
            "multi-device", "shard", self.model, "--one-shot", *TP, "-o", self.output
        )
        for i, path in enumerate(results["outputs"]):
            tensors = {t.name: t for t in onnx.load(path).graph.initializer}
            for name, columns, width in (("fp4", 8, 24), ("fp8", 2, 12)):
                self.assertEqual(list(tensors[name].dims), [6, columns])
                self.assertEqual(
                    tensors[name].raw_data, bytes(range(i * width, (i + 1) * width))
                )
            self.assertEqual(list(tensors["scale"].dims), [])

    def test_separate_files_are_scoped_and_rolled_back_across_ranks(self):
        self.save(mlp())
        command = [
            "multi-device",
            "shard",
            self.model,
            "--one-shot",
            *TP,
            "-o",
            self.output,
            "--save-external-data",
            "--no-save-all-tensors-to-one-file",
            "--external-data-size-threshold",
            "0",
        ]
        prior = self.root / "out_tp2_rank1.onnx.data.1"
        prior.write_bytes(b"reserved")
        self.call(*command, status=2)
        self.assertEqual(list(self.root.glob("out*")), [prior])
        self.assertEqual(prior.read_bytes(), b"reserved")
        prior.unlink()
        paths = self.report(*command)["outputs"]
        self.assertEqual(len(paths), 2)
        for path in paths:
            graph = onnx.load(path, load_external_data=False).graph
            external = [w for w in graph.initializer if w.data_location == T.EXTERNAL]
            self.assertGreaterEqual(len(external), 2)
            for index, weight in enumerate(external):
                refs = {entry.key: entry.value for entry in weight.external_data}
                self.assertEqual(refs["location"], f"{Path(path).name}.data.{index}")
                self.assertEqual(refs["offset"], "0")
            self.assertTrue(all(w.raw_data for w in onnx.load(path).graph.initializer))

    def test_invalid_metadata_and_rollback(self):
        self.save(mlp())
        args = ("multi-device", "shard", self.model, "--one-shot", "-o", self.output)
        self.assertIn(
            "divisible", self.call(*args, "--parallelism", "TP", "--nb-rank", "3", status=2)
        )
        self.assertIn(
            "separate", self.call(*args, *TP, "--save-external-data", "shared.bin", status=2)
        )
        before = self.root / "out_tp2_rank1.onnx.data"
        before.write_bytes(b"do not overwrite")
        self.call(*args, *TP, status=2)
        self.assertEqual(before.read_bytes(), b"do not overwrite")
        self.assertEqual(list(self.root.glob("out*")), [before])
        m = mlp()
        m.graph.node.append(node("Identity", ["gateW"], ["copy"]))
        self.save(m)
        self.assertIn("shared", self.call(*args, *TP, status=2))
        self.save(attention())
        self.assertIn("axis", self.call(*args, *TWO, "--k-idx", "3", status=2))
        self.assertIn(
            "permutation",
            self.call(*args, *TWO, "--cp-type", "fused", "--q-shuffle", "1", "1", status=2),
        )
        self.save(projection_plugin(False), check=False)
        self.assertIn(
            "divisible", self.call(*args, "--parallelism", "TP", "--nb-rank", "4", status=2)
        )
        self.assertFalse(self.output.exists())

    def test_scaled_attention_with_distinct_query_and_key_paths(self):
        m = attention()
        m.graph.initializer.extend(
            [
                helper.make_tensor("starts", T.INT64, [1], [2]),
                helper.make_tensor("ends", T.INT64, [1], [3]),
                helper.make_tensor("one", FP, [1], [1.0]),
            ]
        )
        m.graph.node[0].input[:] = ["scaled_q", "scaled_k"]
        chain = [
            ("Shape", ["q"], "shape"),
            ("Slice", ["shape", "starts", "ends"], "depth"),
            ("Cast", ["depth"], "d"),
            ("Sqrt", ["d"], "denom"),
            ("Cast", ["denom"], "divisor"),
            ("Div", ["one", "divisor"], "ratio"),
            ("Cast", ["ratio"], "scale"),
            ("Sqrt", ["scale"], "left"),
            ("Sqrt", ["scale"], "right"),
            ("Mul", ["q", "left"], "scaled_q"),
            ("Mul", ["k", "right"], "scaled_k"),
        ]
        for op, inputs, name in reversed(chain):
            m.graph.node.insert(
                0,
                node(
                    op,
                    inputs,
                    [name],
                    name=name + "_op",
                    **({"to": FP} if op == "Cast" else {}),
                ),
            )
        self.save(m)
        report = self.report(
            "multi-device",
            "shard",
            self.model,
            "--one-shot",
            *TWO,
            *AXES,
            "--attention-pattern",
            "1",
            "-o",
            self.output,
        )
        self.assertEqual(report["hints"]["attention_layers"][0]["q"], "q")
        rng = np.random.RandomState(20)
        feeds = {key: rng.normal(size=(1, 6, 4)).astype("f") for key in "qkv"}
        feeds["k"] = feeds["k"].transpose(0, 2, 1)
        expected = execute(self.model, feeds)[0]
        output = onnx.load(self.output)
        for result in simulate([output, output], feeds):
            np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-5)
