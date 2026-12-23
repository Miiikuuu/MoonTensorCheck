# SPDX-License-Identifier: Apache-2.0

"""Generate two tiny models and check their two-rank results locally on CPU."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def tensor(name, *shape):
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, list(shape))


def operation(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output + "_node", **attrs)


def model(name, nodes, inputs, outputs, weights=()):
    result = helper.make_model(
        helper.make_graph(nodes, name, inputs, outputs, weights),
        ir_version=9,
        opset_imports=[helper.make_opsetid("", 17)],
    )
    onnx.checker.check_model(result, full_check=True)
    return result


def attention():
    seq = "sequence_length"
    return model(
        "attention",
        [
            operation("MatMul", ["q", "k"], "score"),
            operation("Softmax", ["score"], "probs", axis=-1),
            operation("MatMul", ["probs", "v"], "context"),
        ],
        [tensor("q", 1, seq, 4), tensor("k", 1, 4, seq), tensor("v", 1, seq, 4)],
        [tensor("context", 1, seq, 4)],
    )


def mlp(width=32, hidden=64):
    rng = np.random.RandomState(12)
    weights = [
        numpy_helper.from_array(rng.normal(size=shape).astype("f") * 0.1, name)
        for name, shape in [
            ("gateW", (width, hidden)),
            ("upW", (width, hidden)),
            ("downW", (hidden, width)),
        ]
    ]
    shape = (1, "sequence_length", width)
    return model(
        "mlp",
        [
            operation("MatMul", ["x", "gateW"], "gate"),
            operation("Sigmoid", ["gate"], "sigmoid"),
            operation("Mul", ["gate", "sigmoid"], "activation"),
            operation("MatMul", ["x", "upW"], "up"),
            operation("Mul", ["activation", "up"], "hidden"),
            operation("MatMul", ["hidden", "downW"], "y"),
        ],
        [tensor("x", *shape)],
        [tensor("y", *shape)],
        weights,
    )


def collective(node, values):
    """Simulate the single group in these examples. All gathers use axis zero."""
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    if attrs["nb_rank"] != len(values) or attrs["groups"]:
        raise ValueError("Expected a single group of all ranks")
    match attrs["collective_operation"], attrs["reduce_op"]:
        case b"reduce_scatter", b"max":
            return np.split(np.maximum.reduce(values), len(values), axis=0)
        case b"all_gather", b"none":
            return [np.concatenate(values, axis=0)] * len(values)
        case b"all_reduce", b"sum":
            return [np.add.reduce(values)] * len(values)
        case _:
            raise ValueError(f"Unexpected collective {attrs}")


def simulate(models, feeds):
    """Step through matching single-output graphs in lockstep, one node per rank."""
    states = [
        {**feeds, **{w.name: numpy_helper.to_array(w) for w in m.graph.initializer}}
        for m in models
    ]
    for nodes in zip(*(m.graph.node for m in models), strict=True):
        first = nodes[0]
        if any(n.op_type != first.op_type or len(n.output) != 1 for n in nodes):
            raise ValueError("Ranks must have the same schedule with single-output nodes")
        pairs = list(zip(nodes, states, strict=True))
        if first.op_type == "DistCollective":
            results = collective(first, [state[n.input[0]] for n, state in pairs])
        else:
            results = [
                ReferenceEvaluator(n).run(None, {k: state[k] for k in n.input})[0]
                for n, state in pairs
            ]
        for (n, state), result in zip(pairs, results, strict=True):
            state[n.output[0]] = result
    return [s[m.graph.output[0].name] for m, s in zip(models, states, strict=True)]


def verify(root):
    rng = np.random.RandomState(7)
    cp = onnx.load(root / "context.onnx")
    tp = [onnx.load(root / f"mlp_tp2_rank{i}.onnx") for i in range(2)]
    for name, shards in [("attention", [cp, cp]), ("mlp", tp)]:
        original = onnx.load(root / f"{name}.onnx")
        for length in (2, 6, 18):
            feeds = {}
            for port in original.graph.input:
                shape = [d.dim_value or length for d in port.type.tensor_type.shape.dim]
                feeds[port.name] = rng.normal(size=shape).astype("f")
            expected = ReferenceEvaluator(original).run(None, feeds)[0]
            for actual in simulate(shards, feeds):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        print(f"{name} passed on both simulated ranks for 3 sequence lengths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "verify"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        args.root.mkdir(parents=True, exist_ok=False)
        onnx.save(attention(), args.root / "attention.onnx")
        onnx.save(mlp(), args.root / "mlp.onnx")
    else:
        verify(args.root)


if __name__ == "__main__":
    main()
