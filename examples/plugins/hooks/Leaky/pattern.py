# SPDX-License-Identifier: Apache-2.0

"""Polygraphy hook equivalent to rules/Leaky/pattern.json."""


def get_plugin_metadata():
    return {"name": "Leaky", "op": "LeakyRelu"}


def get_matching_subgraphs(graph):
    matches = []
    for node in graph.nodes:
        if node.op != "LeakyRelu" or "alpha" not in node.attrs:
            continue
        middle = node.inputs[0]
        if len(middle.inputs) != 1 or len(middle.outputs) != 1 or middle in graph.outputs:
            continue
        copy = middle.inputs[0]
        if copy.op == "Identity":
            matches.append(
                {
                    "inputs": [copy.inputs[0].name],
                    "outputs": [node.outputs[0].name],
                    "attributes": {"alpha": float(node.attrs["alpha"])},
                }
            )
    return matches
