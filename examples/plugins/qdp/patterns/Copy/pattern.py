# SPDX-License-Identifier: Apache-2.0
"""Polygraphy matching hook for the adjacent native Identity replacement rule."""


def get_plugin_metadata():
    return {"name": "Copy", "op": "Copy"}


def get_matching_subgraphs(graph):
    return [
        {
            "inputs": [node.inputs[0].name],
            "outputs": [node.outputs[0].name],
            "attributes": {
                "plugin_namespace": "mtc",
                "plugin_version": "1",
                "precision": "float32",
            },
        }
        for node in graph.nodes
        if node.op == "Identity" and not node.domain
    ]
