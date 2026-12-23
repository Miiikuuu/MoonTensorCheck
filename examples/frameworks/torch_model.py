# SPDX-License-Identifier: Apache-2.0
"""Trusted factory equivalent to the ONNX Runtime baseline example."""

import torch

INPUT_METADATA = {"inputs": [{"name": "x", "dtype": "float32", "shape": ["batch", 2]}]}
OUTPUT_NAMES = ["y", "sum"]


class Positive(torch.nn.Module):
    def forward(self, x):
        y = x.relu()
        return y, y.sum(dim=1)


def load_model():
    return Positive()


def load_identity():
    """Used by the packed MoonBit example with an explicit Int64 signature."""
    return torch.nn.Identity()
