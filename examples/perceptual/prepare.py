# SPDX-License-Identifier: Apache-2.0
"""Build a local AlexNet LPIPS 0.1 graph. No weights are shipped with the project."""

import argparse
import hashlib
import io
from pathlib import Path

import lpips
import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

ALEXNET = "alexnet-owt-7be5be79.pth"
ALEXNET_SHA = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
LINEAR_SHA = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: SHA-256 mismatch")
    return io.BytesIO(data)


def linear_weights():
    path = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    # LPIPS 0.1.4 ships a pre-zip checkpoint. Only deserialize the exact
    # bundled bytes after verifying the entire payload in memory.
    data = verified(path, LINEAR_SHA)
    return torch.load(data, weights_only=False, map_location="cpu")


def backbone(path, download):
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path}: supply --alexnet or opt in with --download")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://download.pytorch.org/models/{ALEXNET}", path, hash_prefix=ALEXNET_SHA
        )
    weights = torch.load(verified(path, ALEXNET_SHA), weights_only=True, map_location="cpu")
    return {k: v.detach().numpy() for k, v in weights.items() if k.startswith("features.")}


def build(weights, linear):
    """Fuse both branches on the batch axis and split at the five feature taps."""
    nodes, constants = [], []

    def constant(name, data, dtype=np.float32):
        constants.append(numpy_helper.from_array(np.asarray(data, dtype=dtype), name))
        return name

    def op(output, kind, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [output], name=output, **attrs))
        return output

    def rgb(name, values):
        return constant(name, np.asarray(values).reshape(1, 3, 1, 1))

    features = op("pair", "Concat", "reference", "actual", axis=0)
    shift = rgb("shift", [-0.030, -0.088, -0.188])
    scale = rgb("scale", [0.458, 0.448, 0.450])
    centered = op("centered", "Sub", features, shift)
    features = op("scaled", "Div", centered, scale)
    channels = constant("channels", [1], np.int64)
    epsilon = constant("epsilon", 1e-10)
    scores = []
    # AlexNet feature convolutions followed by ReLU, tapped before pooling.
    for layer, (index, stride, padding) in enumerate(
        [(0, 4, 2), (3, 1, 2), (6, 1, 1), (8, 1, 1), (10, 1, 1)]
    ):
        prefix = f"features.{index}."
        conv = op(
            f"conv{layer}",
            "Conv",
            features,
            constant(prefix + "weight", weights[prefix + "weight"]),
            constant(prefix + "bias", weights[prefix + "bias"]),
            strides=[stride, stride],
            pads=[padding] * 4,
        )
        features = op(f"relu{layer}", "Relu", conv)
        sq = op(f"sq{layer}", "Mul", features, features)
        energy = op(f"sum{layer}", "ReduceSum", sq, channels, keepdims=1)
        norm = op(f"norm{layer}", "Sqrt", energy)
        denom = op(f"denom{layer}", "Add", norm, epsilon)
        unit = op(f"unit{layer}", "Div", features, denom)
        pair = [f"left{layer}", f"right{layer}"]
        nodes.append(helper.make_node("Split", [unit], pair, name=f"split{layer}", axis=0))
        diff = op(f"diff{layer}", "Sub", *pair)
        distance = op(f"distance{layer}", "Mul", diff, diff)
        key = f"lin{layer}.model.1.weight"
        weighted = op(
            f"weighted{layer}", "Conv", distance, constant(key, linear[key].detach().numpy())
        )
        scores.append(op(f"mean{layer}", "GlobalAveragePool", weighted))
        if layer < 2:
            features = op(
                f"pool{layer}", "MaxPool", features, kernel_shape=[3, 3], strides=[2, 2]
            )

    total = scores[0]
    for index, score in enumerate(scores[1:], start=1):
        total = op(f"total{index}", "Add", total, score)
    op("lpips", "ReduceMean", total, keepdims=0)
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, ["N", 3, "H", "W"])
        for name in ("reference", "actual")
    ]
    result = helper.make_tensor_value_info("lpips", TensorProto.FLOAT, [])
    graph = helper.make_graph(nodes, "LPIPS-AlexNet-v0.1", inputs, [result], constants)
    model = helper.make_model(
        graph,
        producer_name="MoonTensorCheck",
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    helper.set_model_props(model, {"alexnet_sha256": ALEXNET_SHA, "lpips_sha256": LINEAR_SHA})
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--alexnet", type=Path, default=Path(torch.hub.get_dir()) / "checkpoints" / ALEXNET
    )
    parser.add_argument(
        "--download", action="store_true", help="download the missing AlexNet checkpoint"
    )
    args = parser.parse_args()
    if args.output.suffix.lower() != ".onnx" or args.output.resolve() == args.alexnet.resolve():
        parser.error("use a separate .onnx output")
    model = build(backbone(args.alexnet, args.download), linear_weights())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
