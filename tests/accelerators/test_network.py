# SPDX-License-Identifier: Apache-2.0
"""Compare pre-optimization TensorRT network views with Polygraphy."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from graph_support import FP, graph, node, port
from onnx import TensorProto as T
from onnx import helper, numpy_helper
from trt_support import call, invoke, report, upstream

from cli_support import CLI, EXAMPLES, ROOT

FORMAT = "onnx-like-trt-network"


def tensors(items):
    result = []
    for value in items:
        info = value.type.tensor_type
        shape = [d.dim_value if d.HasField("dim_value") else -1 for d in info.shape.dim]
        result.append((value.name, info.elem_type, shape))
    return result


def structure(g):
    return [(n.name, n.op_type, list(n.input), list(n.output)) for n in g.node]


def attributes(layer):
    return {a.name: helper.get_attribute_value(a) for a in layer.attribute}


class NetworkView(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.view = self.root / "view.onnx"

    def compare(self, path):
        oracle = self.root / "polygraphy.onnx"
        upstream("convert", path, "--convert-to", FORMAT, "-o", oracle)
        summary = report("convert", path, "--convert-to", FORMAT, "-o", self.view)
        self.assertTrue(summary["visualization_only"])
        model = onnx.load(self.view)
        self.assertIn("Visualization only", model.doc_string)
        actual = model.graph
        expected = onnx.load(oracle).graph
        self.assertEqual(summary["layers"], len(actual.node))
        self.assertEqual(actual.name, expected.name)
        self.assertEqual(tensors(actual.input), tensors(expected.input))
        self.assertEqual(tensors(actual.output), tensors(expected.output))
        self.assertEqual(
            sorted(tensors(actual.value_info)), sorted(tensors(expected.value_info))
        )
        self.assertEqual(structure(actual), structure(expected))
        self.assertFalse(actual.initializer)
        for layer, reference in zip(actual.node, expected.node, strict=True):
            params, oracle_params = attributes(layer), attributes(reference)
            for key in params.keys() & oracle_params.keys():
                self.assertEqual(params[key], oracle_params[key], (layer.name, key))
        return actual

    def test_instancenorm_native_and_plugin_use_the_same_inputs(self):
        model = self.root / "instance.onnx"
        shape = [1, 2, 4, 4]
        tensors = [
            numpy_helper.from_array(np.array(values, np.float32), name=name)
            for name, values in (("scale", [0.5, 1.0]), ("bias", [0.1, -0.25]))
        ]
        onnx.save(
            graph(
                [node("InstanceNormalization", ["x", "scale", "bias"], ["y"], name="norm")],
                [port("x", FP, shape)],
                [port("y", FP, shape)],
                tensors,
            ),
            model,
        )
        plans = []
        for kind, flags in [
            ("native", ["--onnx-flags", "native_instancenorm"]),
            ("plugin", ["--plugin-instancenorm"]),
        ]:
            parsed = report("inspect", "model", model, "--trt", *flags)
            self.assertEqual(
                any(layer["op"].startswith("PLUGIN") for layer in parsed["layers"]),
                kind == "plugin",
            )
            capability = report("inspect", "capability", model, *flags)
            self.assertTrue(capability["supported"])
            engine = self.root / f"{kind}.engine"
            built = report("convert", model, "-o", engine, *flags)
            self.assertEqual(built["onnx_parser"], parsed["onnx_parser"])
            self.assertEqual(capability["onnx_parser"], parsed["onnx_parser"])
            plans.append(engine)
        result = report(
            "run",
            model,
            *plans,
            "--threads",
            "1",
            "--iterations",
            "3",
            "--pair",
            "0",
            "1",
            "--pair",
            "0",
            "2",
            "--atol",
            "1e-4",
            "--rtol",
            "1e-4",
            "--stream",
        )
        self.assertEqual([p["matched"] for p in result["pairs"]], [3, 3])

    def test_dynamic_outputs_and_offline_replay(self):
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.root / "models")
        path = self.root / "models/changed.onnx"
        actual = self.compare(path)
        operators = {layer.op_type: attributes(layer) for layer in actual.node}
        self.assertEqual(operators["ELEMENTWISE"]["op"], b"SUM")
        self.assertEqual(operators["REDUCE"]["axes"], 2)
        self.assertEqual(operators["REDUCE"]["keep_dims"], 0)
        self.assertEqual(operators["ACTIVATION"]["type"], b"RELU")
        text = call("inspect", "model", path, "--trt", "--show", "layers", "--json")
        saved = self.root / "network.json"
        saved.write_text(text)
        restored = self.root / "offline.onnx"
        call("convert", saved, "--convert-to", FORMAT, "-o", restored)
        self.assertEqual(restored.read_bytes(), self.view.read_bytes())
        self.assertEqual(len(json.loads(text)["layers"]), len(actual.node))

    def test_bilingual_guide(self):
        doc = (ROOT / "docs/NETWORK.md").read_text(encoding="utf8")
        english, chinese = doc.split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        blocks = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(blocks, re.findall(pattern, chinese, re.DOTALL))
        self.assertEqual(len(blocks), 3)
        (self.root / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        setup = blocks[0].splitlines()
        self.assertEqual(
            setup[:4],
            [
                "moon build --release -j 1",
                "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe",
                "mkdir -p target",
                "mkdir target/view",
            ],
        )
        view = self.root / "target/view"
        view.mkdir(parents=True)
        for line in [*setup[4:], *blocks[1].splitlines()]:
            command, *args = shlex.split(line)
            if command == "cmp":
                self.assertEqual(args, ["target/view/live.onnx", "target/view/replay.onnx"])
                left, right = (self.root / path for path in args)
                self.assertEqual(left.read_bytes(), right.read_bytes())
            elif command == "python":
                self.assertEqual(args, ["examples/onnxrt/generate.py", "target/view/demo"])
                invoke(sys.executable, *args, directory=self.root)
            else:
                self.assertEqual(command, "$cli")
                if ">" in args:
                    self.assertEqual(args[-2:], [">", "target/view/network.json"])
                    result = invoke(CLI, *args[:-2], directory=self.root)
                    with (view / "network.json").open("x", encoding="utf8") as output:
                        output.write(result.stdout)
                else:
                    invoke(CLI, *args, directory=self.root)
        self.assertIn("TOPK", (view / "ranking.html").read_text())
        self.assertIn("REDUCE", (view / "replay.html").read_text())
        results = []
        for line in blocks[2].splitlines():
            command, *args = shlex.split(line)
            self.assertEqual(command, "$cli")
            results.append(json.loads(invoke(CLI, *args, directory=self.root).stdout))
        for description in results[:2]:
            self.assertIn("positive", description["selected_outputs"])
            self.assertIn("sum", description["selected_outputs"])
            self.assertNotIn("y", description["selected_outputs"])
        self.assertEqual(len(results), 4)
        for pair in results[2:]:
            self.assertEqual(pair["pairs"][0]["matched"], 3)

    def test_typed_and_multi_output_layers(self):
        path = self.root / "ranking.onnx"
        model = graph(
            [
                node("Abs", ["x"], ["a"], name="positive"),
                node("Softmax", ["a"], ["p"], name="probabilities", axis=1),
                node("TopK", ["p", "k"], ["values", "indices"], name="best", axis=1),
            ],
            [port("x", FP, [2, 8])],
            [port("values", FP, [2, 3]), port("indices", T.INT64, [2, 3])],
            [helper.make_tensor("k", T.INT64, [1], [3])],
        )
        onnx.checker.check_model(model)
        onnx.save(model, path)
        actual = self.compare(path)
        params = {layer.op_type: attributes(layer) for layer in actual.node}
        self.assertEqual(params["UNARY"]["op"], b"ABS")
        # TensorRT reports -1 when the second input supplies K, even if
        # that input was a constant initializer in the original ONNX graph.
        topk = next(layer for layer in actual.node if layer.op_type == "TOPK")
        self.assertEqual(params["TOPK"]["k"], -1 if len(topk.input) == 2 else 3)
        self.assertEqual(params["TOPK"]["axes"], 2)
        self.assertEqual(len(topk.output), 2)
        self.assertEqual(params["TOPK"]["op"], b"MAX")
        self.assertEqual(params["SOFTMAX"]["axes"], 2)

    def test_resize_gather_and_matrix_operations(self):
        path = self.root / "mix.onnx"
        model = graph(
            [
                node(
                    "Resize",
                    ["x", "", "scales"],
                    ["large"],
                    name="expand",
                    mode="linear",
                    coordinate_transformation_mode="half_pixel",
                ),
                node("Gather", ["large", "indices"], ["pair"], name="select", axis=1),
                node("Transpose", ["pair"], ["t"], name="axes", perm=[0, 1, 3, 2]),
                node("MatMul", ["t", "matrix"], ["y"], name="mix"),
            ],
            [
                port("x", FP, [1, 3, 2, 3]),
                port("indices", T.INT32, [2]),
                port("matrix", FP, [1, 2, 4, 3]),
            ],
            [port("y", FP, [1, 2, 6, 3])],
            [helper.make_tensor("scales", FP, [4], [1, 1, 2, 2])],
        )
        onnx.checker.check_model(model)
        onnx.save(model, path)
        actual = self.compare(path)
        params = {layer.op_type: attributes(layer) for layer in actual.node}
        self.assertEqual(params["RESIZE"]["resize_mode"], b"LINEAR")
        self.assertEqual(params["RESIZE"]["coordinate_transformation"], b"HALF_PIXEL")
        self.assertEqual(params["GATHER"]["mode"], b"DEFAULT")
        self.assertEqual(params["GATHER"]["axis"], 1)
        self.assertIn("zero_is_placeholder", params["SHUFFLE"])
        self.assertEqual(params["MATRIX_MULTIPLY"]["op1"], b"NONE")

    def test_external_convolution_and_pooling_omit_weight_payloads(self):
        path = self.root / "image.onnx"
        weights = np.random.default_rng(7).uniform(-1, 1, (64, 32, 3, 3)).astype(np.float32)
        model = graph(
            [
                node("Conv", ["x", "w"], ["features"], name="conv", kernel_shape=[3, 3]),
                node(
                    "MaxPool",
                    ["features"],
                    ["y"],
                    name="pool",
                    kernel_shape=[2, 2],
                    strides=[2, 2],
                ),
            ],
            [port("x", FP, [1, 32, 10, 10])],
            [port("y", FP, [1, 64, 4, 4])],
            [numpy_helper.from_array(weights, "w")],
        )
        onnx.checker.check_model(model)
        onnx.save(
            model, path, save_as_external_data=True, location="weights.dat", size_threshold=0
        )
        actual = self.compare(path)
        params = {layer.op_type: attributes(layer) for layer in actual.node}
        self.assertEqual(params["CONVOLUTION"]["kernel_size_nd"], [3, 3])
        self.assertEqual(params["POOLING"]["stride_nd"], [2, 2])
        self.assertLess(self.view.stat().st_size, weights.nbytes // 4)
        self.assertNotIn(weights.tobytes()[:64], self.view.read_bytes())
