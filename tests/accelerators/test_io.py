# SPDX-License-Identifier: Apache-2.0
"""Check TensorRT I/O constraints against live SDK ports and Polygraphy builds."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from trt_support import BOUNDS, EXACT, call, invoke, report, upstream

from cli_support import CLI, EXAMPLES, ROOT

ORACLE = """
import json, sys
import tensorrt as trt
from polygraphy.backend.trt import (NetworkFromOnnxPath, ModifyNetworkOutputs,
                                    SetTensorDatatypes, SetTensorFormats)
from polygraphy.logger import G_LOGGER
with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
    network = ModifyNetworkOutputs(NetworkFromOnnxPath(sys.argv[1]), outputs=["positive", "sum"])
    network = SetTensorDatatypes(network, {"positive": trt.float16, "sum": trt.float32})
    network = SetTensorFormats(network, {"x": [trt.TensorFormat.LINEAR],
                                        "positive": [trt.TensorFormat.LINEAR, trt.TensorFormat.CHW2]})
    builder, net, parser = network()
    ports = [net.get_input(0), net.get_output(0), net.get_output(1)]
    labels = [(trt.TensorFormat.LINEAR, "linear"),(trt.TensorFormat.CHW2, "chw2")]
    expected = {
        "datatypes":{t.name: str(trt.nptype(t.dtype).__name__) for t in ports[1:]},
        "formats":{t.name:[name for fmt, name in labels if t.allowed_formats & (1 << int(fmt))]
                   for t in ports[:2]},
    }
print(json.dumps(expected))
"""


class TensorRTIO(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.root / "models")
        self.model = self.root / "models/changed.onnx"

    def test_apply_after_selection_and_preserve_snapshot_type(self):
        oracle = json.loads(
            invoke(sys.executable, "-c", ORACLE, self.model).stdout.strip().splitlines()[-1]
        )
        flags = [
            "--trt-outputs",
            "positive",
            "sum",
            "--tensor-datatypes",
            "positive:half",
            "sum:fp32",
            "--tensor-formats",
            "x:[linear]",
            "positive:[CHW2,linear,chw2]",
        ]
        network = report("inspect", "model", self.model, "--trt", *flags)
        self.assertEqual(network["io_constraints"], oracle)
        self.assertEqual([x["dtype"] for x in network["outputs"]], ["float16", "float32"])
        view = self.root / "network.onnx"
        call("convert", self.model, "--convert-to", "onnx-like-trt-network", "-o", view, *flags)
        self.assertEqual(
            [o.type.tensor_type.elem_type for o in onnx.load(view).graph.output],
            [TensorProto.FLOAT16, TensorProto.FLOAT],
        )

    def test_compare_half_engines_and_read_actual_layout(self):
        plan, other = self.root / "ours.plan", self.root / "theirs.engine"
        flags = [
            "--fp16",
            "--all-tensor-datatypes",
            "float16",
            "--all-tensor-formats",
            "linear",
            *BOUNDS,
        ]
        built = report("convert", self.model, "-o", plan, *flags)
        self.assertEqual(
            built["io_constraints"]["datatypes"], dict.fromkeys(["x", "y", "sum"], "float16")
        )
        self.assertEqual(
            built["io_constraints"]["formats"], dict.fromkeys(["x", "y", "sum"], ["linear"])
        )
        upstream("convert", self.model, "-o", other, "--convert-to", "trt", *flags)
        for engine in [plan, other]:
            info = report("inspect", "model", engine)
            for port in info["inputs"] + info["outputs"]:
                self.assertEqual(port["dtype"], "float16")
                self.assertEqual(port["format_name"], "linear")
                self.assertEqual(port["vectorized_dim"], -1)
        result = report(
            "run", plan, other, "--shape", "x", "5,2", "--iterations", "3", "--stream", *EXACT
        )
        self.assertEqual(result["pairs"][0]["matched"], 3)

    def test_mixed_build_and_trusted_python_plugin(self):
        plan = self.root / "plugin.engine"
        flags = [
            "--trt-outputs",
            "positive",
            "--tensor-datatypes",
            "positive:float16",
            "--tensor-formats",
            "positive:[linear]",
            "x:[linear]",
            "--allow-python",
            "--python-plugins",
            EXAMPLES / "plugins/qdp/copy_plugin.py",
        ]
        info = report("convert", self.model, "-o", plan, *flags, *BOUNDS)
        self.assertEqual(info["io_constraints"]["datatypes"], {"positive": "float16"})
        data = np.arange(-8, 8, dtype=np.float32).reshape(8, 2)
        feeds = self.root / "inputs.npz"
        np.savez(feeds, x=data)
        compare = report(
            "run",
            self.model,
            "--onnxrt",
            "--trt",
            "--threads",
            "1",
            "--onnx-outputs",
            "positive",
            "--load-inputs",
            feeds,
            *flags,
            *BOUNDS,
            *EXACT,
        )
        self.assertEqual(compare["pairs"][0]["matched"], 1)

    def test_invalid_io_names_never_publish_plans(self):
        for options in [
            ["--tensor-datatypes", "missing:float32"],
            ["--tensor-datatypes", "positive:float16"],
            ["--trt-outputs", "positive", "--tensor-formats", "sum:[linear]"],
            ["--tensor-formats", "hidden:[chw2]"],
            ["--strongly-typed", "--tensor-datatypes", "y:float16"],
        ]:
            with self.subTest(options=options):
                plan = self.root / "out.engine"
                cache = self.root / "cache.bin"
                call(
                    "convert",
                    self.model,
                    "-o",
                    plan,
                    "--save-timing-cache",
                    cache,
                    *options,
                    status=2,
                )
                self.assertFalse(plan.exists())
                self.assertFalse(cache.exists())

    def test_vectorized_format_is_visible_before_running(self):
        def port(name):
            return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 3, 2, 5])

        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])], "vector", [port("x")], [port("y")]
        )
        source, plan = self.root / "vector.onnx", self.root / "vector.engine"
        onnx.save(
            helper.make_model(graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]),
            source,
        )
        call(
            "convert",
            source,
            "-o",
            plan,
            "--fp16",
            "--all-tensor-datatypes",
            "float16",
            "--all-tensor-formats",
            "chw2",
        )
        info = report("inspect", "model", plan)
        for port in info["inputs"] + info["outputs"]:
            self.assertEqual(port["format_name"], "chw2")
            self.assertEqual(port["vectorized_dim"], 1)
        x = np.arange(-15, 15, dtype=np.float16).reshape(1, 3, 2, 5)
        feed = self.root / "vector.npz"
        np.savez(feed, x=x)
        row = report("run", plan, "--load-inputs", feed)["runners"][0]["iterations"][0]
        (tensor,) = row["outputs"]["tensors"]
        self.assertEqual(tensor["shape"], list(x.shape))
        np.testing.assert_array_equal(tensor["data"], np.maximum(x, 0).ravel())

    def test_bilingual_port_guide(self):
        en, zh = (ROOT / "docs/TRT_IO.md").read_text(encoding="utf8").split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        blocks = re.findall(pattern, en, re.DOTALL)
        self.assertEqual(blocks, re.findall(pattern, zh, re.DOTALL))
        self.assertEqual(len(blocks), 2)
        lines = blocks[0].splitlines()
        self.assertEqual(
            lines[:3],
            [
                "moon build --release -j 1",
                "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe",
                "python examples/onnxrt/generate.py target/ports",
            ],
        )
        (self.root / "target").mkdir()
        (self.root / "target/ports").symlink_to(self.model.parent, target_is_directory=True)
        reports = []
        for line in lines[3:]:
            command, *args = shlex.split(line)
            self.assertEqual(command, "$cli")
            reports.append(json.loads(invoke(CLI, *args, directory=self.root).stdout))
        network, build, engine, run = reports
        self.assertEqual(network["selected_outputs"], ["positive", "sum"])
        self.assertEqual(build["io_constraints"]["datatypes"]["x"], "float16")
        self.assertEqual([o["format_name"] for o in engine["outputs"]], ["linear", "linear"])
        self.assertEqual(len(run["runners"][0]["iterations"]), 2)
