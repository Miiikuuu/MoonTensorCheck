# SPDX-License-Identifier: Apache-2.0
"""Verify physical TensorRT layouts against independent logical values."""

import json
import re
import runpy
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from trt_support import EXACT, call, invoke, report

from cli_support import CLI, EXAMPLES, ROOT

PLUGIN = ["--python-plugins", EXAMPLES / "plugins/qdp/copy_plugin.py", "--allow-python"]
FORMATS = [
    ("chw2", "linear", "float16", (3, 5, 7)),
    ("linear", "hwc8", "float16", (9, 3, 5)),
    ("hwc8", "chw2", "float16", (5, 7, 3)),
    ("chw32", "hwc", "float32", (3, 5, 9)),
    ("hwc", "chw32", "float32", (7, 3, 5)),
    ("dhwc8", "cdhw32", "float16", (3, 2, 5, 7)),
    ("cdhw32", "dhwc8", "float16", (9, 3, 5, 2)),
    ("linear", "dhwc", "float32", (5, 3, 2, 7)),
    ("hwc16", "linear", "float16", (17, 5, 7)),
]


add_bias = runpy.run_path(str(EXAMPLES / "trt/layout/generate.py"))["add_bias"]


class Layouts(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def build(self, before, after, dtype, dims):
        directory = self.root / f"{before}-{after}"
        directory.mkdir()
        source, plan = directory / "bias.onnx", directory / "bias.plan"
        bias = add_bias(source, dims)
        tail = ",".join(map(str, dims))
        call(
            "convert",
            source,
            "-o",
            plan,
            "--tensor-formats",
            f"x:[{before}]",
            f"y:[{after}]",
            "--all-tensor-datatypes",
            dtype,
            "--trt-min-shapes",
            f"x:[1,{tail}]",
            "--trt-opt-shapes",
            f"x:[2,{tail}]",
            "--trt-max-shapes",
            f"x:[3,{tail}]",
            "--builder-optimization-level",
            "0",
            *(["--fp16"] if dtype == "float16" else []),
        )
        info = report("inspect", "model", plan)
        for item, fmt in zip(info["inputs"] + info["outputs"], (before, after), strict=True):
            self.assertEqual(item["format_name"], fmt)
            self.assertEqual(item["dtype"], dtype)
            self.assertEqual(item["shape"], [-1, *dims])
        return source, plan, bias

    def test_bilingual_layout_guide(self):
        en, zh = (ROOT / "docs/TRT_IO.md").read_text(encoding="utf8").split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        blocks = re.findall(pattern, en, re.DOTALL)
        self.assertEqual(blocks, re.findall(pattern, zh, re.DOTALL))
        self.assertEqual(len(blocks), 2)
        header, cli, mkdir, generate, build, inspect, run = blocks[-1].splitlines()
        self.assertEqual(header, "moon build --release -j 1")
        self.assertEqual(
            cli, "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
        )
        self.assertEqual(mkdir, "mkdir -p target/layout")
        (self.root / "target/layout").mkdir(parents=True)
        self.assertEqual(
            generate, "python examples/trt/layout/generate.py target/layout/bias.onnx"
        )
        invoke(
            sys.executable,
            EXAMPLES / "trt/layout/generate.py",
            "target/layout/bias.onnx",
            directory=self.root,
        )
        for line in [build, inspect]:
            command, *args = shlex.split(line)
            self.assertEqual(command, "$cli")
            info = json.loads(invoke(CLI, *args, directory=self.root).stdout)
        self.assertEqual(info["inputs"][0]["format_name"], "hwc")
        self.assertEqual(info["outputs"][0]["format_name"], "chw32")
        exe, plan = shlex.split(run)
        self.assertEqual(exe, "_build/native/release/build/examples/trt/layout/layout.exe")
        output = invoke(
            CLI.parents[2] / "examples/trt/layout/layout.exe", plan, directory=self.root
        )
        self.assertEqual(json.loads(output.stdout)["channel_staging_bytes"], 524288)

    def test_shapes_vector_padding_and_mixed_ports(self):
        for before, after, dtype, dims in FORMATS:
            with self.subTest(input=before, output=after):
                _, plan, bias = self.build(before, after, dtype, dims)
                feeds = plan.parent / "inputs"
                feeds.mkdir()
                expected = []
                for step, n in enumerate([1, 3, 2, 1]):
                    x = np.arange(n * np.prod(dims), dtype=np.float32).reshape(n, *dims)
                    x = ((x + step * 3) % 23 - 14).astype(dtype)
                    np.savez(feeds / f"{step}.npz", x=x)
                    expected.append(np.maximum(x + bias, 0))
                actual = report("run", plan, "--load-inputs", feeds)["runners"][0]["iterations"]
                for result, values in zip(actual, expected, strict=True):
                    (y,) = result["outputs"]["tensors"]
                    self.assertEqual(y["name"], "y")
                    self.assertEqual(y["dtype"], dtype)
                    self.assertEqual(y["shape"], list(values.shape))
                    np.testing.assert_array_equal(y["data"], values.ravel())

    def test_int8_chw4_in_both_directions(self):
        # Use explicit scales, so both logical conversion and padding are
        # observable without relying on calibration-generated ranges.
        shape = [2, 5, 3, 7]
        samples = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) - 105
        for quantize in [True, False]:
            node = "QuantizeLinear" if quantize else "DequantizeLinear"
            kind, out = TensorProto.FLOAT, TensorProto.INT8
            if not quantize:
                kind, out = out, kind
            graph = helper.make_graph(
                [helper.make_node(node, ["x", "scale", "zero"], ["y"])],
                "quant",
                [helper.make_tensor_value_info("x", kind, shape)],
                [helper.make_tensor_value_info("y", out, shape)],
                [
                    numpy_helper.from_array(np.array(0.125, np.float32), "scale"),
                    numpy_helper.from_array(np.array(0, np.int8), "zero"),
                ],
            )
            model = helper.make_model(
                graph, ir_version=9, opset_imports=[helper.make_opsetid("", 17)]
            )
            onnx.checker.check_model(model)
            source, plan = self.root / f"{node}.onnx", self.root / f"{node}.engine"
            onnx.save(model, source)
            target = "y" if quantize else "x"
            call(
                "convert",
                source,
                "-o",
                plan,
                "--strongly-typed",
                "--tensor-formats",
                target + ":[chw4]",
                "--builder-optimization-level",
                "0",
            )
            info = report("inspect", "model", plan)
            port = info["outputs" if quantize else "inputs"][0]
            self.assertEqual((port["format_name"], port["dtype"]), ("chw4", "int8"))
            feed = self.root / f"{node}.npz"
            np.savez(feed, x=samples * 0.125 if quantize else samples.astype(np.int8))
            row = report("run", plan, "--load-inputs", feed)["runners"][0]["iterations"][0]
            (y,) = row["outputs"]["tensors"]
            expected = samples if quantize else samples * 0.125
            np.testing.assert_array_equal(y["data"], expected.ravel())

    def test_chunk_reuse_with_onnx_and_plugin_worker(self):
        source, plan, _ = self.build("hwc", "chw32", "float32", (3, 91, 257))
        feeds = plan.parent / "inputs"
        feeds.mkdir()
        for step, n in enumerate([1, 3, 1]):
            data = np.arange(n * 3 * 91 * 257, dtype=np.float32).reshape(n, 3, 91, 257)
            np.savez(feeds / f"{step}.npz", x=(data % 31) - 15)
        for plugins in [[], PLUGIN]:
            with self.subTest(python=bool(plugins)):
                comparison = report(
                    "run",
                    source,
                    plan,
                    "--threads",
                    "1",
                    "--load-inputs",
                    feeds,
                    "--stream",
                    *EXACT,
                    *plugins,
                )
                self.assertEqual(comparison["pairs"][0]["matched"], 3)
        exe = CLI.parents[2] / "examples/trt/layout/layout.exe"
        record = json.loads(invoke(exe, plan).stdout)
        self.assertEqual(record["channel_staging_bytes"], 2 * 256 * 1024)
