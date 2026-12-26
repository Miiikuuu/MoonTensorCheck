# SPDX-License-Identifier: Apache-2.0
"""Compare engine inspector annotations and offline replay with Polygraphy."""

import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from consumer_support import blocks
from polygraphy.backend.trt.util import TensorInfo
from polygraphy.logger import G_LOGGER
from trt_support import BOUNDS, call, invoke, report, upstream

from cli_support import CLI, EXAMPLES, ROOT

PLUGINS = ["--allow-python", "--python-plugins", EXAMPLES / "plugins/qdp/copy_plugin.py"]


class EngineStatistics(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", self.work / "models")
        self.plan = self.work / "debug.engine"
        self.values = self.work / "values.json"
        self.layers = self.work / "layers.json"
        self.feeds = self.work / "inputs"
        self.feeds.mkdir()
        np.savez(self.feeds / "0.npz", x=np.array([[-2, 2.5], [0.875, -2]], dtype="f4"))
        np.savez(self.feeds / "1.npz", x=np.array([[30, 40]], dtype="f4"))

    def build(self, *marks, verbosity="detailed"):
        call(
            "convert",
            self.work / "models/changed.onnx",
            "-o",
            self.plan,
            *BOUNDS,
            "--builder-optimization-level",
            "0",
            "--profiling-verbosity",
            verbosity,
            *marks,
        )
        call(
            "run",
            self.plan,
            "--load-inputs",
            self.feeds,
            "--save-outputs",
            self.values,
            "--polygraphy",
        )

    def assert_ports(self, inspector):
        oracle = TensorInfo(str(self.values))
        text = upstream(
            "inspect",
            "model",
            self.plan,
            "--model-type",
            "engine",
            "--show",
            "layers",
            "--combine-tensor-info",
            self.values,
        ).stdout
        matched = set()
        count = 0
        total = 0
        for layer in inspector["Layers"]:
            for key in ["Inputs", "Outputs"]:
                for port in layer.get(key) or []:
                    total += 1
                    name = port["Name"]
                    if name not in oracle.tensors:
                        self.assertNotIn("TensorStatistics", port)
                        continue
                    summary = port["TensorStatistics"]
                    for field in ("min", "max", "avg"):
                        self.assertAlmostEqual(
                            summary[field], oracle.tensors[name][field], places=6
                        )
                    expected = oracle.get_tensor_statistics(name)
                    self.assertIn(expected, text)
                    self.assertEqual(
                        expected,
                        ", min={min:.2f}, max={max:.2f}, avg={avg:.2f}".format(**summary),
                    )
                    count += 1
                    matched.add(name)
        stats = inspector["TensorInfo"]
        self.assertTrue({"y", "sum"} <= matched)
        self.assertEqual(stats["matched_tensors"], len(matched))
        self.assertEqual(stats["matched_ports"], count)
        self.assertEqual(stats["total_ports"], total)
        self.assertEqual(
            stats["unmatched_tensors"], [k for k in oracle.tensors if k not in matched]
        )
        self.assertEqual(stats["iteration"], 0)

    def test_measurement_guide(self):
        en, zh = (
            (ROOT / "docs/TRT_TENSOR_INFO.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(en, "sh"), blocks(zh, "sh"))
        commands = blocks(en, "sh")[1].splitlines()
        self.assertEqual(commands[0], "python examples/onnxrt/generate.py target/observed")
        invoke(
            sys.executable,
            EXAMPLES / "onnxrt/generate.py",
            "target/observed",
            directory=self.work,
        )
        results = []
        for line in commands[1:]:
            command, *args = shlex.split(line)
            self.assertEqual(command, "$cli")
            results.append(invoke(CLI, *args, directory=self.work).stdout)
        live, offline = [json.loads(text)["inspector"] for text in results[-2:]]
        self.assertEqual(live, offline)
        self.assertGreaterEqual(live["TensorInfo"]["matched_tensors"], 2)

    def test_destinations_cannot_clobber_or_leave_partial_metadata(self):
        self.build("--mark-debug", "positive")
        inputs = self.work / "inputs.json"
        for target in (inputs, self.work / "absent" / "layers.json", self.values):
            with self.subTest(target=target):
                before = self.values.read_bytes()
                call(
                    "inspect",
                    "model",
                    self.plan,
                    "--save-input-metadata",
                    inputs,
                    "--save-layer-info",
                    target,
                    "--combine-tensor-info",
                    self.values,
                    status=2,
                )
                self.assertFalse(inputs.exists())
                self.assertEqual(self.values.read_bytes(), before)

    def test_unfused_tensors_and_saved_inspector(self):
        self.build("--mark-unfused-tensors-as-debug-tensors")
        original = report("inspect", "model", self.plan, "--save-layer-info", self.layers)
        opts = ["--show", "layers", "--combine-tensor-info", self.values]
        live = report("inspect", "model", self.plan, *opts)
        offline = report("inspect", "model", self.layers, "--trt", *opts)
        self.assertEqual(live["inspector"], offline["inspector"])
        self.assertNotIn("TensorInfo", original["inspector"])
        self.assertEqual(live["outputs"], original["outputs"])
        self.assert_ports(live["inspector"])

    def test_exact_names_with_debug_marking_and_trusted_plugins(self):
        self.build("--mark-debug", "positive")
        live = report(
            "inspect",
            "model",
            self.plan,
            "--save-layer-info",
            self.layers,
            "--combine-tensor-info",
            self.values,
            *PLUGINS,
        )
        inspector = live["inspector"]
        self.assertEqual(json.loads(self.layers.read_text()), inspector)
        # Optimized layer names may differ from the callback name "positive".
        self.assert_ports(inspector)
        self.assertIn("positive", TensorInfo(str(self.values)).tensors)

    def test_nondetailed_engine_does_not_create_empty_report(self):
        self.build(verbosity="layer_names_only")
        reason = call(
            "inspect",
            "model",
            self.plan,
            "--save-layer-info",
            self.layers,
            "--combine-tensor-info",
            self.values,
            status=2,
        )
        self.assertIn("--profiling-verbosity detailed", reason)
        self.assertFalse(self.layers.exists())
