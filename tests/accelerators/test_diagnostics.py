# SPDX-License-Identifier: Apache-2.0
"""Exercise TensorRT debug callbacks in both engine exchange directions."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from trt_support import BOUNDS, call, invoke, report, upstream

from cli_support import CLI, EXAMPLES, ROOT

ORACLE = """
import json, sys
import numpy as np
from polygraphy.backend.trt import EngineFromBytes, TrtRunner
from polygraphy.logger import G_LOGGER
with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
    with open(sys.argv[1], "rb") as f:
        source=EngineFromBytes(f.read())
    with TrtRunner(source) as runner:
        names=[]
        results=[]
        for path in sys.argv[2:]:
            with np.load(path) as feed:
                out=runner.infer({"x":feed["x"]})
            results.append({k: [list(v.shape),str(v.dtype),v.ravel().tolist()] for k,v in out.items()})
print(json.dumps(results))
"""
PLUGIN = ["--allow-python", "--python-plugins", EXAMPLES / "plugins/qdp/copy_plugin.py"]
BUILD = [*BOUNDS, "--builder-optimization-level", "0"]


class DebugCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        source = cls.root / "models"
        invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", source)
        cls.model = source / "changed.onnx"
        cls.plan = cls.root / "debug.engine"
        cls.feeds = cls.root / "feeds"
        cls.feeds.mkdir()
        cls.data = []
        for index, n in enumerate([1, 4, 2]):
            x = np.arange(-n, n, dtype=np.float32).reshape(n, 2) + index
            cls.data.append(x)
            np.savez(cls.feeds / f"{index}.npz", x=x)
        cls.flags = ["--mark-debug", "positive", "--decomposable-attentions"]
        cls.built = report("convert", cls.model, "-o", cls.plan, *cls.flags, *BUILD)

    def oracle(self, plan):
        result = invoke(sys.executable, "-c", ORACLE, plan, *sorted(self.feeds.glob("*.npz")))
        return json.loads(result.stdout.strip().splitlines()[-1])

    def run_plan(self, plan, *options):
        run = report("run", plan, "--load-inputs", self.feeds, *options)
        return [
            {t["name"]: [t["shape"], t["dtype"], t["data"]] for t in row["outputs"]["tensors"]}
            for row in run["runners"][0]["iterations"]
        ]

    def test_bilingual_debug_walkthrough(self):
        en, zh = (
            (ROOT / "docs/TRT_DIAGNOSTICS.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        blocks = re.findall(pattern, en, re.DOTALL)
        self.assertEqual(blocks, re.findall(pattern, zh, re.DOTALL))
        self.assertEqual(len(blocks), 1)
        lines = blocks[0].splitlines()
        self.assertEqual(
            lines[:3],
            [
                "moon build --release -j 1",
                "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe",
                "python examples/onnxrt/generate.py target/trace",
            ],
        )
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "target"
            target.mkdir()
            invoke(sys.executable, EXAMPLES / "onnxrt/generate.py", target / "trace")
            reports = []
            for line in lines[3:-1]:
                command, *args = shlex.split(line)
                self.assertEqual(command, "$cli")
                reports.append(json.loads(invoke(CLI, *args, directory=work).stdout))
            network, built, info, on, off = reports
            self.assertEqual(network["diagnostics"]["mark_debug"], ["positive"])
            self.assertTrue(built["diagnostics"]["decomposable_attentions"])
            self.assertEqual(len(info["outputs"]), 2)
            for doc, count, names in [
                (on, 2, ["y", "sum", "positive"]),
                (off, 1, ["y", "sum"]),
            ]:
                rows = doc["runners"][0]["iterations"]
                self.assertEqual(len(rows), count)
                for row in rows:
                    self.assertEqual([t["name"] for t in row["outputs"]["tensors"]], names)
            exe, plan = shlex.split(lines[-1])
            self.assertEqual(
                exe, "_build/native/release/build/examples/trt/diagnostics/diagnostics.exe"
            )
            result = invoke(
                CLI.parents[2] / "examples/trt/diagnostics/diagnostics.exe",
                plan,
                directory=work,
            )
            self.assertEqual(
                json.loads(result.stdout),
                {"name": "positive", "batches": [1, 4, 2], "debug_bytes": [8, 32, 16]},
            )
            verify = """
from polygraphy.json import load_json
import numpy as np
data=load_json("target/trace/values.json")
rows=next(iter(data.values()))
assert len(rows)==2
for row in rows:
    np.testing.assert_array_equal(row["positive"] + np.float32(0.125), row["y"])
"""
            invoke(sys.executable, "-c", verify, directory=work)

    def test_named_callbacks_match_polygraphy_and_clear_between_runs(self):
        network = report("inspect", "model", self.model, "--trt", *self.flags)
        self.assertEqual(network["diagnostics"], self.built["diagnostics"])
        self.assertEqual(
            network["diagnostics"],
            {
                "mark_debug": ["positive"],
                "unfused": False,
                "decomposable_attentions": True,
                "attention_inputs": [],
            },
        )
        info = report("inspect", "model", self.plan)
        self.assertEqual([x["name"] for x in info["outputs"]], ["y", "sum"])
        expected = self.oracle(self.plan)
        for plugins in [[], PLUGIN]:
            with self.subTest(python=bool(plugins)):
                outputs = self.run_plan(self.plan, *plugins)
                self.assertEqual(expected, outputs)
                for row, x in zip(outputs, self.data, strict=True):
                    self.assertEqual(list(row), ["y", "sum", "positive"])
                    self.assertEqual(row["positive"][0], list(x.shape))
                    np.testing.assert_array_equal(row["positive"][2], np.maximum(x, 0).ravel())

    def test_load_a_polygraphy_marked_engine(self):
        plan = self.root / "upstream.engine"
        upstream("convert", self.model, "-o", plan, "--convert-to", "trt", *self.flags, *BUILD)
        expected = self.oracle(plan)
        self.assertTrue(all("positive" in row for row in expected))
        self.assertEqual(self.run_plan(plan), expected)

    def test_unfused_callbacks_use_engine_names(self):
        plan = self.root / "unfused.plan"
        flags = ["--mark-unfused-tensors-as-debug-tensors"]
        built = report("convert", self.model, "-o", plan, *BUILD, *flags)
        self.assertTrue(built["diagnostics"]["unfused"])
        # The optimizer controls which callbacks exist. Compare this exact plan.
        self.assertEqual(self.run_plan(plan), self.oracle(plan))

    def test_limit_is_per_iteration_and_zero_disables_collection(self):
        with_debug = self.run_plan(self.plan, "--debug-tensor-limit", "32")
        self.assertEqual([len(row["positive"][2]) for row in with_debug], [2, 8, 4])
        for plugins in [[], PLUGIN]:
            bare = self.run_plan(self.plan, *plugins, "--debug-tensor-limit", "0")
            self.assertEqual(
                bare, [{k: v for k, v in row.items() if k != "positive"} for row in with_debug]
            )
        saved = self.root / "too-small.json"
        failure = call(
            "run",
            self.plan,
            "--load-inputs",
            self.feeds,
            "--debug-tensor-limit",
            "31",
            "--save-outputs",
            saved,
            status=2,
        )
        self.assertIn("debug tensor byte limit exceeded", failure)
        self.assertFalse(saved.exists())

    def test_parallel_reference_does_not_add_debug_ports_to_the_plan(self):
        plan = self.root / "mixed.engine"
        result = report(
            "run",
            self.model,
            "--onnxrt",
            "--trt",
            "--threads",
            "1",
            "--onnx-outputs",
            "y",
            "sum",
            "positive",
            "--mark-debug",
            "positive",
            "--save-engine",
            plan,
            "--load-inputs",
            self.feeds,
            "--stream",
            "--atol",
            "0",
            "--rtol",
            "0",
            *BUILD,
        )
        self.assertEqual(result["pairs"][0]["matched"], 3)
        info = report("inspect", "model", plan)
        self.assertEqual([x["name"] for x in info["outputs"]], ["y", "sum"])

    def test_plugin_build_and_missing_name(self):
        plan = self.root / "plugin.engine"
        call("convert", self.model, "-o", plan, *BUILD, *self.flags, *PLUGIN)
        self.assertEqual(self.run_plan(plan, *PLUGIN), self.oracle(plan))
        invalid = self.root / "invalid.plan"
        failure = call(
            "convert", self.model, "-o", invalid, "--mark-debug", "missing", *BUILD, status=2
        )
        self.assertIn("unknown TensorRT debug tensor", failure)
        self.assertFalse(invalid.exists())
