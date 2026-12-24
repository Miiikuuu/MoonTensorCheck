# SPDX-License-Identifier: Apache-2.0
"""Compare TensorRT activation and weight budgets with the SDK and Polygraphy."""

import json
import re
import shlex
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from trt_support import EXACT, call, invoke, report

from cli_support import CLI, EXAMPLES, ROOT

# Use the build mode of the CLI under test.
EXAMPLE = CLI.parents[2] / "examples/trt/memory/memory.exe"
BUILD = [
    "--strongly-typed",
    "--weight-streaming",
    "--preview-features",
    "runtime_activation_resize_10_10",
    "--trt-min-shapes",
    "x:[1,128]",
    "--trt-opt-shapes",
    "x:[8,128]",
    "--trt-max-shapes",
    "x:[64,128]",
    "--builder-optimization-level",
    "0",
    "--memory-pool-limit",
    "workspace:32M",
]
BUDGETS = {
    "-2": {"weight_streaming_budget": -2},
    "-1": {"weight_streaming_budget": -1},
    "0%": {"weight_streaming_percent": 0.0},
    "37.5%": {"weight_streaming_percent": 37.5},
    "50%": {"weight_streaming_percent": 50.0},
    "100%": {"weight_streaming_percent": 100.0},
    "16K": {"weight_streaming_budget": 16384},
}
ORACLE = """
import json, sys
from pathlib import Path
import numpy as np
from polygraphy.backend.trt import EngineFromBytes, TrtRunner
from polygraphy.logger import G_LOGGER
with G_LOGGER.verbosity(G_LOGGER.CRITICAL):
    source = EngineFromBytes(Path(sys.argv[1]).read_bytes())
    results = {}
    for key, opts in json.loads(sys.argv[2]).items():
        with TrtRunner(source, allocation_strategy="runtime", **opts) as runner:
            engine = runner.engine
            total = engine.streamable_weights_size
            resident = engine.weight_streaming_budget_v2
            data = {
                "weights": dict(streamable_bytes=total, resident_bytes=resident,
                                scratch_bytes=engine.weight_streaming_scratch_memory_size,
                                enabled=resident < total),
                "static_bytes": engine.device_memory_size_v2,
                "profile_bytes": engine.get_device_memory_size_for_profile_v2(0),
                "reserved": [],
            }
            for n in [1, 8, 64, 1]:
                x = np.ones((n, 128), np.float32)
                out = runner.infer({"x": x})
                np.testing.assert_array_equal(out["y"], x)
                data["reserved"].append(runner.context_memory_buffer.allocated_nbytes)
            results[key] = data
print(json.dumps(results))
"""


class EngineMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.source = cls.root / "stream.onnx"
        cls.plan = cls.root / "stream.engine"
        invoke(sys.executable, EXAMPLES / "trt/memory/generate.py", cls.source)
        cls.built = report("convert", cls.source, "-o", cls.plan, *BUILD)
        cls.feeds = cls.root / "example.npz"
        x = np.random.default_rng(3).integers(-2, 3, (5, 128)).astype(np.float32)
        np.savez(cls.feeds, x=x)

    def trace(self, strategy, *plugins):
        result = json.loads(invoke(EXAMPLE, self.plan, strategy, *plugins).stdout)
        self.assertEqual([entry["batch"] for entry in result], [1, 8, 64, 1])
        stats = [entry["activation_memory"] for entry in result]
        capacity = allocations = 0
        for step in stats:
            self.assertEqual(step["strategy"], strategy)
            self.assertTrue(step["context_active"])
            if strategy == "static":
                capacity = step["static_bytes"]
                self.assertEqual(step["required_bytes"], capacity)
            else:
                if strategy == "profile":
                    self.assertEqual(step["required_bytes"], step["profile_bytes"])
                if step["required_bytes"] > capacity:
                    allocations += 1
                    capacity = step["required_bytes"]
            self.assertEqual(step["reserved_bytes"], capacity)
            self.assertEqual(step["managed_allocations"], allocations)
        self.assertEqual(stats[0]["required_bytes"], stats[-1]["required_bytes"])
        self.assertEqual(stats[-1]["managed_allocations"], stats[-2]["managed_allocations"])
        return stats

    def test_residency_and_shape_allocations_match_polygraphy(self):
        self.assertTrue(self.built["weight_streaming"])
        self.assertEqual(self.built["preview_features"], ["RUNTIME_ACTIVATION_RESIZE_10_10"])
        expected = json.loads(
            invoke(sys.executable, "-c", ORACLE, self.plan, json.dumps(BUDGETS))
            .stdout.strip()
            .splitlines()[-1]
        )
        for flag, result in expected.items():
            with self.subTest(budget=flag):
                info = report(
                    "inspect",
                    "model",
                    self.plan,
                    "--weight-streaming-budget",
                    flag,
                    "--allocation-strategy",
                    "runtime",
                )
                self.assertGreater(result["weights"]["streamable_bytes"], 0)
                self.assertEqual(info["weight_streaming"], result["weights"])
                for name in ["static_bytes", "profile_bytes"]:
                    self.assertEqual(info["activation_memory"][name], result[name])
                self.assertEqual(info["activation_memory"]["reserved_bytes"], 0)
                comparison = report(
                    "run",
                    self.source,
                    self.plan,
                    "--threads",
                    "1",
                    "--load-inputs",
                    self.feeds,
                    "--weight-streaming-budget",
                    flag,
                    "--allocation-strategy",
                    "runtime",
                    *EXACT,
                )
                self.assertEqual(comparison["pairs"][0]["matched"], 1)
        stats = self.trace("runtime")
        self.assertEqual([s["reserved_bytes"] for s in stats], expected["50%"]["reserved"])

    def test_static_profile_and_runtime(self):
        info = report("inspect", "model", self.plan)
        self.assertFalse(info["weight_streaming"]["enabled"])
        self.assertFalse(info["activation_memory"]["context_active"])
        self.assertEqual(info["activation_memory"]["reserved_bytes"], 0)
        self.assertEqual(info["activation_memory"]["strategy"], "static")
        self.assertEqual(info["activation_memory"]["static_bytes"], info["device_memory"])
        for strategy in ("static", "profile", "runtime"):
            with self.subTest(strategy=strategy):
                self.trace(strategy)

    def test_bilingual_guide_and_zero_budget(self):
        english, chinese = (
            (ROOT / "docs/TRT_MEMORY.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        blocks = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(blocks, re.findall(pattern, chinese, re.DOTALL))
        self.assertEqual(len(blocks), 1)
        lines = blocks[0].splitlines()
        self.assertEqual(
            lines[:4],
            [
                "moon build --release -j 1",
                "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe",
                "mkdir -p target",
                "mkdir target/memory",
            ],
        )
        self.assertEqual(len(lines), 9)
        source = "target/memory/stream.onnx"
        plan = "target/memory/stream.engine"
        # setUpClass ran these two commands with the same inputs in a fresh directory.
        self.assertEqual(
            shlex.split(lines[4]), ["python", "examples/trt/memory/generate.py", source]
        )
        self.assertEqual(
            shlex.split(lines[5]), ["$cli", "convert", source, "-o", plan, *BUILD, "--json"]
        )
        commands = [shlex.split(line) for line in lines[6:]]
        values = []
        for command, *args in commands:
            self.assertIn(plan, args)
            self.assertIn(
                command, ["$cli", "_build/native/release/build/examples/trt/memory/memory.exe"]
            )
            result = invoke(
                CLI if command == "$cli" else EXAMPLE,
                *(self.plan if x == plan else x for x in args),
            )
            values.append(json.loads(result.stdout))
        weights = values[0]["weight_streaming"]
        self.assertEqual(weights["resident_bytes"], weights["streamable_bytes"] // 2)
        self.assertEqual([row["batch"] for row in values[2]], [1, 8, 64, 1])

    def test_python_plugin_session_exposes_live_memory(self):
        expected = self.trace("runtime")
        worker = self.trace(
            "runtime", "--allow-python", EXAMPLES / "plugins/qdp/copy_plugin.py"
        )
        self.assertEqual(worker, expected)

    def test_unsupported_plans_and_oversized_budgets(self):
        self.assertIn(
            "exceeds streamable weights",
            call(
                "inspect",
                "model",
                self.plan,
                "--weight-streaming-budget",
                "8G",
                status=2,
            ),
        )
        plain = self.root / "ordinary.engine"
        call("convert", self.source, "-o", plain, *BUILD[2:])
        self.assertIn(
            "no streamable weights",
            call(
                "run",
                plain,
                "--weight-streaming-budget",
                "0%",
                status=2,
            ),
        )

    def test_builder_template(self):
        loader = self.root / "network.py"
        config = self.root / "weights.py"
        call("template", "trt-network", self.source, "-o", loader, "--strongly-typed")
        call("template", "trt-config", *BUILD, "-o", config)
        invoke(
            sys.executable,
            "-c",
            """
import network, weights, tensorrt as trt
builder, model, parser = network.load_network()
config = weights.load_config(builder, model)
assert config.get_flag(trt.BuilderFlag.WEIGHT_STREAMING)
assert config.get_preview_feature(trt.PreviewFeature.RUNTIME_ACTIVATION_RESIZE_10_10)
assert builder.build_serialized_network(model, config)
""",
            directory=self.root,
        )
