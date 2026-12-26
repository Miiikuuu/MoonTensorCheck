# SPDX-License-Identifier: Apache-2.0

"""Reduce a real numeric regression. The check never reads operator names."""

import json
import os
import sys
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port

from cli_support import CLI, EXAMPLES

CHECK = EXAMPLES / "debug/check_bias.py"


def ops(path):
    onnx.checker.check_model(path, full_check=True)
    return [n.op_type for n in onnx.load(path).graph.node]


class Reduce(GraphCase):
    def setUp(self):
        super().setUp()
        self.candidate = self.root / "candidate.onnx"
        self.good = self.root / "good.onnx"
        self.replay = self.root / "steps.json"

    def reduce(self, *args, source=None, status=0):
        result = self.call(
            "debug",
            "reduce",
            source or self.changed,
            "-o",
            self.output,
            "--iter-artifact",
            self.candidate,
            "--fail-code",
            "17",
            "--fail-regex",
            "Unexpected nonzero",
            "--json",
            *args,
            "--check",
            sys.executable,
            CHECK,
            "{model}",
            status=status,
        )
        return json.loads(result) if status == 0 else result

    def test_static_onnx_inference_reduces_without_native_runtime(self):
        with patch.dict(
            os.environ,
            MTC_PYTHON=sys.executable,
            MTC_ONNXRUNTIME_LIBRARY=str(self.root / "missing.so"),
        ):
            self.reduce("--mode", "linear", "--no-onnxruntime-shape-inference")
            self.assertEqual(ops(self.output), ["Add"])

    def test_numeric_failure_matches_upstream_and_replays_search(self):
        oracle = self.root / "oracle.onnx"
        good = self.root / "oracle-good.onnx"
        result = polygraphy(
            "debug",
            "reduce",
            self.changed,
            "--mode",
            "linear",
            "-o",
            oracle,
            "--min-good",
            good,
            "--iter-artifact",
            self.candidate,
            "--save-debug-replay",
            self.replay,
            "--fail-code",
            "17",
            "--check",
            sys.executable,
            CHECK,
            self.candidate,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(ops(oracle), ["Add"])
        self.assertEqual(ops(good), ["Relu"])
        result = self.reduce(
            "--mode",
            "linear",
            "--min-good",
            self.good,
            "--load-debug-replay",
            self.replay,
            "--save-debug-replay",
            self.root / "native.json",
        )
        self.assertEqual(result["replayed"], 5)
        self.assertEqual([s["exit_code"] for s in result["steps"][-2:]], [17, 0])
        self.assertEqual(ops(self.output), ops(oracle))
        self.assertEqual(ops(self.good), ops(good))
        self.assertFalse(self.candidate.exists())
        inputs = {"positive": np.zeros((7, 2), dtype="f")}
        np.testing.assert_array_equal(
            execute(self.output, inputs)[0], execute(oracle, inputs)[0], strict=True
        )
        np.testing.assert_array_equal(
            execute(self.output, inputs)[0], np.full((7, 2), 0.125, dtype="f")
        )

    def test_replay_default_upstream_bisection_and_check_endpoints(self):
        result = polygraphy(
            "debug",
            "reduce",
            self.changed,
            "-o",
            self.root / "oracle.onnx",
            "--iter-artifact",
            self.candidate,
            "--save-debug-replay",
            self.replay,
            "--fail-code",
            "17",
            "--check",
            sys.executable,
            CHECK,
            self.candidate,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        search = self.reduce("--load-debug-replay", self.replay, "--min-good", self.good)
        self.assertEqual(search["replayed"], 2)
        self.assertEqual(search["steps"][0]["key"], "_N0_verify_start")
        self.assertEqual(ops(self.output), ["Add"])
        self.assertEqual(ops(self.good), ["Relu"])

    def test_bisection_maintains_contract_and_rechecks_the_final_graph(self):
        result = self.reduce(
            "--min-good", self.good, "--no-remove-intermediate", "--mode", "bisect"
        )
        self.assertEqual(ops(self.output), ["Add"])
        self.assertEqual(ops(self.good), ["Relu"])
        self.assertEqual(self.output.read_bytes(), self.candidate.read_bytes())
        self.assertEqual(result["steps"][-2]["key"], "_N0_verify_bad")
        self.assertFalse(result["steps"][-2]["success"])
        self.assertTrue(result["steps"][-1]["success"])

    def test_hold_each_public_boundary_fixed(self):
        original = onnx.load(self.changed)
        self.reduce("--no-reduce-inputs")
        self.assertEqual(ops(self.output), ["Relu", "Add"])
        self.assertEqual(onnx.load(self.output).graph.input, original.graph.input)
        self.output = self.root / "tail.onnx"
        self.reduce("--no-reduce-outputs")
        self.assertEqual(ops(self.output), ["Add", "ReduceSum"])
        self.assertEqual(onnx.load(self.output).graph.output, original.graph.output)

    def test_replay_rejects_an_unrelated_candidate_and_cannot_fake_a_failure(self):
        self.reduce("--save-debug-replay", self.replay)
        self.output = self.root / "unrelated.onnx"
        error = self.reduce("--load-debug-replay", self.replay, source=self.baseline, status=2)
        self.assertIn("mismatch", error)
        self.assertFalse(self.output.exists())
        self.call(
            "debug",
            "reduce",
            self.changed,
            "--iter-artifact",
            self.candidate,
            "--load-debug-replay",
            self.replay,
            "-o",
            self.output,
            "--check",
            sys.executable,
            "-c",
            "pass",
            status=2,
        )
        self.assertFalse(self.output.exists())
        self.assertFalse(self.candidate.exists())

    def test_minimize_long_chain_without_external_runtime_or_linear_scan(self):
        names = ["x", *[f"v{i}" for i in range(64)]]
        m = graph(
            [
                node(
                    "Abs" if i == 44 else "Identity",
                    [names[i]],
                    [names[i + 1]],
                    name=f"layer{i}",
                )
                for i in range(64)
            ],
            [port("x", FP, [1])],
            [port(names[-1], FP, [1])],
        )
        m.graph.value_info.extend(port(name, FP, [1]) for name in names[1:-1])
        self.save(m)
        result = json.loads(
            self.call(
                "debug",
                "reduce",
                self.model,
                "-o",
                self.output,
                "--iter-artifact",
                self.candidate,
                "--no-shape-inference",
                "--fail-regex",
                " Abs ",
                "--hide-fail-output",
                "--json",
                "--check",
                CLI,
                "inspect",
                "model",
                "{model}",
                "--graph",
            )
        )
        self.assertLess(result["iterations"], 20)
        self.assertEqual(ops(self.output), ["Abs"])

    def test_pass_does_not_write_a_false_reproducer(self):
        error = self.reduce(source=self.baseline, status=2)
        self.assertIn("failure not reproduced", error)
        self.assertFalse(self.candidate.exists())
        self.assertFalse(self.output.exists())
        self.candidate.write_text("reserved")
        self.reduce(status=2)
        self.assertEqual(self.candidate.read_text(), "reserved")
