# SPDX-License-Identifier: Apache-2.0
"""Check Polygraphy provider priorities against a real ONNX Runtime build."""

import json
import os
import runpy
from unittest.mock import patch

import numpy as np
import onnxruntime as ort
from graph_support import GraphCase
from polygraphy import util
from polygraphy.comparator import RunResults
from polygraphy.logger import G_LOGGER

from cli_support import CLI, EXAMPLES, invoke_polygraphy

FEEDS = EXAMPLES / "inputs/load_data.py"
CPU = "CPUExecutionProvider"
AZURE = "AzureExecutionProvider"


class OrtPriority(GraphCase):
    def setUp(self):
        super().setUp()
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))

    def test_exact_and_partial_matches_use_runtime_order(self):
        available = ort.get_available_providers()
        for flag in ("--providers", "--execution-providers"):
            for name in ("cpuexec", "Cpu", CPU, "EXECUTION"):
                with self.subTest(flag=flag, name=name):
                    info = self.report("inspect", "runtime", flag, name)
                    self.assertEqual(info["version"], ort.__version__)
                    self.assertEqual(info["providers"], available)
                    self.assertEqual(
                        info["selected_providers"],
                        [util.find_str_in_iterable(name, available)],
                    )
        self.assertEqual(
            self.report("inspect", "runtime"),
            {"version": ort.__version__, "providers": available},
        )

    def test_check_registration_requires_an_explicit_provider_list(self):
        names = ["cpu"]
        expected = [CPU]
        if AZURE in ort.get_available_providers():
            names.insert(0, "Azure")
            expected.insert(0, AZURE)
        result = self.report(
            "inspect", "runtime", "--providers", *names, "--verify", "--device", "0"
        )
        self.assertEqual(result["selected_providers"], expected)
        self.assertTrue(result["registration_checked"])
        self.assertEqual(result["device_id"], 0)
        plan = self.report("inspect", "runtime", "--providers", *names)
        self.assertNotIn("registration_checked", plan)
        self.assertNotIn("device_id", plan)
        for flags in [
            ["--verify"],
            ["--providers", "cpu", "--device", "0"],
            ["--providers", "cpu", "--verify", "--verify"],
            ["--verify", "--providers", "missing", "cpu"],
        ]:
            self.call("inspect", "runtime", *flags, status=2)

    def test_same_flags_and_outputs_as_polygraphy(self):
        source = ["--data-loader-script", FEEDS, "--onnxrt"]
        for i, level in enumerate(
            (
                "ORT_DISABLE_ALL",
                "ORT_ENABLE_BASIC",
                "ORT_ENABLE_EXTENDED",
                "ORT_ENABLE_ALL",
            )
        ):
            flag = "--execution-providers" if i % 2 else "--providers"
            names = ["cpu"]
            if AZURE in ort.get_available_providers() and i >= 2:
                names = ["Azure", "CPU"] if i == 2 else ["cpu", "AzureExecutionProvider"]
            args = [
                "run",
                self.baseline,
                *source,
                flag,
                *names,
                "--graph-optimization-level",
                level,
            ]
            oracle = self.root / f"oracle-{i}.json"
            with self.subTest(level=level, names=names):
                result = invoke_polygraphy(
                    *args, "--sequential-runners", "--save-outputs", oracle, "--silent"
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                runs = RunResults.load(str(oracle))
                ((_, expected),) = runs.items()
                report = self.report(*args, "--threads", "1")
                (runner,) = report["runners"]
                self.assertEqual(len(runner["iterations"]), 3)
                for row, reference in zip(runner["iterations"], expected, strict=True):
                    outputs = row["outputs"]["tensors"]
                    self.assertEqual([t["name"] for t in outputs], list(reference.keys()))
                    for t in outputs:
                        value = np.array(t["data"], dtype=t["dtype"]).reshape(t["shape"])
                        np.testing.assert_array_equal(value, reference[t["name"]], strict=True)

    def test_priority_is_one_session_per_model_including_isolation(self):
        names = ["cpu"]
        if AZURE in ort.get_available_providers():
            names.insert(0, "Azure")
        settings = ["--providers", *names, "--graph-optimization-level", "ORT_ENABLE_BASIC"]
        for mode in [[], ["--stream"], ["--use-subprocess"]]:
            with self.subTest(mode=mode):
                compared = self.report(
                    "run",
                    self.baseline,
                    self.baseline,
                    "--threads",
                    "1",
                    *settings,
                    *mode,
                    "--data-loader-script",
                    FEEDS,
                )
                (pair,) = compared["pairs"]
                self.assertEqual(pair["matched"], 3)
        # The original singular flag still creates two independent runners.
        repeated = self.report(
            "run",
            self.baseline,
            "--provider",
            "cpu",
            "--provider",
            "cpu",
            "--threads",
            "1",
            "--data-loader-script",
            FEEDS,
        )
        self.assertEqual(repeated["pairs"][0]["matched"], 3)
        info = self.report("inspect", "model", *settings, self.baseline, "--threads", "1")
        self.assertEqual(info["inputs"][0]["name"], "x")
        lint = self.report(
            "check",
            "lint",
            self.baseline,
            *settings,
            "--data-loader-script",
            FEEDS,
            "--threads",
            "1",
        )
        self.assertTrue(lint["passed"])

    def test_no_silent_fallback_or_ambiguous_configuration(self):
        for flags in [
            ["--providers"],
            ["--providers", "--threads", "1"],
            ["--providers", "cpu", "--provider", "cpu"],
            ["--provider", "cpu", "--execution-providers", "cpu"],
            ["--execution-providers", "cpu", "--providers", "cpu"],
            ["--providers", "cpu", "CPU"],
            ["--providers", "cPu", CPU],
            ["--providers", "cpu", "--device", "2"],
            ["--providers", "cpu", "--no-cpu-fallback"],
            ["--providers", "missing", "cpu"],
            ["--graph-optimization-level", "ORT_OOPS"],
            ["--graph-optimization-level", "ORT_ENABLE_ALL", "--optimization", "all"],
        ]:
            with self.subTest(flags=flags):
                self.call("run", self.baseline, *flags, status=2)
        self.call(
            "run",
            "--load-outputs",
            EXAMPLES / "runs/three.json",
            "--providers",
            "cpu",
            status=2,
        )
        self.call("check", "lint", self.baseline, "--static", "--providers", "cpu", status=2)
        self.call("inspect", "model", self.baseline, "--graph", "--providers", "cpu", status=2)
        if "CANNExecutionProvider" not in ort.get_available_providers():
            for prefix in [["run", self.baseline], ["inspect", "runtime"]]:
                error = self.call(*prefix, "--providers", "CANN", "CPU", status=2)
                self.assertIn("CANN", error)
                self.assertIn("unavailable", error)
        if AZURE in ort.get_available_providers():
            # This graph has arithmetic nodes requiring the CPU provider.
            self.call(
                "run",
                self.baseline,
                "--providers",
                "Azure",
                "--threads",
                "1",
                "--no-cpu-fallback",
                status=2,
            )

    def test_replay_preserves_priorities_without_loading_ort_at_generation(self):
        target = self.root / "replay.py"
        args = [
            self.baseline,
            "--providers",
            "CPU",
            "--threads",
            "1",
            "--graph-optimization-level",
            "ORT_ENABLE_EXTENDED",
            "--data-loader-script",
            FEEDS,
        ]
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "not-installed")):
            self.call("run", *args, "--json", "--gen-script", target)
        module = runpy.run_path(str(target))
        replay = module["run"](CLI, capture_output=True)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        (runner,) = json.loads(replay.stdout)["runners"]
        self.assertEqual(len(runner["iterations"]), 3)
