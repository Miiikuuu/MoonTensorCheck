# SPDX-License-Identifier: Apache-2.0

"""Exercise the offline run script generator and its real process boundary."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from polygraphy.logger import G_LOGGER
from test_saved_runners import poly_column

from cli_support import CLI, EXAMPLES, invoke, invoke_polygraphy

RUN = EXAMPLES / "runs/three.json"


class RunScript(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.script = self.work / "replay script.py"

    def generate(self, *args):
        result = invoke("run", "--gen-script", self.script, *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout + result.stderr, "")
        text = self.script.read_text(encoding="utf8")
        self.assertEqual(invoke("run", *args, "--gen", "-").stdout, text)
        return runpy.run_path(str(self.script))

    def execute(self, script=None, *, cli=CLI):
        return subprocess.run(
            [sys.executable, script or self.script],
            env={**os.environ, "MTC_CLI": str(cli)},
            cwd=self.work,
            capture_output=True,
            encoding="utf8",
            timeout=30,
            check=False,
        )

    def test_offline_script_and_direct_run_match_for_pass_and_failure(self):
        options = [
            "--load-outputs",
            RUN,
            "--pair",
            "0",
            "1",
            "--validate",
            "--compare",
            "simple",
            "l2",
            "--atol",
            "0.3",
            "--l2-threshold",
            "0.3",
            "--json",
        ]
        module = self.generate(*options)
        command = module["command"](CLI)
        self.assertEqual(command, [str(CLI), "run", *map(str, options)])
        command.clear()
        replayed = self.execute()
        self.assertEqual(replayed.returncode, 0, replayed.stderr)
        self.assertEqual(replayed.stdout, invoke("run", *options).stdout)
        self.assertEqual(len(json.loads(replayed.stdout)["validation"]["checks"]), 9)
        module["SETTINGS"]["arguments"][-2] = "0.01"
        changed = module["run"](CLI, cwd=self.work, capture_output=True)
        self.assertEqual(changed.returncode, 1, changed.stderr)
        self.assertEqual(changed.stdout, invoke("run", *options[:-2], "0.01", "--json").stdout)
        missing = self.execute(cli=self.work / "missing")
        self.assertEqual(missing.returncode, 2)
        self.assertIn("MTC_CLI", missing.stderr)

    def test_device_ids_follow_expanded_runners_without_opening_a_runtime(self):
        for model, flags in [
            ("missing.onnx", ["--provider", "cpu", "--provider", "cann", "--provider", "cann"]),
            ("missing.onnx", ["--onnxrt", "--trt", "--rtx"]),
            ("first.om", ["second.om", "third.om"]),
            ("first.plan", ["second.plan", "third.plan"]),
        ]:
            with self.subTest(model=model, flags=flags):
                ids = ["--devices", "0", "2", "1"]
                for plan in [[model, *flags, *ids], [*ids, model, *flags]]:
                    args = [*plan, "--sequential-runners"]
                    script = self.generate(*args)
                    self.assertEqual(script["command"](CLI), [str(CLI), "run", *args])
                    self.script.unlink()

    def test_bad_device_lists_cannot_create_scripts_or_activate_runners(self):
        for args in [
            ["a.om", "--devices"],
            ["a.om", "--devices", "-1"],
            ["a.om", "b.om", "--devices", "0", "-1"],
            ["a.om", "--devices", "0.5"],
            ["a.om", "--devices", "1", "--devices", "0"],
            ["a.om", "--device", "1", "--devices", "0"],
            ["a.om", "b.om", "--devices", "0"],
            ["a.onnx", "--provider", "cpu", "--provider", "cuda", "--devices", "1", "0"],
            ["a.onnx", "b.om", "--devices", "1", "0"],
            ["a.onnx", "--pluginref", "--devices", "0"],
            ["--load-outputs", RUN, "--devices", "1"],
        ]:
            with self.subTest(args=args):
                for mode in [[], ["--gen-script", self.script]]:
                    result = invoke("run", *args, *mode)
                    self.assertEqual(result.returncode, 2, result.stdout)
                    self.assertIn("device", result.stderr)
                    self.assertFalse(self.script.exists())

    def test_compare_generated_scripts_with_polygraphy(self):
        a = poly_column(self.work / "ref.json", "ref", [1, 2, 3])
        b = poly_column(self.work / "test.json", "test", [1, 2.25, 3])
        for limit, status in (("0.3", 0), ("0.2", 1)):
            with self.subTest(limit=limit):
                args = [
                    "--load-outputs",
                    a,
                    b,
                    "--compare",
                    "l2",
                    "--l2-threshold",
                    limit,
                    "--validate",
                ]
                oracle = self.work / f"oracle-{limit}.py"
                invoke_polygraphy("run", *args, "--gen-script", oracle, check=True)
                self.generate(*args, "--json")
                upstream = self.execute(oracle)
                native = self.execute()
                self.assertEqual(upstream.returncode, status, upstream.stderr + upstream.stdout)
                self.assertEqual(native.returncode, status, native.stderr)
                self.assertEqual(json.loads(native.stdout)["passed"], status == 0)
                self.script.unlink()

    def test_literal_paths_repeated_options_and_no_shell(self):
        name = "带 空格🤖 \"'\\\n$(touch UNEXPECTED).json"
        (self.work / name).write_bytes(RUN.read_bytes())
        args = [
            "--load-outputs",
            name,
            "--pair",
            "1",
            "0",
            "--pair",
            "2",
            "0",
            "--postprocess",
            "top-1",
            "--compare",
            "indices",
            "--json",
        ]
        module = self.generate(*args)
        self.assertEqual(module["SETTINGS"]["arguments"], args)
        self.assertFalse((self.work / "UNEXPECTED").exists())
        result = self.execute()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(json.loads(result.stdout)["comparisons"][0]["pairs"]), 2)
        self.assertFalse((self.work / "UNEXPECTED").exists())

    def test_generation_does_not_load_models_build_engines_or_write_other_files(self):
        engine = self.work / "new.engine"
        raw = self.work / "raw"
        for args in [
            ["unavailable.onnx", "--onnx-outputs", "middle", "--fp-to-fp16"],
            ["unavailable.onnx", "--trt", "--save-engine", engine],
            [
                "--pyt",
                "missing.pt2",
                "--pyt-input-metadata",
                "signature.json",
                "--pyt-outputs",
                "scores",
            ],
            ["--tf", "missing.pb", "--tf-outputs", "scores=y:0"],
            ["--load-outputs", "a.json", "b.json", "--save-accuracy-results", engine],
        ]:
            with self.subTest(args=args):
                flags = args if "--load-outputs" in args else [*args, "--save-input-blob", raw]
                module = self.generate(*flags)
                self.assertEqual(module["SETTINGS"]["arguments"], list(map(str, flags)))
                self.assertFalse(engine.exists())
                self.assertFalse(raw.exists())
                self.script.unlink()

    def test_invalid_plans_existing_files_and_recursive_generation_are_rejected(self):
        for args in (
            ["--gen-script", self.script],
            ["m.onnx", "--gen-script"],
            ["m.onnx", "--gen-script", "--stream"],
            ["m.onnx", "--gen-script", self.script, "--gen", "-"],
            ["m.onnx", "--gen-script", self.script, "--provider", "bad"],
            ["m.onnx", "--gen-script", self.script, "--iterations", "0"],
            ["m.onnx", "--gen-script", self.script, "--compare", "simple"],
            ["m.onnx", "--gen-script", self.script, "--save-inputs", self.script],
            ["m.onnx", "--gen-script", self.script, "--stream", "--warm-up", "1"],
            ["--load-outputs", self.script, "--gen-script", self.script],
            ["--load-outputs", RUN, "--gen", self.script, "--compare", "unknown"],
        ):
            with self.subTest(args=args):
                result = invoke("run", *args)
                self.assertEqual(result.returncode, 2, result.stdout)
                self.assertFalse(self.script.exists())
        self.script.write_text("original", encoding="utf8")
        self.assertEqual(invoke("run", "x.onnx", "--gen", self.script).returncode, 2)
        self.assertEqual(self.script.read_text(), "original")
