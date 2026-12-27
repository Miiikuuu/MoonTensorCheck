# SPDX-License-Identifier: Apache-2.0
"""Run trusted postprocessing and comparison scripts on saved model outputs."""

import json
import os
import py_compile
import runpy
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from polygraphy.comparator import AccuracyResults, RunResults
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from cli_support import CLI, EXAMPLES, invoke, invoke_polygraphy

RUN = EXAMPLES / "runs/three.json"
MNIST = EXAMPLES / "ascend/mnist_outputs.py"
POST = "--postprocess-func-script"
COMPARE = "--compare-func-script"


class OutputScripts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))
        self.root = Path(tmp.name)
        self.script = self.root / "output callbacks.py"
        self.events = self.root / "calls"
        self.saved = self.root / "accuracy.json"

    def write(self, source):
        self.script.write_text(textwrap.dedent(source), encoding="utf8")
        self.script.with_name("trace_calls.py").write_text(
            "from pathlib import Path\n"
            "def log(*args):\n"
            "    with Path(__file__).with_name('calls').open('a') as output:\n"
            "        print(*args, file=output)\n",
            encoding="utf8",
        )

    def report(self, *args, expected=0, warning=None):
        result = invoke(*args, "--json")
        self.assertEqual(result.returncode, expected, result.stderr + result.stdout[:500])
        if warning is None:
            self.assertEqual(result.stderr, "")
        else:
            self.assertIn(warning, result.stderr)
        data = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(data["passed"], expected == 0)
        return data

    def invalid(self, *args):
        result = invoke(*args)
        self.assertEqual(result.returncode, 2, result.stdout[:500] + result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn("error:", result.stderr)
        return result.stderr

    def test_real_ascend_captures_and_deliberate_regression_match_polygraphy_cli(self):
        flags = [POST, MNIST, COMPARE, MNIST]
        samples = 0
        for device, count in [("910b4", 3), ("a3-9382", 4), ("950pr", 4)]:
            source = EXAMPLES / f"ascend/mnist-{device}.json"
            pairs = [arg for i in range(1, count) for arg in ("--pair", "0", str(i))]
            native = self.report("--runs", source, *pairs, *flags)
            self.assertEqual([p["matched"] for p in native["pairs"]], [11] * (count - 1))
            samples += sum(p["total"] for p in native["pairs"])
        self.assertEqual(samples, 88)

        # Give both CLIs the same Polygraphy-format runs and the very same
        # source file. Compare every named decision, including a negative case.
        records = json.loads((EXAMPLES / "ascend/mnist-a3-9382.json").read_bytes())
        for changed in (False, True):
            runs = RunResults()
            for runner in (records["runners"][0], records["runners"][-1]):
                rows = []
                for sample in runner["iterations"]:
                    (t,) = sample["outputs"]["tensors"]
                    rows.append(
                        {t["name"]: np.array(t["data"], t["dtype"]).reshape(t["shape"])}
                    )
                if changed and runner["name"] != "ort-cpu":
                    rows[3]["Plus214_Output_0"].fill(0)
                runs.add(rows, runner_name=runner["name"])
            path = self.root / "mnist.json"
            runs.save(str(path))
            args = ["run", "--load-outputs", path, *flags, "--save-accuracy-results"]
            oracle = self.root / f"upstream-{changed}.json"
            actual = self.root / f"native-{changed}.json"
            upstream = invoke_polygraphy(*args, oracle)
            self.assertEqual(
                upstream.returncode, int(changed), upstream.stdout + upstream.stderr
            )
            report = self.report(*args, actual, expected=int(changed))
            (left,) = AccuracyResults.load(str(oracle))
            (right,) = AccuracyResults.load(str(actual))
            pair = ("ort-cpu", "ascend-mixed-bfloat16")
            self.assertEqual(left[pair], right[pair])
            self.assertEqual(list(right[pair][0]), ["digit", "confidence"])
            self.assertEqual(report["pairs"][0]["matched"], 11 - int(changed))
            if changed:
                self.assertEqual(report["first_iteration"], 3)
                self.assertEqual(report["first_failure"], "digit")
                self.assertIn("no stored scores", self.invalid("check", "accuracy", actual))

    def test_named_callbacks_share_state_and_stop_on_first_failed_sample(self):
        self.write("""
            import numpy as np
            from trace_calls import log

            log("import")
            seen = []

            def crop(row):
                assert row.runtime == 0.001
                assert list(row) == ["scores", "label"]
                assert row["scores"].dtype == np.float32
                seen.append(row.runner_name)
                log("post", row.runner_name)
                print("hook diagnostics")
                return {"flipped": row["scores"][::-1], "label": row["label"][0]}

            class Compare:
                def __init__(self):
                    log("init")

                def __call__(self, a, b):
                    assert a.runtime == b.runtime == 0.001
                    assert a["label"].shape == ()
                    assert list(b) == ["flipped", "label"]
                    assert seen[-3:] == ["reference", "fp16", "int8"]
                    log("pair", a.runner_name, b.runner_name)
                    return {"error": np.all(a["flipped"] == b["flipped"]), "ok": True}
        """)
        report = self.report(
            "--runs",
            RUN,
            POST,
            f"{self.script}:crop",
            COMPARE,
            f"{self.script}:Compare",
            "--validate",
            "--fail-fast",
            "--pair",
            "0",
            "1",
            "--pair",
            "0",
            "2",
            expected=1,
            warning="hook diagnostics",
        )
        self.assertTrue(report["stopped_early"] and report["validation"]["passed"])
        self.assertEqual(report["accuracy"]["criteria"], ["Compare"])
        (score,) = report["accuracy"]["comparisons"]
        self.assertEqual((score["first_pair"], score["first_iteration"]), (1, 0))
        self.assertEqual(score["first_failure"], "error")
        self.assertEqual(
            self.events.read_text().splitlines(),
            [
                "import",
                "init",
                "post reference",
                "post fp16",
                "post int8",
                "pair reference fp16",
                "pair reference int8",
            ],
        )

    def test_shared_and_socket_frames_remain_distinct_across_samples(self):
        self.write("""
            import numpy as np
            previous = None

            def postprocess_outputs(row):
                assert row.runtime is None
                assert row["empty"].shape == (0, 2)
                assert row["mask"].dtype == np.bool_
                assert np.isposinf(row["special"][0]) and np.isnan(row["special"][1])
                return {"data": row["data"][::-1], "empty": row["empty"]}

            def compare_outputs(a, b):
                global previous
                x, y = a["data"], b["data"]
                assert a.runner_name == "left" and b.runner_name == "right"
                assert x.dtype == y.dtype == np.float32
                assert x[-1] == 0 and y[-1] == 100 and x[0] > x[-1]
                assert not np.shares_memory(x, y)
                if previous is not None:
                    assert previous[0] == x[0] - 1
                previous = x
                x[-1] = 999
                return {"separate": y[-1] == 100, "empty": a["empty"].size == 0}
        """)
        runs = RunResults()
        for name, shift in [("left", 0), ("right", 100)]:
            runs.add(
                [
                    {
                        "data": np.arange(16401 + i, dtype=np.float32) + shift,
                        "empty": np.empty((0, 2), dtype=np.int32),
                        "mask": np.array(True),
                        "special": np.array([np.inf, np.nan]),
                    }
                    for i in range(3)
                ],
                runner_name=name,
            )
        source = self.root / "batches"
        with IterationWriter(str(source)) as writer:
            for row in runs.split():
                writer.append(row)
        for shm in ("0", "1"):
            with self.subTest(shm=shm), patch.dict(os.environ, MTC_WORKER_SHM=shm):
                report = self.report("--runs", source, POST, self.script, COMPARE, self.script)
                self.assertEqual(report["pairs"][0]["matched"], 3)

    def test_script_precedence_and_validation_of_transformed_values(self):
        self.write("""
            from polygraphy.comparator import IterationResult
            import numpy as np

            def postprocess_outputs(row):
                assert isinstance(row, IterationResult)
                assert row["scores"].shape == (2,)
                row["label"] = np.array(np.nan)
                return row

            def compare_outputs(a, b):
                assert np.isnan(a["label"]) and np.isnan(b["label"])
                return {"custom": True}
        """)
        flags = [POST, self.script, COMPARE, self.script]
        result = self.report(
            "run",
            "--load-outputs",
            RUN,
            "--postprocess",
            "top-1",
            "--compare",
            "simple",
            "--atol",
            "0",
            *flags,
            "--validate",
            expected=1,
            warning="overrides",
        )
        self.assertFalse(result["validation"]["passed"])
        self.assertTrue(result["accuracy"]["passed"])
        self.assertEqual(result["validation"]["first_failure"], "label")
        self.assertEqual(result["accuracy"]["criteria"], ["compare_outputs"])
        self.assertFalse(
            self.report("--runs", RUN, POST, self.script, "--validate", expected=1)["passed"]
        )
        self.assertTrue(self.report("--runs", RUN, *flags)["passed"])

    def test_each_callback_composes_with_the_other_builtin_stage(self):
        self.write("""
            import numpy as np
            def winners(row):
                return {"score_id": np.argmax(row["scores"]).astype(np.int32)}
        """)
        comparison = self.root / "compare.py"
        comparison.write_text(
            "def compare_outputs(a, b):\n"
            "    assert a['scores'].shape == b['scores'].shape == (1,)\n"
            "    return {'winner': a['scores'][0] == b['scores'][0]}\n"
        )
        builtin = self.report(
            "--runs", RUN, POST, f"{self.script}:winners", "--compare", "simple", "l2"
        )
        self.assertEqual(builtin["criteria"], ["simple", "l2"])
        for result in builtin["comparisons"]:
            self.assertEqual([p["matched"] for p in result["pairs"]], [3, 3])
        rule = self.report("--runs", RUN, COMPARE, comparison, "--postprocess", "scores:top-1")
        self.assertEqual([p["matched"] for p in rule["pairs"]], [3, 3])

    def test_explicit_file_uses_current_source_even_if_bytecode_looks_fresh(self):
        # Timestamp caches use the file size and whole seconds. A one-digit
        # threshold edit can otherwise leave yesterday's passing rule active.
        rule = "def compare_outputs(a, b): return {'limit': 1 < 2}\n"
        self.write(rule)
        stamp = self.script.stat().st_mtime_ns
        py_compile.compile(
            str(self.script),
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
        )
        self.write(rule.replace("1 < 2", "1 < 0"))
        os.utime(self.script, ns=(stamp, stamp))
        result = self.report("--runs", RUN, COMPARE, self.script, expected=1)
        self.assertEqual(result["first_failure"], "limit")

    def test_builtin_checks_and_help_do_not_require_python(self):
        with patch.dict(os.environ, MTC_PYTHON=str(self.root / "missing")):
            self.report("--runs", RUN, "--postprocess", "scores:top-1")
            for args in [("--help",), ("run", "--help")]:
                help_text = invoke(*args)
                self.assertEqual(help_text.returncode, 0)
                self.assertIn(POST, help_text.stdout)
                self.assertIn(COMPARE, help_text.stdout)

    def test_generation_and_invalid_plans_do_not_execute_the_script(self):
        self.write("""
            from trace_calls import log
            log("started")
            def compare_outputs(a, b):
                return {"custom": True}
        """)
        source = self.root / "literal $var '引号'.py"
        self.script.rename(source)
        generated = self.root / "generated.py"
        for args in [
            (RUN, RUN, COMPARE, source),
            ("check", "accuracy", RUN, POST, source),
            ("--runs", RUN, COMPARE, source, "--check-average", "--fail-fast"),
            ("--runs", RUN, COMPARE, source, "--save-heatmaps", self.root / "plots"),
            ("--runs", RUN, COMPARE, source, COMPARE, source),
            ("--runs", RUN, POST, source, POST, source),
            ("--runs", RUN, COMPARE, "not.py:"),
            ("--runs", RUN, POST, "not.txt"),
            ("--runs", RUN, POST),
            ("run", "fake.onnx", COMPARE, source),
            ("run", "--load-outputs", RUN, COMPARE, source, "--gen-script", source),
        ]:
            with self.subTest(args=args):
                self.invalid(*args)
        result = invoke(
            "run", "--load-outputs", RUN, COMPARE, source, "--gen-script", generated, "--json"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        program = runpy.run_path(str(generated))
        self.assertFalse(self.events.exists())
        replay = program["run"](CLI, capture_output=True)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertTrue(json.loads(replay.stdout)["passed"])
        self.assertEqual(self.events.read_text().splitlines(), ["started"])

    def test_callback_errors_are_input_errors_and_never_pass_or_save(self):
        cases = [
            (POST, "return {}", "nonempty mapping"),
            (POST, "return None", "nonempty mapping"),
            (POST, "return {' ': [1]}", "nonblank"),
            (POST, "return {'x': ['oops']}", "unsupported output type"),
            (COMPARE, "return {}", "nonempty mapping"),
            (COMPARE, "return {1: True}", "nonblank"),
            (COMPARE, "return {'x': 1}", "boolean comparison"),
            (COMPARE, "return {'x': np.array([False])}", "boolean comparison"),
            (COMPARE, "return False", "nonempty mapping"),
            (COMPARE, "raise RuntimeError('broken comparison')", "broken comparison"),
        ]
        for i, (flag, code, message) in enumerate(cases):
            with self.subTest(code=code):
                self.write(f"import numpy as np\ndef test{i}(*args): {code}\n")
                err = self.invalid(
                    "--runs",
                    RUN,
                    flag,
                    f"{self.script}:test{i}",
                    "--save-accuracy-results",
                    self.saved,
                )
                self.assertIn(message, err)
                self.assertIn("runner 0" if flag == POST else "pair 0,1", err)
                self.assertIn("iteration 0", err)
                self.assertFalse(self.saved.exists())
        self.assertIn("callable", self.invalid("--runs", RUN, COMPARE, self.script))
        self.assertIn(
            "FileNotFoundError", self.invalid("--runs", RUN, POST, self.root / "missing.py")
        )
