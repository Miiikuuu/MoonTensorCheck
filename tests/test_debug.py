# SPDX-License-Identifier: Apache-2.0

"""Run real check commands and exchange debug repeat replays with Polygraphy."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI


class DebugRepeat(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def call(self, *args, status=0, stdin=None):
        result = subprocess.run(
            [CLI, "debug", "repeat", *args],
            cwd=self.root,
            capture_output=True,
            input=stdin,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(result.returncode, status, f"{result.stderr}\n{result.stdout}")
        return result

    def series(self, *args, script, argv=()):
        return json.loads(
            self.call("--json", *args, "--check", sys.executable, "-c", script, *argv).stdout
        )

    def test_until_codes_and_patterns(self):
        script = (
            "import sys; i=int(sys.argv[1]); print(f'item {i}', file=sys.stderr); sys.exit(i)"
        )
        for args, expected in [
            (["--until", "5"], [True, False, False, False, False]),
            (["--until", "bad", "--fail-code", "2", "4"], [True, True, False]),
            (["--until", "4", "--ignore-fail-code", "1", "3"], [True, True, False, True]),
            (["--until", "4", "--fail-regex", r"item [02]"], [False, True, False, True]),
            (
                ["--until", "4", "--fail-regex", r"item [02]", "--fail-code", "1", "2"],
                [True, True, False, True],
            ),
            (
                ["--until", "4", "--ignore-fail-code", "0", "--fail-regex", r"item [02]"],
                [True, True, False, True],
            ),
            (["--until", "good", "--fail-code", "0", "1"], [False, False, True]),
        ]:
            with self.subTest(args=args):
                result = self.series(*args, script=script, argv=["{iteration}"])
                self.assertEqual([r["success"] for r in result["steps"]], expected)
                self.assertEqual(result["passed"], sum(expected))
                self.assertEqual(result["failed"], expected.count(False))

    def test_child_help_is_a_literal_argument(self):
        result = self.series(
            "--until",
            "1",
            script="import sys; assert sys.argv[1:] == ['--help', '-h']",
            argv=["--help", "-h"],
        )
        self.assertEqual(result["passed"], 1)

    def test_literal_arguments_artifact_sorting_and_iter_info(self):
        script = """import json,os,sys
from pathlib import Path
i = int(os.environ["MTC_ITERATION"])
assert i == json.load(open("iter.json"))["iteration"]
Path("file.txt").write_text(str(i)+sys.argv[1])
sys.exit(i % 2)
"""
        literal = "$(echo unexpected) $HOME > extra"
        data = self.series(
            "--until",
            "4",
            "--iter-info",
            "iter.json",
            "--artifacts",
            "file.txt",
            "--art-dir",
            "logs",
            script=script,
            argv=[literal],
        )
        self.assertEqual(data["passed"], 2)
        for i in range(4):
            bucket = "bad" if i % 2 else "good"
            self.assertEqual(
                (self.root / "logs" / bucket / f"file_N{i}.txt").read_text(), str(i) + literal
            )
        for path in ("file.txt", "iter.json", "extra"):
            self.assertFalse((self.root / path).exists())

    def test_cross_tool_replay_and_resume(self):
        checkpoint = self.root / "replay.json"
        script = "import sys; sys.exit(int(sys.argv[1])%2)"
        self.series(
            "--until",
            "3",
            "--save-debug-replay",
            checkpoint,
            script=script,
            argv=["{iteration}"],
        )
        values = json.loads(checkpoint.read_text())
        self.assertEqual(list(values), ["_N0", "_N1", "_N2"])
        self.assertEqual(values["_N1"]["polygraphy_class"], "IterationContext")
        skip = json.loads((self.root / "replay_skip_current.json").read_text())
        self.assertFalse(skip["_N2"]["success"])
        self.assertTrue(values["_N2"]["success"])
        oracle = self.root / "poly.json"
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; raise SystemExit(main())",
                "debug",
                "repeat",
                "--until",
                "4",
                "--load-debug-replay",
                checkpoint,
                "--save-debug-replay",
                oracle,
                "--check",
                sys.executable,
                "-c",
                "import sys; sys.exit(8)",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(
            [r["success"] for r in json.loads(oracle.read_text()).values()],
            [True, False, True, False],
        )
        resumed = self.series(
            "--until",
            "5",
            "--load-debug-replay",
            oracle,
            "--save-debug-replay",
            "extended.json",
            script="pass",
        )
        self.assertEqual(resumed["replayed"], 4)
        self.assertEqual(resumed["passed"], 3)
        self.assertEqual(len(json.loads((self.root / "extended.json").read_text())), 5)
        self.assertEqual(values, json.loads(checkpoint.read_text()))
        restored = self.series(
            "--until",
            "3",
            "--load-debug-replay",
            checkpoint,
            "--save-debug-replay",
            "copy.json",
            script="raise RuntimeError('unexpected')",
        )
        self.assertEqual(restored["replayed"], 3)
        self.assertEqual(values, json.loads((self.root / "copy.json").read_text()))

    def test_timeout_and_manual_decisions(self):
        result = self.series(
            "--until", "1", "--timeout-ms", "75", script="import time; time.sleep(20)"
        )
        self.assertEqual(result["steps"][0]["exit_code"], 124)
        self.assertEqual(result["failed"], 1)
        result = self.call("--json", "--until", "3", "--interactive", stdin="p\nf\np\n")
        self.assertEqual(json.loads(result.stdout)["passed"], 2)

    def test_invalid_options_and_conflicts_do_not_start_a_child(self):
        sentinel = self.root / "saved.json"
        sentinel.write_text("unrelated")
        for arg in [
            ["--until", "0"],
            ["--until", "-2"],
            ["--until", "maybe"],
            ["--until", "2", "--fail-code", "2", "--ignore-fail-code", "1"],
            ["--until", "1", "--save-debug-replay", sentinel],
            ["--until", "1", "--load-debug-replay", sentinel],
            ["--until", "1", "--artifacts", sentinel],
            ["--until", "1", "--fail-regex", "["],
            ["--until", "1", "--iter-info", "a", "--save-debug-replay", "./a"],
            ["--until", "1", "--iter-info", "a.partial", "--save-debug-replay", "a"],
        ]:
            with self.subTest(args=arg):
                self.call(
                    *arg,
                    "--check",
                    sys.executable,
                    "-c",
                    "open('invoked','w').close()",
                    status=2,
                )
                self.assertFalse((self.root / "invoked").exists())
                self.assertEqual(sentinel.read_text(), "unrelated")
        self.call("--until", "2", status=2)

    def test_engine_flags_are_validated_before_sdk_loading(self):
        for mode, options, message in [
            ("build", [], "--until"),
            ("build", ["--until", "2", "--save-debug-replay", "r"], "unexpected"),
            ("build", ["--until", "2", "-o", "./a", "--iter-artifact", "a"], "conflicts"),
            (
                "build",
                ["--until", "2", "--save-tactics", "a", "--iter-artifact", "a"],
                "conflicts",
            ),
            (
                "build",
                ["--until", "2", "--save-tactics", "a", "--save-timing-cache", "b"],
                "mutually exclusive",
            ),
            ("precision", [], "--fp16"),
            ("precision", ["--int8", "-p", "float16"], "--precision"),
            ("precision", ["--fp16", "--direction", "up"], "--direction"),
            ("precision", ["--fp16", "--mode", "sample"], "--mode"),
            ("precision", ["--fp16", "--strongly-typed"], "strong typing"),
            ("build", ["--until", "1", "--iterations", "3"], "require --int8"),
            (
                "build",
                ["--until", "1", "--int8", "--calibration-data", "b", "--load-inputs", "a"],
                "one calibration input source",
            ),
            ("precision", ["--fp16", "--until", "2"], "unexpected"),
            ("reduce", ["--precision", "float32"], "unexpected"),
        ]:
            with self.subTest(mode=mode, options=options):
                res = subprocess.run(
                    [CLI, "debug", mode, "m.onnx", *options, "--check", "never-run"],
                    cwd=self.root,
                    text=True,
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
                self.assertEqual(res.returncode, 2)
                self.assertIn(message, res.stderr)
                self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
