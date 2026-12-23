# SPDX-License-Identifier: Apache-2.0

"""Build and revalidate real plans, exchanging checks with Polygraphy."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from trt_support import EXACT, invoke, report

from cli_support import CLI, EXAMPLES

MIXED = ["--fp16", "--layer-precisions", "add:float16", "--builder-optimization-level", "0"]


class EngineDebug(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.model = self.root / "rounding.onnx"
        self.engine = self.root / "checked.engine"
        self.temp = self.root / "polygraphy_debug.engine"
        self.oracle = [CLI, "run", self.model, "{model}", "--threads", "1", *EXACT]
        invoke(sys.executable, EXAMPLES / "debug/precision.py", self.model)

    def debug(self, mode, *args, check=None, status=0):
        res = invoke(
            CLI,
            "debug",
            mode,
            self.model,
            *args,
            "--json",
            "--hide-fail-output",
            "--check",
            *(self.oracle if check is None else check),
            directory=self.root,
            status=status,
        )
        if status:
            return res.stderr
        return json.loads(res.stdout)

    def test_each_build_checks_and_archives_the_engine_and_tactics(self):
        check = [
            sys.executable,
            "-c",
            """import os,sys,subprocess
assert os.environ["MTC_MODEL"] == sys.argv[-1]
subprocess.run(sys.argv[1:],check=True)
sys.exit(int(os.environ["MTC_ITERATION"]))
""",
            CLI,
            "inspect",
            "model",
            "{model}",
        ]
        data = self.debug(
            "build",
            "--until",
            "bad",
            "--save-tactics",
            "tactics.json",
            "--artifacts",
            "trial.engine",
            "tactics.json",
            "--iter-artifact",
            "trial.engine",
            "--art-dir",
            "logs",
            "-o",
            self.engine,
            "--no-remove-intermediate",
            check=check,
        )
        self.assertEqual([s["exit_code"] for s in data["steps"]], [0, 1])
        for i, bucket in enumerate(("good", "bad")):
            folder = self.root / "logs" / bucket
            plan = folder / f"trial_N{i}.engine"
            self.assertTrue(report("run", self.model, plan, *EXACT)["passed"])
            record = report("inspect", "tactics", folder / f"tactics_N{i}.json")
            self.assertEqual(record["polygraphy_class"], "TacticReplayData")
            self.assertTrue(record["replay"])
        diff = report("inspect", "diff-tactics", "--dir", self.root / "logs")
        self.assertEqual([diff["good_files"], diff["bad_files"]], [1, 1])
        self.assertEqual(plan.read_bytes(), self.engine.read_bytes())
        self.assertEqual(plan.read_bytes(), (self.root / "trial.engine").read_bytes())
        self.assertFalse((self.root / "tactics.json").exists())

    def test_precision_replay_and_polygraphy_oracle(self):
        checkpoint = self.root / "replay.json"
        data = self.debug(
            "precision", *MIXED, "--save-debug-replay", checkpoint, "-o", self.engine
        )
        self.assertEqual(data["layers"], ["add"])
        self.assertEqual(data["eligible"], 2)
        self.assertEqual([s["num_nodes"] for s in data["steps"]], [0, 2, 1, 1])
        self.assertEqual([s["exit_code"] for s in data["steps"]], [1, 0, 0, 0])
        self.assertTrue(report("run", self.model, self.engine, *EXACT)["passed"])
        self.assertFalse(self.temp.exists())
        resumed = self.debug("precision", *MIXED, "--load-debug-replay", checkpoint)
        self.assertEqual(resumed["replayed"], 3)
        self.assertFalse(resumed["steps"][-1]["replayed"])
        self.assertIn(
            "mismatch",
            self.debug(
                "precision",
                *MIXED,
                "--direction",
                "reverse",
                "--load-debug-replay",
                checkpoint,
                status=2,
            ),
        )
        self.assertIn(
            "revalidation",
            self.debug(
                "precision",
                *MIXED,
                "--load-debug-replay",
                checkpoint,
                "-o",
                "stale.engine",
                check=[sys.executable, "-c", "raise SystemExit(1)"],
                status=2,
            ),
        )
        self.assertFalse((self.root / "stale.engine").exists())
        upstream = invoke(
            sys.executable,
            "-c",
            "from polygraphy.tools import main; raise SystemExit(main())",
            "debug",
            "precision",
            self.model,
            *MIXED,
            "--mode",
            "linear",
            "--hide-fail-output",
            "--check",
            CLI,
            "run",
            self.model,
            self.temp,
            *EXACT,
            directory=self.root,
        )
        self.assertIn("first 1 layer(s)", upstream.stdout + upstream.stderr)

    def test_reverse_linear_and_boundary_verdicts(self):
        found = self.debug("precision", *MIXED, "--dir", "reverse", "--mode", "linear")
        self.assertEqual(found["layers"], ["add", "relu"])
        self.assertEqual([s["exit_code"] for s in found["steps"]], [1, 1, 0, 0])
        good = self.debug("precision", *MIXED, check=[sys.executable, "-c", "pass"])
        self.assertEqual(good["layers"], [])
        self.assertEqual(good["iterations"], 2)
        failed = self.debug(
            "precision",
            *MIXED,
            "-o",
            self.engine,
            status=2,
            check=[sys.executable, "-c", "raise SystemExit(1)"],
        )
        self.assertIn("no precision configuration passed", failed)
        self.assertFalse(self.engine.exists())
        self.assertFalse(self.temp.exists())
