# SPDX-License-Identifier: Apache-2.0
"""Exercise callbacks in the parent of real ONNX Runtime model runs."""

import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from onnx import TensorProto
from test_onnxrt import identities

from cli_support import EXAMPLES, invoke

FEEDS = EXAMPLES / "inputs/load_data.py"
POST = "--postprocess-func-script"
COMPARE = "--compare-func-script"


class LiveOutputCallbacks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))
        self.root = Path(tmp.name)
        self.model = self.root / "batched.onnx"
        identities(self.model, [("x", TensorProto.FLOAT, ["n", 2])])
        self.script = self.root / "callbacks.py"
        self.events = self.root / "calls"
        self.script.write_text(
            textwrap.dedent("""
            import numpy as np
            from pathlib import Path

            def log(event):
                with Path(__file__).with_name("calls").open("a") as f:
                    print(event, file=f)

            log("loaded")

            def postprocess_outputs(row):
                assert row.runtime is not None and row.runtime >= 0
                assert list(row) == ["x_out"]
                x = row["x_out"]
                log(row.runner_name)
                # Mutating this copy must leave the raw capture untouched.
                x *= 4
                return {"total": x.sum(axis=1)}

            def compare_outputs(a, b):
                log(f"{a.runner_name}->{b.runner_name}")
                assert a.runtime is not None and b.runtime is not None
                assert list(a) == list(b) == ["total"]
                return {"equal": np.array_equal(a["total"], b["total"])}
        """)
        )
        self.source = ["--threads", "1", "--data-loader-script", FEEDS]
        self.flags = [POST, self.script, COMPARE, self.script]

    def result(self, *args):
        proc = invoke("run", *args, "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout[:300])
        self.assertEqual(proc.stderr, "")
        return json.loads(proc.stdout)

    def test_callbacks_run_once_per_real_sample_and_keep_raw_values(self):
        modes = [["--warm-up", "1"], ["--stream"], ["--use-subprocess"]]
        for i, mode in enumerate(modes):
            with self.subTest(mode=mode):
                self.events.unlink(missing_ok=True)
                raw = self.root / f"raw-{i}"
                report = self.result(
                    self.model,
                    self.model,
                    *self.source,
                    "--name",
                    "cpu",
                    "--name",
                    "copy",
                    *mode,
                    "--save-outputs",
                    raw,
                    *self.flags,
                    "--validate",
                )
                self.assertTrue(report["passed"])
                (criterion,) = report["accuracy"]["comparisons"]
                self.assertEqual(criterion["pairs"][0]["matched"], 3)
                self.assertEqual(len(report["validation"]["checks"]), 6)
                self.assertEqual(
                    self.events.read_text().splitlines(),
                    ["loaded", *(["cpu", "copy", "cpu->copy"] * 3)],
                )
                for path, n in zip(sorted(raw.iterdir()), [1, 3, 2], strict=True):
                    rows = json.loads(path.read_bytes())["runners"]
                    self.assertEqual(len(rows), 2)
                    for row in rows:
                        (tensor,) = row["iterations"][0]["outputs"]["tensors"]
                        self.assertEqual(tensor["name"], "x_out")
                        self.assertEqual(tensor["shape"], [n, 2])
                        self.assertEqual(tensor["data"][:2], [-0.5, -0.25])

    def test_streaming_inference_preserves_script_scores_and_thresholds(self):
        from polygraphy.comparator import AccuracyResults

        with self.script.open("a", encoding="utf8") as f:
            f.write(
                textwrap.dedent("""
                from polygraphy.comparator import L2Result, L2Threshold

                class Distance:
                    def thresholds_for(self, name):
                        return L2Threshold(1e-5)

                    def __call__(self, a, b):
                        assert a.runtime is not None and b.runtime is not None
                        value = np.linalg.norm(a["total"] - b["total"])
                        return {"drift": L2Result(value, self.thresholds_for("drift"))}
            """)
            )
        saved = self.root / "scores.json"
        result = self.result(
            self.model,
            self.model,
            *self.source,
            "--name",
            "cpu",
            "--name",
            "copy",
            "--stream",
            POST,
            self.script,
            COMPARE,
            f"{self.script}:Distance",
            "--check-average",
            "--save-accuracy-results",
            saved,
        )
        (pair,) = result["pairs"]
        (average,) = pair["averages"]
        self.assertEqual(average["count"], 3)
        self.assertEqual(average["metric"]["value"], 0)
        (accuracy,) = AccuracyResults.load(str(saved))
        self.assertEqual(accuracy.aggregation, "average")
        self.assertEqual(len(accuracy[("cpu", "copy")]), 3)
        for row in accuracy[("cpu", "copy")]:
            self.assertEqual(row["drift"].l2_norm, 0)
            self.assertEqual(row["drift"].thresholds.threshold, 1e-5)

    def test_single_runner_and_alignment_with_saved_runner(self):
        raw = self.root / "baseline.json"
        single = self.result(
            self.model,
            *self.source,
            "--name",
            "golden",
            POST,
            self.script,
            "--save-outputs",
            raw,
        )
        (model,) = single["runners"]
        first = model["iterations"][0]
        self.assertEqual(
            first["outputs"]["tensors"],
            [
                {"name": "total", "shape": [1], "dtype": "float32", "data": [-3.0]},
            ],
        )
        self.assertEqual(self.events.read_text().splitlines(), ["loaded"] + ["golden"] * 3)
        for mode in [[], ["--stream"], ["--use-subprocess"]]:
            with self.subTest(mode=mode):
                self.events.unlink()
                result = self.result(
                    self.model,
                    *self.source,
                    "--name",
                    "live",
                    *mode,
                    "--load-outputs",
                    raw,
                    *self.flags,
                )
                self.assertEqual(result["pairs"][0]["matched"], 3)
                self.assertEqual(
                    self.events.read_text().splitlines(),
                    ["loaded", *(["live", "golden", "live->golden"] * 3)],
                )

    def test_bad_models_and_script_capture_collisions_never_import_callbacks(self):
        for args in [
            [self.root / "missing.onnx", POST, self.script],
            [self.model, "--stream", "--save-outputs", self.root, POST, self.script],
        ]:
            proc = invoke("run", *args, *self.source)
            self.assertEqual(proc.returncode, 2, proc.stdout)
            self.assertFalse(self.events.exists())
