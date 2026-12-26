# SPDX-License-Identifier: Apache-2.0
"""Keep the integration's output checks and offline behavior under test without downloads."""

import hashlib
import json
import re
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from cli_support import CLI, EXAMPLES, invoke

EXAMPLE = EXAMPLES / "integrations/onnxruntime-mnist"


class MnistIntegration(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.example = runpy.run_path(str(EXAMPLE / "mnist.py"))
        self.stage = runpy.run_path(str(EXAMPLE / "run.py"))

    def test_score_check_catches_the_expected_error_and_rejects_another(self):
        reference = np.arange(10, dtype=np.float32).reshape(1, 10)
        reference[0, 7] = 12
        np.savez(self.root / "reference.npz", **{self.example["OUTPUT"]: reference})
        compare = self.example["compare"]
        self.assertEqual(compare(CLI, self.root, reference), 0)
        self.assertTrue(json.loads((self.root / "ort.json").read_text())["passed"])
        for cls in (3, 4):
            changed = reference.copy()
            changed[0, cls] += 0.0005
            self.assertEqual(changed.argmax(), 7)
            if cls == 3:
                self.assertGreater(compare(CLI, self.root, changed, perturbed=True), 0.0001)
                with self.assertRaisesRegex(SystemExit, "Unexpected CLI exit 1"):
                    compare(CLI, self.root, changed)
            else:
                with self.assertRaisesRegex(ValueError, "Wrong failure location"):
                    compare(CLI, self.root, changed, perturbed=True)
        with self.assertRaisesRegex(SystemExit, "Unexpected CLI exit 0"):
            compare(CLI, self.root, reference, perturbed=True)

    def test_native_replay_checks_original_references_without_downloading_mnist(self):
        native = runpy.run_path(str(EXAMPLE / "verify_native.py"))
        output = self.root / "replay"
        name = self.example["OUTPUT"]
        port = helper.make_tensor_value_info
        node = helper.make_node("Identity", ["Input3"], [name])
        graph = helper.make_graph(
            [node],
            "scores",
            [port("Input3", TensorProto.FLOAT, [1, 10])],
            [port(name, TensorProto.FLOAT, [1, 10])],
        )
        model = helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9
        )
        cases = {}
        for i in range(11):
            label = f"digit-{i}" if i < 10 else "zoo"
            group = "digits" if i < 10 else "mnist-12"
            dataset = self.root / group / f"test_data_set_{i % 10}"
            dataset.mkdir(parents=True)
            onnx.save_model(model, dataset.parent / "mnist-12.onnx")
            scores = np.zeros((1, 10), np.float32)
            scores[0, i % 10] = i + 1
            for kind, key in (("input", "Input3"), ("output", name)):
                tensor = numpy_helper.from_array(scores, key)
                (dataset / f"{kind}_0.pb").write_bytes(tensor.SerializeToString())
            report = self.root / "reports" / label
            report.mkdir(parents=True)
            np.savez(report / "reference.npz", **{name: scores})
            compare = self.example["compare"]
            cases[label] = {"max_abs_diff": compare(CLI, report, scores)}
            if i == 7:
                changed = scores.copy()
                changed[0, 3] += 0.0005
                cases[label]["control_max_abs_diff"] = compare(
                    CLI, report, changed, perturbed=True
                )
        original = {"cases": cases, "mtc_sha256": hashlib.sha256(CLI.read_bytes()).hexdigest()}
        native["write"](self.root / "reports/summary.json", original)
        summary = native["verify"](CLI, self.root, output)
        self.assertEqual(summary["original_cli_sha256"], summary["native_cli_sha256"])
        self.assertEqual(summary["native_max_abs_diff"], 0)
        self.assertEqual(len(summary["cases"]), 11)
        self.assertEqual(summary["control"]["index"], [0, 3])
        self.assertEqual(len(list((output / "control").glob("*.svg"))), 2)
        with self.assertRaises(FileExistsError):
            native["verify"](CLI, self.root, output)

        portable = self.root / "polygraphy"
        self.assertEqual(
            invoke(
                "data", "import-onnx", self.root / "mnist-12", "--polygraphy", "-o", portable
            ).returncode,
            0,
        )
        compare_live = runpy.run_path(str(EXAMPLE / "verify_roundtrip.py"))[
            "compare_polygraphy"
        ]
        args = (self.root / "mnist-12/mnist-12.onnx", portable, self.root / "reports", ["zoo"])
        _, cases = compare_live(*args)
        self.assertTrue(cases["zoo"]["matches_recording"])
        self.assertEqual(cases["zoo"]["max_abs_diff"], 0.0)
        recorded = self.root / "reports/zoo/ort.npz"
        np.savez(recorded, **{name: scores + np.float32(0.00001)})
        _, cases = compare_live(*args)
        self.assertFalse(cases["zoo"]["matches_recording"])

        # A live run still passes if someone replaces only the cached NPZ.
        # Check the native wrapper refuses to claim such reports agree.
        stale = self.root / "reports/zoo/reference.npz"
        np.savez(stale, **{name: scores + 1.0})
        with self.assertRaises(AssertionError):
            compare_live(*args)
        failed = self.root / "inconsistent"
        with self.assertRaisesRegex(RuntimeError, "Expected exit 0, got 1"):
            native["verify"](CLI, self.root, failed)
        self.assertFalse(failed.exists())
        self.assertFalse(list(self.root.glob(".mnist-*")))

    def test_offline_cache_never_fetches_missing_or_damaged_sources(self):
        stage = self.stage["stage"]
        cache = self.root / "cache"
        cache.mkdir()
        source = cache / "ort_test_dir_utils.py"
        with patch.dict(stage.__globals__, urlopen=self.fail):
            with self.assertRaisesRegex(SystemExit, "Missing offline input"):
                stage(cache, self.root / "first", True)
            source.write_text("unverified")
            for offline in (True, False):
                with self.assertRaisesRegex(SystemExit, "SHA-256 mismatch"):
                    stage(cache, self.root / f"bad-{offline}", offline)
        self.assertEqual(source.read_text(), "unverified")

    def test_roundtrip_rejects_unverified_upstream_files(self):
        example = runpy.run_path(str(EXAMPLE / "verify_roundtrip.py"))
        src = self.root / "inputs"
        src.mkdir()
        dst = self.root / "tools"
        dst.mkdir()
        path = src / "ort_test_dir_utils.py"
        path.write_text("raise AssertionError('unverified source')")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            example["stage_tools"](src, dst)
        self.assertEqual(list(dst.iterdir()), [])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            example["verified"](path, example["MODEL_SHA256"])

    def test_license_and_bilingual_commands_stay_in_sync(self):
        digest = hashlib.sha256((EXAMPLE / "LICENSE.onnxruntime").read_bytes()).hexdigest()
        self.assertEqual(digest, self.stage["FILES"]["LICENSE"][1])
        english, chinese = (EXAMPLE / "README.md").read_text().split("## 简体中文\n")
        pattern = r"```sh\n(.*?)\n```"
        commands = re.findall(pattern, english, re.DOTALL)
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands, re.findall(pattern, chinese, re.DOTALL))
