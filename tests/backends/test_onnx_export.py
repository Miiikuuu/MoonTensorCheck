# SPDX-License-Identifier: Apache-2.0
"""Restore ONNX test directories from ordered feeds and runner outputs."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from polygraphy.comparator import RunResults
from polygraphy.json import save_json
from test_external import external, two_weights
from test_onnxrt import identities, session

from cli_support import EXAMPLES, invoke


def tensor(path):
    proto = onnx.load_tensor(str(path))
    onnx.checker.check_tensor(proto)
    return proto.name, numpy_helper.to_array(proto)


class ExportTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.model = self.work / "model.onnx"
        self.feeds = self.work / "inputs.json"
        self.golden = self.work / "expected.json"
        self.out = self.work / "test suite"

    def export(self, *args, source=None, dest=None, status=0):
        command = ["data", "export-onnx", source or self.feeds, "-o", dest or self.out]
        result = invoke(*command, *args)
        self.assertEqual(result.returncode, status, result.stderr + result.stdout)
        self.assertFalse(list(self.work.glob(".mtc-onnx-*")))
        if status == 2:
            self.assertFalse(result.stdout)
            self.assertIn("error:", result.stderr)
            if dest is None:
                self.assertFalse(self.out.exists())
            return result.stderr
        return result.stdout

    def test_port_order_and_round_trip_for_each_feed(self):
        identities(
            self.model,
            [
                ("x", TensorProto.FLOAT, ["n", 2]),
                ("id", TensorProto.INT64, ["n"]),
            ],
        )
        inputs = [
            {
                "id": np.arange(n, dtype=np.int64),
                "x": np.arange(n * 2, dtype=np.float32).reshape(n, 2),
            }
            for n in [2, 3, 1]
        ]
        save_json(inputs, str(self.feeds))
        results = RunResults()
        results.add([{"bad": np.array(11)} for _ in inputs], runner_name="unrelated")
        results.add(
            [{k + "_out": v for k, v in feed.items()} for feed in inputs], runner_name="correct"
        )
        results.save(str(self.golden))
        self.assertIn("--runner", self.export("--expected", self.golden, status=2))
        self.export("--expected", self.golden, "--runner", "2", status=2)
        self.export(
            "--model", self.model, "--copy-model", "--expected", self.golden, "--runner", "1"
        )
        copied = self.out / "model.onnx"
        self.assertEqual(copied.read_bytes(), self.model.read_bytes())
        runner = session(copied)
        for i, feed in enumerate(inputs):
            folder = self.out / f"test_data_set_{i}"
            x = dict(tensor(folder / f"input_{j}.pb") for j in range(2))
            y = dict(tensor(folder / f"output_{j}.pb") for j in range(2))
            self.assertEqual(list(x), ["x", "id"])
            self.assertEqual(list(y), ["x_out", "id_out"])
            for key in x:
                np.testing.assert_array_equal(x[key], feed[key], strict=True)
            for actual, ref in zip(runner.run(None, x), y.values(), strict=True):
                np.testing.assert_array_equal(actual, ref, strict=True)
        again = self.work / "reimport"
        result = invoke("data", "import-onnx", self.out, "--model", copied, "-o", again)
        self.assertEqual(result.returncode, 0, result.stderr)
        live = invoke(
            "run",
            copied,
            "--threads",
            "1",
            "--stream",
            "--load-inputs",
            again / "inputs",
            "--load-outputs",
            again / "expected",
            "--pair",
            "1",
            "0",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
        )
        self.assertEqual(live.returncode, 0, live.stderr)
        self.assertEqual(json.loads(live.stdout)["pairs"][0]["matched"], 3)

    def test_untrusted_tensor_names_remain_names_and_values_round_trip(self):
        label = "../../other/端口:1"
        document = json.loads((EXAMPLES / "validation/outputs.json").read_text())
        document["tensors"].extend(
            [
                {"name": label, "dtype": "int32", "shape": [0, 3], "data": []},
                {"name": "flag", "dtype": "bool", "shape": [], "data": [1]},
            ]
        )
        self.feeds.write_text(json.dumps(document))
        self.export()
        folder = self.out / "test_data_set_0"
        self.assertEqual(
            sorted(p.name for p in folder.iterdir()), [f"input_{i}.pb" for i in range(4)]
        )
        decoded = dict(tensor(folder / f"input_{i}.pb") for i in range(4))
        self.assertEqual(decoded[label].shape, (0, 3))
        self.assertEqual(decoded[label].dtype, np.int32)
        self.assertEqual(decoded["flag"].shape, ())
        self.assertEqual(decoded["flag"].dtype, np.bool_)
        self.assertTrue(np.isposinf(decoded["scores"][1]))
        self.assertTrue(np.isnan(decoded["loss"]))
        self.assertFalse((self.work / "other").exists())
        self.assertFalse((self.out / "model.onnx").exists())

    def test_empty_feeds_require_reference_outputs(self):
        self.feeds.write_text('{"inputs":[{"tensors":[]}]}')
        self.assertIn("zero-input", self.export(status=2))
        self.export("--expected", EXAMPLES / "layers/fp32.json")
        folder = self.out / "test_data_set_0"
        self.assertEqual(
            sorted(p.name for p in folder.iterdir()), [f"output_{n}.pb" for n in range(3)]
        )

    def test_model_validation_does_not_open_or_copy_external_references(self):
        model = two_weights()
        external(model.graph.initializer[0], "missing.bin")
        self.model.write_bytes(model.SerializeToString())
        save_json([{"x": np.ones((1, 4), dtype=np.float32)}], str(self.feeds))
        self.assertIn(
            "embedded weights", self.export("--model", self.model, "--copy-model", status=2)
        )
        self.export("--model", self.model)
        self.assertFalse((self.out / "model.onnx").exists())
        self.assertFalse((self.out / "missing.bin").exists())
        self.assertFalse((self.work / "missing.bin").exists())

    def test_invalid_options_late_mismatch_and_fresh_destination(self):
        identities(self.model, [("x", TensorProto.FLOAT, ["n", 2])])
        value = np.ones((2, 2), dtype=np.float32)
        save_json([{"x": value}] * 2, str(self.feeds))
        for options in [
            ("--copy-model",),
            ("--model", self.work),
            ("--runner", "0"),
            ("--polygraphy",),
            ("--expected",),
            ("--model", self.model, "--model", self.model),
            ("--expected", self.golden, "--runner", "-1"),
        ]:
            self.export(*options, status=2)
        for reps in [1, 3]:
            save_json([{"x_out": value}] * reps, str(self.golden))
            error = self.export("--expected", self.golden, "--model", self.model, status=2)
            self.assertIn("iteration counts", error)
        save_json([{"x_out": value}, {"x_out": value[:1]}], str(self.golden))
        error = self.export(
            "--model", self.model, "--copy-model", "--expected", self.golden, status=2
        )
        self.assertIn("test_data_set_1", error)
        self.assertIn("conflicts", error)
        self.out.mkdir()
        sentinel = self.out / "keep"
        sentinel.write_text("keep")
        self.export(dest=self.out, status=2)
        self.assertEqual(list(self.out.iterdir()), [sentinel])
        self.assertEqual(sentinel.read_text(), "keep")

    def test_indexed_feed_list_aligns_with_npz_directory(self):
        # The monolithic file triggers the row index. The expected values
        # live in separate binary files with a different batch boundary.
        rows = [np.arange(16384, dtype=np.float32) + i for i in range(4)]
        save_json([{"x": x} for x in rows], str(self.feeds))
        self.assertGreater(self.feeds.stat().st_size, 262144)
        ref = self.work / "ref"
        ref.mkdir()
        for i, row in enumerate(rows):
            np.savez(ref / f"{i}.npz", y=row)
        self.export("--expected", ref)
        for i, row in enumerate(rows):
            folder = self.out / f"test_data_set_{i}"
            for role, key in (("input", "x"), ("output", "y")):
                name, data = tensor(folder / f"{role}_0.pb")
                self.assertEqual(name, key)
                np.testing.assert_array_equal(data, row, strict=True)
