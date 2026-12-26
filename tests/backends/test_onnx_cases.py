# SPDX-License-Identifier: Apache-2.0
"""Import numbered ONNX test sets, then replay using native and Polygraphy readers."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from polygraphy.backend.onnxrt import OnnxrtRunner
from polygraphy.comparator import RunResults, StreamingDataLoader
from polygraphy.json import load_json
from test_onnxrt import identities, session

from cli_support import invoke


def save(folder, stem, data, name=None):
    folder.mkdir(exist_ok=True)
    path = folder / (stem + ".pb")
    path.write_bytes(numpy_helper.from_array(np.asarray(data), name).SerializeToString())
    return path


class OnnxCases(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.root = self.work / "ONNX tests"
        self.root.mkdir()
        self.model = self.root / "model.onnx"
        self.first = self.root / "test_data_set_2"
        self.last = self.root / "test_data_set_10"
        self.dest = self.work / "converted data"

    def call(self, *args, status=0):
        result = invoke(*args)
        self.assertEqual(result.returncode, status, result.stderr + result.stdout[:300])
        if status == 2:
            self.assertFalse(result.stdout)
            self.assertIn("error:", result.stderr)
            return result.stderr
        return result.stdout

    def convert(self, *options, source=None, dest=None, status=0):
        return self.call(
            "data",
            "import-onnx",
            source or self.root,
            "-o",
            dest or self.dest,
            *options,
            status=status,
        )

    def reject(self, *options, source=None):
        error = self.convert(*options, source=source, status=2)
        self.assertFalse(self.dest.exists())
        self.assertFalse(list(self.dest.parent.glob(self.dest.name + ".mtc-*")))
        return error

    def replay(self, model, dest, *options, status=0):
        result = self.call(
            "run",
            model,
            "--threads",
            "1",
            "--load-inputs",
            dest / "inputs",
            "--load-outputs",
            dest / "expected",
            "--pair",
            "1",
            "0",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
            *options,
            status=status,
        )
        report = json.loads(result)
        self.assertEqual(report["passed"], status == 0)
        (pair,) = report["pairs"]
        self.assertEqual(pair["reference"], "expected")
        return pair

    def test_numeric_order_multiple_named_ports_and_replay(self):
        identities(
            self.model,
            [
                ("features", TensorProto.FLOAT, ["batch", 2]),
                ("ids", TensorProto.INT64, ["batch"]),
            ],
        )
        for folder, n in [(self.last, 3), (self.first, 1)]:
            # Names control binding even if a producer changed file order.
            ids = np.arange(n, dtype=np.int64)
            data = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
            save(folder, "input_10", data, "features")
            save(folder, "input_2", ids, "ids")
            save(folder, "output_1", ids, "ids_out")
            save(folder, "output_0", data, "features_out")
            (folder / "notes.txt").write_text("unrelated")
        for portable in (False, True):
            dest = self.work / f"dataset-{portable}"
            options = ["--polygraphy"] if portable else []
            self.convert("--model", self.model, *options, dest=dest)
            manifest = json.loads((dest / "manifest.json").read_text())
            self.assertEqual(manifest["polygraphy"], portable)
            self.assertTrue(manifest["has_expected"])
            rows = manifest["cases"]
            self.assertEqual([r["iteration"] for r in rows], [0, 1])
            self.assertEqual([r["case"] for r in rows], [self.first.name, self.last.name])
            self.assertEqual(rows[0]["inputs"], ["input_2.pb", "input_10.pb"])
            self.assertNotIn(str(self.work), str(manifest))
            for mode in ([], ["--stream"]):
                pair = self.replay(self.model, dest, *mode)
                self.assertEqual(pair["matched"], 2)
                self.assertTrue(all(len(row["checks"]) == 2 for row in pair["iterations"]))
            if portable:
                feeds = StreamingDataLoader(str(dest / "inputs"))
                outputs = RunResults.load_streaming(str(dest / "expected"))
                with OnnxrtRunner(session(self.model)) as runner:
                    for n, feed, result in zip([1, 3], feeds, outputs, strict=True):
                        self.assertEqual(feed["features"].shape, (n, 2))
                        (expected,) = result["expected"]
                        actual = runner.infer(feed)
                        self.assertEqual(set(expected.keys()), set(actual.keys()))
                        for key in actual:
                            np.testing.assert_array_equal(
                                actual[key], expected[key], strict=True
                            )
        self.convert(source=self.last)
        self.assertEqual(self.replay(self.model, self.dest)["matched"], 1)

    def test_anonymous_tensors_need_port_numbers_and_detect_a_bad_reference(self):
        identities(self.model, [("x", TensorProto.FLOAT, [2])])
        save(self.first, "input_0", np.array([2, -5], dtype=np.float32))
        save(self.first, "output_0", np.array([2, -6], dtype=np.float32))
        self.assertIn("--model", self.reject())
        self.convert("--model", self.model, "--polygraphy")
        pair = self.replay(self.model, self.dest, "--stream", status=1)
        self.assertEqual(pair["mismatched"], 1)
        check = pair["iterations"][0]["checks"][0]
        self.assertEqual(check["name"], "x_out")
        self.assertEqual(check["stats"]["max_abs_index"], [1])
        self.assertEqual(check["stats"]["max_abs_diff"], 1.0)
        self.assertEqual(list(load_json(str(self.dest / "inputs/0000000000.json"))), ["x"])

    def test_input_only_and_zero_input_model(self):
        identities(self.model, [("x", TensorProto.DOUBLE, [1])])
        save(self.first, "input_0", [1.0], "x")
        self.convert("--model", self.model)
        self.assertFalse((self.dest / "expected").exists())
        self.assertFalse(json.loads((self.dest / "manifest.json").read_text())["has_expected"])
        constants = self.work / "constant"
        init = np.array(3, dtype=np.int64)
        save(constants, "output_0", init)
        port = helper.make_tensor_value_info("answer", TensorProto.INT64, [])
        node = helper.make_node("Constant", [], ["answer"], value=numpy_helper.from_array(init))
        graph = helper.make_graph([node], "constant", [], [port])
        model = constants / "model.onnx"
        onnx.save_model(
            helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
            model,
        )
        output = self.work / "constant-replay"
        self.convert("--model", model, source=constants, dest=output)
        self.assertEqual(self.replay(model, output, "--stream")["matched"], 1)

    def test_late_failure_cleans_staging_and_preserves_source(self):
        identities(self.model, [("x", TensorProto.FLOAT, ["n", 2])])
        sample = np.ones((3, 2), dtype=np.float32)
        for folder in (self.first, self.last):
            save(folder, "input_0", sample, "x")
        saved = save(self.first, "output_0", sample, "x_out")
        original = saved.read_bytes()
        self.assertIn("agree", self.reject("--model", self.model))
        for name, data in [
            ("wrong", sample),
            ("x_out", sample.astype(np.float64)),
            ("x_out", sample.reshape(2, 3)),
            ("x_out", sample[:1]),
            ("x_out", sample[0]),
        ]:
            with self.subTest(name=name, shape=data.shape, dtype=data.dtype):
                save(self.last, "output_0", data, name)
                self.assertIn(self.last.name, self.reject("--model", self.model))
        (self.last / "output_0.pb").write_bytes(b"\x08\x80")
        self.assertIn("output_0.pb", self.reject())
        self.assertEqual(saved.read_bytes(), original)
        save(self.last, "output_0", sample, "x_out")
        self.dest.mkdir()
        self.convert(status=2)
        sentinel = self.dest / "keep"
        sentinel.write_bytes(b"keep")
        self.convert("--model", self.model, status=2)
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual(list(self.dest.iterdir()), [sentinel])

    def test_bad_names_links_and_conflicting_options(self):
        self.reject()
        original = save(self.first, "input_0", [1], "x")
        for name in ("input_00", "input_1", "input_-1", "input_", "input_999999999999"):
            duplicate = save(self.first, name, [2], "x")
            self.reject()
            duplicate.unlink()
        for name in ("test_data_set_02", "test_data_set_3", "test_data_set_a"):
            other = self.root / name
            other.mkdir()
            self.reject()
            other.rmdir()
        for link, target in [
            (self.first / "input_1.pb", original),
            (self.root / "test_data_set_3", self.first),
            (self.work / "alias", self.root),
        ]:
            link.symlink_to(target)
            self.reject(source=link if link.name == "alias" else None)
            link.unlink()
        for args in [
            ("--runner", "0"),
            ("--iteration", "0"),
            ("--overwrite",),
            ("--model",),
            ("--model", self.model, "--model", self.model),
            ("--bogus",),
            (self.first,),
        ]:
            self.reject(*args)
        save(self.root, "input_1", [1], "x")
        self.assertIn("one ONNX test case", self.reject())

    def test_bundled_onnx_cases_as_polygraphy_data(self):
        # ONNX 1.24.0 ships these models with the wheel. No external downloads.
        fixtures = Path(onnx.__file__).parent / "backend/test/data/simple"
        inference = [
            *(f"test_expand_shape_model{i}" for i in range(1, 5)),
            *(f"test_sequence_model{i}" for i in range(1, 9)),
            "test_shrink",
            "test_sign_model",
            "test_single_relu_model",
        ]
        # Their dense feeds are valid, but CPU ORT lacks the preview training op.
        training = ["test_gradient_of_add", "test_gradient_of_add_and_mul"]
        for name in inference + training:
            with self.subTest(model=name):
                root = fixtures / name
                dest = self.work / name
                model = root / "model.onnx"
                self.convert("--model", model, "--polygraphy", source=root, dest=dest)
                cases = json.loads((dest / "manifest.json").read_text())["cases"]
                self.assertGreater(len(cases), 0)
                for case in cases:
                    folder = root / case["case"]
                    row = f"{case['iteration']:010d}.json"
                    feed = load_json(str(dest / "inputs" / row))
                    results = RunResults.load(str(dest / "expected" / row))
                    (reference,) = results["expected"]
                    for role, actual in [("inputs", feed), ("outputs", reference)]:
                        self.assertEqual(len(actual), len(case[role]))
                        for i, file in enumerate(case[role]):
                            proto = onnx.load_tensor(str(folder / file))
                            key = proto.name or list(actual.keys())[i]
                            np.testing.assert_array_equal(
                                actual[key], numpy_helper.to_array(proto), strict=True
                            )
                if name in inference:
                    pair = self.replay(model, dest, "--stream")
                    self.assertEqual(pair["matched"], len(cases))
        strings = sorted(fixtures.glob("test_strnorm_*"))
        self.assertEqual(len(strings), 6)
        for root in strings:
            self.assertIn("string", self.reject("--model", root / "model.onnx", source=root))
