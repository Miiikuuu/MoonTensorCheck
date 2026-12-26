# SPDX-License-Identifier: Apache-2.0
"""Exchange ONNX TensorProto files directly with ONNX and ONNX Runtime."""

import json
import shlex
import tempfile
import unittest
from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from consumer_support import blocks, run_consumer
from onnx import TensorProto, helper, numpy_helper
from test_onnxrt import identities

from cli_support import EXAMPLES, ROOT, invoke


class TensorFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.source = self.work / "input_0.pb"
        self.target = self.work / "output_0.pb"

    def call(self, *args, status=0):
        proc = invoke(*args)
        self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout[:300])
        if status == 2:
            self.assertFalse(proc.stdout)
            self.assertIn("error:", proc.stderr)
        return proc.stdout

    def test_documented_commands_and_packed_consumer(self):
        english, chinese = (
            (ROOT / "docs/TENSORPROTO.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(english), blocks(chinese))
        package, api = blocks(english, "moonbit")
        run_consumer(
            package,
            [api],
            r"""
///|
test "anonymous scalar is given a name" {
  let data = normalize_tensor(b"\x10\x06\x28\x07")
  let scalar = @onnx.load_tensor(data)
  assert_eq(scalar.name, "scores")
  assert_true(scalar.unpack().data == [7.0])
}
""",
        )
        case_dir = self.work / "target/case/test_data_set_0"
        case_dir.mkdir(parents=True)
        identities(case_dir.parent / "model.onnx", [("x", TensorProto.FLOAT, [2])])
        for kind, name in [("input", "x"), ("output", "x_out")]:
            tensor = numpy_helper.from_array(np.array([1.0, 2.0], dtype=np.float32), name)
            (case_dir / f"{kind}_0.pb").write_bytes(tensor.SerializeToString())
        converted, replay, dataset, export, _verification, _upstream = blocks(english, "sh")
        results = []
        for line in "\n".join([converted, replay, dataset, export]).splitlines():
            args = shlex.split(line)
            self.assertEqual(args[:4], ["moon", "run", "cmd/moontensorcheck", "--"])
            resolved = []
            for arg in args[4:]:
                if arg.startswith("examples/"):
                    resolved.append(ROOT / arg)
                elif arg.startswith("target/") or arg.endswith((".pb", ".npz")):
                    resolved.append(self.work / arg)
                else:
                    resolved.append(arg)
            results.append(self.call(*resolved))
        self.assertEqual(len(results), 8)
        self.assertIn("Exported 1 ONNX test case", results[7])
        copy = self.work / "target/restored"
        self.assertEqual(
            (copy / "model.onnx").read_bytes(), (case_dir.parent / "model.onnx").read_bytes()
        )
        for file in case_dir.glob("*.pb"):
            original = onnx.load_tensor(str(file))
            restored = onnx.load_tensor(str(copy / case_dir.name / file.name))
            self.assertEqual(original, restored)
        output = json.loads(results[1])["samples"][0]["tensors"][0]
        self.assertEqual(output["name"], "conv")
        self.assertEqual(output["shape"], [2, 2])
        self.assertIn("Imported 1 ONNX test case", results[5])
        for report in (results[3], results[4], results[6]):
            self.assertTrue(json.loads(report)["passed"])

    def test_typed_and_raw_encodings_all_supported_types(self):
        name = "数据/port:0"
        for dtype in (
            np.bool_,
            np.float16,
            np.float32,
            np.float64,
            ml_dtypes.bfloat16,
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        ):
            if dtype is np.bool_:
                values = [True, False, False, True]
            elif dtype in (np.float16, np.float32, np.float64, ml_dtypes.bfloat16):
                values = [-0.0, 1.25, -2.75, 0.0]
            elif np.issubdtype(dtype, np.unsignedinteger):
                values = [0, 1, min(np.iinfo(dtype).max, 2**52), 17]
            else:
                values = [-1, max(np.iinfo(dtype).min, -(2**52)), 1, 0]
            array = np.array(values, dtype=dtype).reshape(2, 2)
            raw = numpy_helper.from_array(array, name)
            typed = helper.make_tensor(
                name, raw.data_type, array.shape, array.ravel(), raw=False
            )
            for form, proto in (("raw", raw), ("typed", typed)):
                with self.subTest(dtype=dtype, form=form):
                    self.source.write_bytes(proto.SerializeToString())
                    target = self.work / f"{raw.data_type}-{form}.pb"
                    self.call("convert", self.source, target)
                    decoded = onnx.load_tensor(str(target))
                    self.assertEqual(decoded.name, name)
                    self.assertEqual(decoded.data_type, raw.data_type)
                    self.assertEqual(decoded.raw_data, raw.raw_data)
                    np.testing.assert_array_equal(numpy_helper.to_array(decoded), array)
                    onnx.checker.check_tensor(decoded)
                    self.call(self.source, target, "--atol", "0", "--rtol", "0")

    def test_unnamed_shape_and_selection(self):
        for i, values in enumerate([np.array(1.5), np.empty((2, 0), dtype=np.int32)]):
            self.source.write_bytes(numpy_helper.from_array(values).SerializeToString())
            summary = json.loads(self.call("inspect", "data", self.source, "--json"))
            item = summary["samples"][0]["tensors"][0]
            self.assertEqual(item["name"], "array")
            self.assertEqual(item["shape"], list(values.shape))
            output = self.work / f"array-{i}.npz"
            self.call("convert", self.source, output, "--name", "x")
            with np.load(output) as archive:
                self.assertEqual(archive.files, ["x"])
                np.testing.assert_array_equal(archive["x"], values)
        source = EXAMPLES / "layers/fp32.json"
        self.call("convert", source, self.target, status=2)
        self.assertFalse(self.target.exists())
        self.call("convert", source, self.target, "--name", "pool")
        scalar = onnx.load_tensor(str(self.target))
        self.assertEqual(scalar.name, "pool")
        self.assertEqual(list(scalar.dims), [])
        self.call("convert", self.target, self.work / "bad.json", "--name", "typo", status=2)
        before = self.target.read_bytes()
        self.call("convert", source, self.target, "--name", "conv", status=2)
        self.assertEqual(before, self.target.read_bytes())

    def test_live_runtime_and_inspection_without_json_or_numpy_files(self):
        model = self.work / "model.onnx"
        identities(model, [("x", TensorProto.FLOAT, ["batch", 2])])
        values = np.arange(80_000, dtype=np.float32).reshape(-1, 2)
        self.source.write_bytes(numpy_helper.from_array(values, "x").SerializeToString())
        spec = self.work / "metadata.json"
        self.call("data", "metadata", self.source, "-o", spec)
        self.call("data", "check", spec, self.source)
        self.call(
            "run",
            model,
            "--threads",
            "1",
            "--load-inputs",
            self.source,
            "--save-outputs",
            self.target,
            "--validate",
        )
        expected = onnx.load_tensor(str(self.target))
        np.testing.assert_array_equal(numpy_helper.to_array(expected), values)
        self.assertEqual(expected.name, "x_out")
        self.call(self.source, self.target, status=1)
        self.call(self.source, self.target, "--match-output", "x", "x_out")
        report = json.loads(
            self.call(
                "run",
                model,
                model,
                "--threads",
                "1",
                "--load-inputs",
                self.source,
                "--stream",
                "--json",
            )
        )
        self.assertEqual(report["pairs"][0]["matched"], 1)
        stats = json.loads(self.call("inspect", "data", self.target, "--json"))
        self.assertEqual(stats["samples"][0]["tensors"][0]["shape"], list(values.shape))

    def test_malformed_external_and_inexact_values_do_not_create_output(self):
        inline = numpy_helper.from_array(np.array([1], dtype=np.float32), "x")
        external = TensorProto()
        external.CopyFrom(inline)
        onnx.external_data_helper.set_external_data(external, "payload.bin")
        external.ClearField("raw_data")
        (self.work / "payload.bin").write_bytes(inline.raw_data)
        invalid = [
            b"",
            b"\x08\x80",
            b"\x10\x09\x4a\x01\x02",
            inline.SerializeToString()[:-1],
            external.SerializeToString(),
            numpy_helper.from_array(
                np.array([2**63 + 1], dtype=np.uint64), "x"
            ).SerializeToString(),
            helper.make_tensor("words", TensorProto.STRING, [1], ["abc"]).SerializeToString(),
            helper.make_tensor(
                "complex", TensorProto.COMPLEX64, [1], [2 + 3j]
            ).SerializeToString(),
        ]
        for i, raw in enumerate(invalid):
            with self.subTest(case=i):
                self.source.write_bytes(raw)
                self.call("data", "convert", self.source, "-o", self.target, status=2)
                self.assertFalse(self.target.exists())
