# SPDX-License-Identifier: Apache-2.0

"""Check the optional AscendCL path on Linux without a driver or CANN."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import CLI, EXAMPLES, ROOT, invoke


def fake_runtime(directory):
    library = Path(directory) / "test runtime.so"
    subprocess.run(
        [
            "cc",
            "-std=c11",
            "-shared",
            "-fPIC",
            ROOT / "tests/native/fake_ascend.c",
            "-o",
            library,
        ],
        check=True,
    )
    return library


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux AscendCL loader")
class Ascend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.library = fake_runtime(work)

    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            patch.dict(os.environ, MTC_ASCENDCL_LIBRARY=str(self.library), MTC_FAKE_ACL_CASE="")
        )
        self.feeds = self.work / "inputs.json"
        self.feed = {
            "name": "x",
            "shape": [2, 2],
            "dtype": "float32",
            "data": [-1, 0, 2.5, -4],
        }
        self.feeds.write_text(json.dumps({"tensors": [self.feed]}), encoding="utf8")

    def read(self, *args):
        result = invoke(*args, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_runtime_and_model_include_raw_names_and_layout(self):
        info = self.read("inspect", "runtime", "--ascend")
        self.assertEqual(info, {"soc": "TestNPU", "device_count": 2})
        meta = self.work / "metadata.json"
        model = self.read(
            "inspect", "model", "demo.OM", "--device", "1", "--save-input-metadata", meta
        )
        self.assertEqual(model["inputs"][0]["bytes"], 16)
        self.assertEqual(model["inputs"][0]["format"], "ND")
        self.assertEqual([x["name"] for x in model["outputs"]], ["y", "sum"])
        self.assertEqual(model["outputs"][1]["raw_name"], "sum:0:sum")
        self.assertEqual(json.loads(meta.read_text())["inputs"][0]["shape"], [2, 2])
        raw = self.read("inspect", "model", "demo.om", "--ascend-raw-names")
        self.assertEqual(raw["outputs"][0]["name"], "add:0:y")

    def test_per_runner_device_ids_reach_the_selected_context_in_all_modes(self):
        self.enterContext(patch.dict(os.environ, MTC_FAKE_ACL_CASE="binding"))
        models = ("slot1.om", "slot0.om")
        for mode in [[], ["--stream"], ["--sequential-runners"], ["--use-subprocess"]]:
            with self.subTest(mode=mode):
                result = self.read(
                    "run",
                    *models,
                    "--devices",
                    "1",
                    "0",
                    *mode,
                    "--load-inputs",
                    self.feeds,
                    "--atol",
                    "0",
                    "--rtol",
                    "0",
                )
                self.assertEqual(result["pairs"][0]["matched"], 1)
                self.assertTrue(result["passed"])
        # Reversing the IDs must make the stub reject the model at load time.
        bad = invoke("run", *models, "--devices", "0", "1", "--load-inputs", self.feeds)
        self.assertEqual(bad.returncode, 2, bad.stdout)
        self.assertIn("simulated device error", bad.stderr)

    def test_capture_stream_and_isolated_runners_reuse_the_same_feed(self):
        outputs = self.work / "saved.json"
        data = self.read(
            "run",
            "--load-inputs",
            self.feeds,
            "demo.om",
            "--save-outputs",
            outputs,
            "--warm-up",
            "2",
        )
        self.assertEqual(data["runners"][0]["name"], "ascend-0")
        iteration = json.loads(outputs.read_text())["runners"][0]["iterations"][0]
        self.assertEqual(iteration["outputs"]["tensors"][1]["data"], [0.25, 2.75])
        self.assertGreaterEqual(iteration["runtime"], 0)
        for mode in ["--stream", "--use-subprocess", "--sequential-runners"]:
            with self.subTest(mode=mode):
                result = self.read(
                    "run",
                    "a.om",
                    "b.om",
                    mode,
                    "--name",
                    "a",
                    "--name",
                    "b",
                    "--load-inputs",
                    self.feeds,
                    "--load-outputs",
                    outputs,
                    "--pair",
                    "2",
                    "0",
                    "--pair",
                    "2",
                    "1",
                    "--atol",
                    "0",
                    "--rtol",
                    "0",
                )
                self.assertTrue(result["passed"])
                self.assertEqual([p["actual"] for p in result["pairs"]], ["a", "b"])

    def test_dynamic_batch_uses_the_actual_size_of_each_output(self):
        with patch.dict(os.environ, MTC_FAKE_ACL_CASE="batch"):
            model = self.read("inspect", "model", "batch.om")
            self.assertEqual(model["batches"], [1, 2, 4])
            self.assertEqual([x["name"] for x in model["inputs"]], ["x"])
            self.assertEqual(model["inputs"][0]["shape"], [-1, 2])
            self.assertEqual(model["outputs"][0]["bytes"], 32)
            rows = []
            for batch in [1, 2, 4, 1, 2]:
                x = {**self.feed, "shape": [batch, 2], "data": list(range(2 * batch))}
                rows.append({"tensors": [x]})
            self.feeds.write_text(json.dumps({"inputs": rows}), encoding="utf8")
            data = self.read("run", "batch.om", "--load-inputs", self.feeds)
            for row, batch in zip(
                data["runners"][0]["iterations"], [1, 2, 4, 1, 2], strict=True
            ):
                y, sums = row["outputs"]["tensors"]
                self.assertEqual(y["shape"], [batch, 2])
                self.assertEqual(sums["shape"], [batch])
                self.assertEqual(y["data"], [i + 0.125 for i in range(2 * batch)])
                self.assertEqual(sums["data"], [4 * i + 1.25 for i in range(batch)])
            bad = invoke("run", "batch.om", "--input-shapes", "x:[3,2]")
            self.assertEqual(bad.returncode, 2)
            self.assertIn("unsupported OM batch size 3", bad.stderr)

    def test_numerical_regression_does_not_look_like_an_execution_error(self):
        path = self.work / "reference.json"
        self.read("run", "a.om", "--load-inputs", self.feeds, "--save-outputs", path)
        reference = json.loads(path.read_text())
        reference["runners"][0]["iterations"][0]["outputs"]["tensors"][0]["data"][2] += 1
        path.write_text(json.dumps(reference), encoding="utf8")
        result = invoke(
            "run",
            "b.om",
            "--load-inputs",
            self.feeds,
            "--load-outputs",
            path,
            "--pair",
            "1",
            "0",
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        stats = json.loads(result.stdout)["pairs"][0]["iterations"][0]["checks"][0]["stats"]
        self.assertEqual((stats["mismatches"], stats["max_abs_index"]), (1, [1, 0]))

    def test_unsupported_contracts_and_device_errors_never_fall_back_to_cpu(self):
        for scenario, error in [
            ("no-device", "no usable NPU"),
            ("device-mode", "host-mode"),
            ("rank", "rank"),
            ("dynamic", "static OM shape"),
            ("control", "dynamic OM"),
            ("duplicate", "--ascend-raw-names"),
            ("type", "data type"),
            ("blocked", "storage format"),
            ("bad-output", "invalid dynamic OM output size"),
            ("padding", "dense bytes"),
            ("oversize", "byte array limit"),
            ("load", "aclmdlLoadFromFile failed (42)"),
            ("execute", "aclmdlExecute failed (42)"),
        ]:
            with (
                self.subTest(scenario=scenario),
                patch.dict(os.environ, MTC_FAKE_ACL_CASE=scenario),
            ):
                result = invoke("run", "a.om", "--load-inputs", self.feeds)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(error, result.stderr)
        with patch.dict(os.environ, MTC_FAKE_ACL_CASE="duplicate"):
            raw = self.read("inspect", "model", "a.om", "--ascend-raw-names")
            self.assertEqual([x["name"] for x in raw["outputs"]], ["add:0:y", "sum:0:y"])

    def test_option_validation_and_invalid_feed(self):
        for args in [
            ["inspect", "runtime", "--ascend", "--cuda"],
            ["inspect", "model", "a.om", "--provider", "cpu"],
            ["run", "a.om", "--device", "2"],
            ["run", "a.om", "--device", "-1"],
            ["run", "a.om", "--threads", "1"],
            ["run", "a.om", "--onnxrt"],
            ["run", "a.om", "--trt"],
            ["run", "a.om", "--onnx-outputs", "y"],
            ["run", "a.onnx", "--ascend-raw-names"],
        ]:
            with self.subTest(args=args):
                self.assertEqual(invoke(*args).returncode, 2)
        self.feed["shape"] = [4]
        self.feeds.write_text(json.dumps({"tensors": [self.feed]}), encoding="utf8")
        result = invoke("run", "a.om", "--load-inputs", self.feeds)
        self.assertEqual(result.returncode, 2)
        self.assertIn("x", result.stderr)
        with patch.dict(os.environ, MTC_ASCENDCL_LIBRARY="/missing/libascendcl.so"):
            result = invoke("inspect", "runtime", "--ascend")
            self.assertEqual(result.returncode, 2)
            self.assertIn("MTC_ASCENDCL_LIBRARY", result.stderr)
            self.assertEqual(invoke("run", "a.om", "--gen-script", "-").returncode, 0)


class RecordedAscend(unittest.TestCase):
    def test_mnist_910b4_offline(self):
        self.check_recording(
            "910b4", {"ascend-origin": 97, "ascend-fp16": 107}, control_atol="0.05"
        )

    def test_mnist_a3_9382_offline(self):
        self.check_recording(
            "a3-9382",
            {"ascend-origin": 97, "ascend-fp16": 107, "ascend-mixed-bfloat16": 110},
            control_atol="0.5",
        )

    def test_mnist_950pr_offline(self):
        self.check_recording(
            "950pr",
            {"ascend-origin": 101, "ascend-fp16": 110, "ascend-mixed-bfloat16": 110},
            control_atol="0.5",
        )

    def test_two_captures_pair_matching_precision_modes(self):
        source = EXAMPLES / "ascend" / "mnist-a3-9382.json"
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        copy = work / "second.json"
        second = json.loads(source.read_bytes())
        # Change a single BF16 score so pairing a mode with itself cannot pass unnoticed.
        bf16 = second["runners"][3]
        self.assertEqual(bf16["name"], "ascend-mixed-bfloat16")
        bf16["iterations"][0]["outputs"]["tensors"][0]["data"][0] += 1.0
        copy.write_text(json.dumps(second), encoding="utf8")
        pairs = [(1, 5), (2, 6), (3, 7)]
        flags = [arg for i, j in pairs for arg in ("--pair", str(i), str(j))]
        result = invoke(
            "run",
            "--load-outputs",
            source,
            copy,
            *flags,
            "--atol",
            "0",
            "--rtol",
            "0",
            "--json",
        )
        self.assertEqual(result.returncode, 1, result.stderr)
        rows = json.loads(result.stdout)["pairs"]
        self.assertEqual([(r["reference_index"], r["actual_index"]) for r in rows], pairs)
        self.assertEqual([r["matched"] for r in rows], [11, 11, 10])
        self.assertEqual(rows[2]["iterations"][0]["checks"][0]["stats"]["mismatches"], 1)

    def check_recording(self, device, expected, *, control_atol):
        folder = EXAMPLES / "ascend"
        inputs = folder / f"mnist-{device}.json"
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # The loose threshold is a control for rescoring the same saved outputs.
        for limit, status in [("0.0001", 1), (control_atol, 0)]:
            with self.subTest(atol=limit):
                report = work / limit
                run = subprocess.run(
                    [
                        sys.executable,
                        folder / "verify_mnist.py",
                        "--cli",
                        CLI,
                        "--replay",
                        inputs,
                        "--out",
                        report,
                        "--atol",
                        limit,
                    ],
                    env={
                        **os.environ,
                        "MTC_ASCENDCL_LIBRARY": "/missing/ascend.so",
                        "MTC_ONNXRUNTIME_LIBRARY": "/missing/ort.so",
                    },
                    capture_output=True,
                    check=False,
                    timeout=25,
                )
                self.assertEqual(run.returncode, status, run.stderr)
                result = json.loads(run.stdout)
                self.assertEqual(result["passed"], status == 0)
                self.assertTrue(result["finite"])
                self.assertEqual(result["reference"], "ort-cpu")
                self.assertEqual(
                    {name: row["mismatches"] for name, row in result["results"].items()},
                    expected if status else dict.fromkeys(expected, 0),
                )
                for row in result["results"].values():
                    self.assertEqual(row["iterations"], 11)
                    self.assertEqual(row["logits"], 110)
                    self.assertEqual(row["top1_matches"], 11)
                oracle = subprocess.run(
                    [sys.executable, folder / "check_polygraphy.py", inputs, report],
                    capture_output=True,
                    check=True,
                    timeout=25,
                )
                self.assertEqual(json.loads(oracle.stdout), result["results"])


class Atc(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.work / "input with spaces.onnx"
        self.source.write_bytes(b"model")
        self.target = self.work / "out.om"
        self.proc = self.work / "test compiler"
        self.proc.write_text(
            f"#!{sys.executable}\n"
            "import json,os,pathlib,sys\n"
            "mode = os.environ.get('MTC_ATC_TEST', '')\n"
            "path = pathlib.Path('model.om')\n"
            "print('compiling')\n"
            "if mode == 'link': path.symlink_to(sys.argv[2].split('=', 1)[1])\n"
            "elif mode != 'missing': path.write_text(json.dumps(sys.argv[1:]))\n"
            "if mode == 'fail': sys.exit(7)\n",
            encoding="utf8",
        )
        self.proc.chmod(0o700)
        self.enterContext(patch.dict(os.environ, MTC_ATC=str(self.proc), MTC_ATC_TEST=""))
        self.common = ["convert", self.source, "-o", self.target]
        self.soc = ["--soc-version", "Ascend910B4"]

    def test_static_conversion_passes_distinct_arguments_and_never_overwrites(self):
        args = [
            *self.common,
            *self.soc,
            "--convert-to",
            "om",
            "--input-shapes",
            "x:[2,3]",
            "y:0:[1]",
            "--precision-mode-v2",
            "origin",
            "--input-format",
            "ND",
            "--json",
        ]
        result = invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["soc_version"], "Ascend910B4")
        content = self.target.read_bytes()
        self.assertEqual(
            json.loads(content),
            [
                "--framework=5",
                f"--model={self.source}",
                "--soc_version=Ascend910B4",
                "--output=model",
                "--input_shape=x:2,3;y:0:1",
                "--input_format=ND",
                "--precision_mode_v2=origin",
            ],
        )
        self.assertEqual(invoke(*args).returncode, 2)
        self.assertEqual(self.target.read_bytes(), content)
        self.assertFalse(list(self.work.glob(".mtc-atc-*")))

    def test_failure_never_publishes_a_partial_artifact_or_a_link(self):
        for scenario in ["fail", "link", "missing"]:
            with self.subTest(scenario=scenario), patch.dict(os.environ, MTC_ATC_TEST=scenario):
                result = invoke(*self.common, *self.soc)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.target.exists())
                self.assertFalse(list(self.work.glob(".mtc-atc-*")))
                self.assertEqual(self.source.read_bytes(), b"model")

    def test_dynamic_atc_options_require_a_leading_batch_axis_and_discrete_sizes(self):
        base = [*self.common, *self.soc, "--input-shapes"]
        for shape, sizes in [
            ("x:[1,2]", "1,4"),
            ("x:[2,-1]", "1,4"),
            ("x:[-1,2]", "1,1"),
            ("x:[-1,2]", "2,1"),
            ("x:[-1,2]", "1"),
        ]:
            with self.subTest(shape=shape, sizes=sizes):
                result = invoke(*base, shape, "--dynamic-batch-size", sizes)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(self.target.exists())
        result = invoke(*base, "x:[-1,2]", "--dynamic-batch-size", "1,2,4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            json.loads(self.target.read_bytes())[-2:],
            ["--input_shape=x:-1,2", "--dynamic_batch_size=1,2,4"],
        )

    def test_rejects_bad_shapes_soc_and_mixed_target_options(self):
        for flags in [
            [],
            [*self.soc, *self.soc],
            [*self.soc, "--convert-to", "trt"],
            [*self.soc, "--input-shapes", "x:[-1]"],
            [*self.soc, "--input-shapes", "x:[0]"],
            [*self.soc, "--input-shapes", "x;y:[1]"],
            [*self.soc, "--precision-mode-v2", "bad"],
            [*self.soc, "--input-format", "bad"],
        ]:
            with self.subTest(flags=flags):
                self.assertEqual(invoke(*self.common, *flags).returncode, 2)
                self.assertFalse(self.target.exists())
