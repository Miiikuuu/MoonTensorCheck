# SPDX-License-Identifier: Apache-2.0

"""Exercise actual TensorRT calibration, profile selection and cache reuse."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from graph_support import FP, graph, node, port
from onnx import TensorProto as T
from onnx import numpy_helper
from trt_support import EXACT, call, invoke, report, upstream

from cli_support import CLI, EXAMPLES

PROFILE = [
    "--trt-min-shapes",
    "x:[1,64]",
    "--trt-opt-shapes",
    "x:[4,64]",
    "--trt-max-shapes",
    "x:[16,64]",
]
FORCE = ["--layer-precisions", "mm:int8", "--precision-constraints", "obey"]
GENERATE = ["--iterations", "4", "--seed", "7"]


class Int8Calibration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.model = self.root / "model.onnx"
        invoke(sys.executable, EXAMPLES / "trt/calibration.py", self.model)
        self.engine = self.root / "model.engine"
        self.cache = self.root / "calibration.cache"

    def build(self, name, *args, profile=PROFILE):
        engine = self.root / f"{name}.engine"
        cache = self.root / f"{name}.cache"
        result = report(
            "convert",
            self.model,
            "--int8",
            "-o",
            engine,
            *profile,
            "--calibration-cache",
            cache,
            *args,
        )
        return engine, cache, result["calibration"]

    def test_binary_samples_and_cache_through_plugin_worker(self):
        direct, expected, details = self.build("direct", *FORCE, *GENERATE)
        plugin = EXAMPLES / "plugins/qdp/copy_plugin.py"
        args = ["--allow-python", "--python-plugins", plugin]
        worker, actual, info = self.build("worker", *FORCE, *GENERATE, *args)
        self.assertEqual(info, details)
        self.assertEqual(actual.read_bytes(), expected.read_bytes())
        checked = report(
            "run", direct, worker, "--input-shapes", "x:[4,64]", *GENERATE, *EXACT, *args
        )
        self.assertEqual(checked["pairs"][0]["matched"], 4)

    def test_loader_script_reuses_the_calibration_batches_for_isolated_inference(self):
        script = self.root / "calibration samples.py"
        calls = self.root / "calls"
        script.write_text("""
from pathlib import Path
import numpy as np
def calibration():
    with Path(__file__).with_name("calls").open("a") as out:
        print("start", file=out)
    for i in range(4):
        yield {"x": np.random.RandomState(7+i).uniform(size=(4,64)).astype("f")}
""")
        loader = ["--data-loader-script", f"{script}:calibration"]
        _, expected, calibration = self.build("scripted", *FORCE, *loader)
        self.assertEqual(calibration["batches"], 4)
        self.assertEqual(calls.read_text().splitlines(), ["start"])
        feeds = self.root / "exported"
        result = report(
            "run",
            *loader,
            self.model,
            "--trt",
            "--int8",
            *PROFILE,
            *FORCE,
            "--save-engine",
            self.engine,
            "--calibration-cache",
            self.cache,
            "--use-subprocess",
            "--validate",
            "--save-inputs",
            feeds,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 4)
        self.assertEqual(calls.read_text().splitlines(), ["start", "start"])
        self.assertEqual(expected.read_bytes(), self.cache.read_bytes())
        self.assertEqual(len(list(feeds.iterdir())), 4)
        replay = report("run", self.engine, "--load-inputs", feeds, "--validate")
        self.assertEqual(result, replay)

    def test_generate_and_exchange_four_calibrator_types(self):
        for base in (
            "EntropyCalibrator2",
            "MinMaxCalibrator",
            "EntropyCalibrator",
            "LegacyCalibrator",
        ):
            with self.subTest(base=base):
                flags = [*FORCE, "--calibration-base-class", f"IInt8{base}"]
                if base == "LegacyCalibrator":
                    flags.extend(["--quantile", "0.75", "--regression-cutoff", "0.25"])
                reference = self.root / f"ref-{base}.engine"
                oracle = self.root / f"ref-{base}.cache"
                upstream(
                    "convert",
                    self.model,
                    "--convert-to",
                    "trt",
                    "--int8",
                    *PROFILE,
                    "--calibration-cache",
                    oracle,
                    *flags,
                    *GENERATE,
                    "-o",
                    reference,
                )
                plan, cache, data = self.build(base, *flags, *GENERATE)
                self.assertEqual(
                    data, {"batches": 4, "cache_bytes": cache.stat().st_size, "reused": False}
                )
                self.assertEqual(oracle.read_bytes(), cache.read_bytes())
                for target in (plan, reference):
                    info = report("inspect", "model", target, "--show", "layers")
                    layer = next(
                        layer for layer in info["inspector"]["Layers"] if layer["Name"] == "mm"
                    )
                    self.assertIn("Int8", layer["Inputs"][0]["Format/Datatype"])
                before = oracle.stat().st_mtime_ns
                cached = self.root / f"cached-{base}.engine"
                result = report(
                    "convert",
                    self.model,
                    "-o",
                    cached,
                    "--int8",
                    *PROFILE,
                    *flags,
                    "--calibration-cache",
                    oracle,
                )
                self.assertTrue(result["calibration"]["reused"])
                self.assertEqual(result["calibration"]["batches"], 0)
                self.assertEqual(oracle.stat().st_mtime_ns, before)
                compared = report(
                    "run",
                    reference,
                    plan,
                    cached,
                    "--input-shapes",
                    "x:[7,64]",
                    "--iterations",
                    "4",
                    *EXACT,
                )
                self.assertTrue(compared["passed"])
                self.assertEqual([p["matched"] for p in compared["pairs"]], [4, 4])

    def test_representative_data_last_profile_and_debug_build(self):
        folder = self.root / "batches"
        folder.mkdir()
        for i in range(4):
            np.savez(
                folder / f"{i:03}.npz",
                x=np.random.RandomState(7 + i).uniform(size=(4, 64)).astype("f"),
            )
        first = [item.replace("4,64", "2,64") for item in PROFILE]
        plan, cache, data = self.build(
            "loaded", *FORCE, "--calibration-data", folder, profile=first + PROFILE
        )
        self.assertEqual(data["batches"], 4)
        info = report("inspect", "model", plan)
        self.assertEqual([p["x"]["opt"] for p in info["profiles"]], [[2, 64], [4, 64]])
        self.assertEqual(info["profiles"][1]["x"]["max"], [16, 64])
        result = report(
            "run",
            self.model,
            "--trt",
            "--int8",
            *PROFILE,
            *FORCE,
            "--load-inputs",
            folder,
            "--save-engine",
            self.engine,
            "--calibration-cache",
            self.cache,
            "--validate",
        )
        self.assertTrue(result["passed"])
        self.assertEqual(cache.read_bytes(), self.cache.read_bytes())
        params = ["--int8", *PROFILE, *FORCE, "--calibration-cache", cache]
        check = invoke(
            CLI,
            "debug",
            "build",
            self.model,
            *params,
            "--until",
            "1",
            "--json",
            "--check",
            CLI,
            "run",
            self.engine,
            "{model}",
            "--input-shapes",
            "x:[7,64]",
            *EXACT,
            directory=self.root,
        )
        self.assertEqual(json.loads(check.stdout)["passed"], 1)
        before = cache.stat().st_mtime_ns
        poly = self.root / "reused.engine"
        upstream("convert", self.model, "--convert-to", "trt", *params, "-o", poly)
        self.assertEqual(cache.stat().st_mtime_ns, before)
        self.assertTrue(
            report("run", self.engine, poly, "--load-inputs", folder, *EXACT)["passed"]
        )

    def test_shape_tensors_use_profile_values_not_dimensions(self):
        model = onnx.load(self.model)
        model.graph.input[0].CopyFrom(port("data", FP, [256]))
        model.graph.input.append(port("shape", T.INT64, [2]))
        model.graph.node.insert(0, node("Reshape", ["data", "shape"], ["x"], name="reshape"))
        onnx.checker.check_model(model)
        onnx.save(model, self.model)
        profile = ["--trt-opt-shapes", "shape:[4,64]"]
        plan, _, details = self.build("reshape", *FORCE, "--iterations", "2", profile=profile)
        self.assertEqual(details["batches"], 2)
        self.assertTrue(
            report("run", plan, "--values", "shape", "4,64", "--validate")["passed"]
        )
        self.assertIn(
            "optimum shape tensor",
            call(
                "convert",
                self.model,
                "--int8",
                *profile,
                "--values",
                "shape",
                "2,128",
                "-o",
                self.engine,
                status=2,
            ),
        )
        self.assertFalse(self.engine.exists())

    def test_explicit_quantization_has_no_implicit_calibration(self):
        model = graph(
            [
                node("QuantizeLinear", ["x", "scale", "zero"], ["q"], name="quant"),
                node("DequantizeLinear", ["q", "scale", "zero"], ["y"], name="dequant"),
            ],
            [port("x", FP, [8, 64])],
            [port("y", FP, [8, 64])],
            [
                numpy_helper.from_array(np.array(0.02, dtype=np.float32), "scale"),
                numpy_helper.from_array(np.array(0, dtype=np.int8), "zero"),
            ],
        )
        onnx.checker.check_model(model)
        onnx.save(model, self.model)
        args = ["convert", self.model, "--int8", "-o", self.engine]
        self.assertIn("Q/DQ", call(*args, "--calibration-cache", self.cache, status=2))
        self.assertFalse(self.cache.exists())
        self.assertIsNone(report(*args)["calibration"])
        self.assertTrue(
            report("run", self.model, self.engine, "--threads", "1", *EXACT)["passed"]
        )

    def test_reject_bad_cache_and_profile_mismatch_without_writing_plan(self):
        version = report("inspect", "runtime", "--trt")["tensorrt"]
        header = f"TRT-{version}-EntropyCalibration2\n"
        for content in [
            "unrelated",
            header,
            header + "bad\n",
            header + "wrong: 3d2fe678\n",
            header + "x: 3d2fe678\nx: 3d2fe678\n",
            "TRT-999-EntropyCalibration2\nx: 3d2fe678\n",
            f"TRT-{version}-MinMaxCalibration\nx: 3d2fe678\n",
        ]:
            with self.subTest(content=content):
                self.cache.write_text(content)
                error = call(
                    "convert",
                    self.model,
                    "--int8",
                    *PROFILE,
                    "--calibration-cache",
                    self.cache,
                    "-o",
                    self.engine,
                    status=2,
                )
                self.assertIn("calibration", error)
                self.assertFalse(self.engine.exists())
                self.assertEqual(self.cache.read_text(), content)
        batch = self.root / "wrong.npz"
        np.savez(batch, x=np.ones((5, 64), dtype=np.float32))
        error = call(
            "convert",
            self.model,
            "--int8",
            *PROFILE,
            *FORCE,
            "--load-inputs",
            batch,
            "-o",
            self.engine,
            status=2,
        )
        self.assertIn("optimum", error)
        self.assertFalse(self.engine.exists())
