# SPDX-License-Identifier: Apache-2.0

"""Native TensorRT execution and bidirectional Polygraphy integration."""

import json
import os

import numpy as np
import onnx
from graph_support import FP, graph, node, port
from onnx import TensorProto as T
from onnx import numpy_helper
from trt_support import BOUNDS, EXACT, EngineTest, call, report, upstream

from cli_support import EXAMPLES

PLUGIN_WORKER = ["--allow-python", "--python-plugins", EXAMPLES / "plugins/qdp/copy_plugin.py"]


class NativeTensorRT(EngineTest):
    def test_builder_controls_match_a_polygraphy_plan_on_the_same_inputs(self):
        native = self.root / "single-stream.engine"
        oracle = self.root / "upstream.engine"
        options = [
            *BOUNDS,
            "--max-aux-streams",
            "0",
            "--tiling-optimization-level",
            "fast",
            "--disable-compilation-cache",
            "--hardware-compatibility-level",
            "none",
            "--tactic-sources",
            "edge_mask_convolutions",
            "jit_convolutions",
        ]
        built = report("convert", self.model, "-o", native, *options)
        controls = built["controls"]
        self.assertEqual(controls["max_aux_streams"], 0)
        self.assertEqual(controls["tiling_optimization_level"], "FAST")
        self.assertEqual(controls["hardware_compatibility_level"], "NONE")
        self.assertTrue(controls["disable_compilation_cache"])
        self.assertEqual(
            controls["tactic_sources"], ["EDGE_MASK_CONVOLUTIONS", "JIT_CONVOLUTIONS"]
        )
        upstream("convert", self.model, "--convert-to", "trt", "-o", oracle, *options)
        result = report(
            "run",
            native,
            oracle,
            "--input-shapes",
            "x:[4,2]",
            "--iterations",
            "3",
            "--stream",
            *EXACT,
        )
        self.assert_exact(result, 3)

    def test_runtime_network_profiles_and_inspector(self):
        runtime = report("inspect", "runtime", "--trt")
        self.assertTrue(runtime["devices"][0]["name"])
        self.assertGreaterEqual(runtime["tensorrt"], 101100)
        self.assertEqual(self.build["size"], self.engine.stat().st_size)
        self.assertGreater(self.cache.stat().st_size, 0)
        network = report("inspect", "model", self.model, "--trt")
        self.assertIn("relu", [layer["name"] for layer in network["layers"]])
        metadata = self.root / "inputs.json"
        details = self.root / "layers.json"
        info = report(
            "inspect",
            "model",
            self.engine,
            "--show",
            "layers",
            "--save-input-metadata",
            metadata,
            "--save-layer-info",
            details,
        )
        self.assertEqual(info["inputs"][0]["shape"], [-1, 2])
        reader = info["deserialization"]
        self.assertEqual(reader["mode"], "stream")
        self.assertEqual(reader["size"], self.engine.stat().st_size)
        self.assertGreater(reader["host_bytes"] + reader["device_bytes"], 0)
        self.assertLessEqual(reader["staging_bytes"], 1 << 20)
        self.assertGreaterEqual(reader["seeks"], 0)
        self.assertEqual(info["outputs"][1]["name"], "sum")
        self.assertEqual(info["profiles"][0]["x"]["opt"], [4, 2])
        self.assertEqual(json.loads(metadata.read_text())["inputs"][0]["max_shape"], [64, 2])
        self.assertEqual(json.loads(details.read_text()), info["inspector"])
        self.assertEqual(len(info["inspector"]["Layers"]), info["num_layers"])
        self.assertGreater(info["num_layers"], 0)

    def test_engine_file_rejects_empty_missing_fifo_and_truncated_inputs(self):
        path = self.root / "invalid.engine"
        self.assertIn("cannot open", call("inspect", "model", path, "--trt", status=2))
        os.mkfifo(path)
        self.assertIn("regular engine file", call("inspect", "model", path, "--trt", status=2))
        path.unlink()
        path.touch()
        self.assertIn("non-empty", call("inspect", "model", path, "--trt", status=2))
        with self.engine.open("rb") as stream:
            path.write_bytes(stream.read(32))
        self.assertIn("deserialize", call("inspect", "model", path, "--trt", status=2))

    def test_streamed_weights_across_multiple_windows_and_odd_tail(self):
        path = self.root / "wide.onnx"
        plan = self.root / "wide.engine"
        count = (1 << 19) + 1
        shape = [1, count]
        values = np.random.default_rng(11).random(shape, dtype=np.float32)
        model = graph(
            [node("Add", ["x", "bias"], ["y"], name="wide_bias")],
            [port("x", FP, shape)],
            [port("y", FP, shape)],
            [numpy_helper.from_array(values, name="bias")],
        )
        onnx.save(
            model, path, save_as_external_data=True, location="weights.dat", size_threshold=0
        )
        call("convert", path, "-o", plan, "--builder-optimization-level", "0")
        self.assertGreater(plan.stat().st_size, 2 << 20)
        reader = report("inspect", "model", plan)["deserialization"]
        self.assertGreaterEqual(reader["host_bytes"] + reader["device_bytes"], values.nbytes)
        self.assertLessEqual(reader["staging_bytes"], 1 << 20)
        result = report(
            "run", path, plan, "--threads", "1", "--stream", "--iterations", "2", *EXACT
        )
        self.assert_exact(result, 2)
        for iteration in result["pairs"][0]["iterations"]:
            self.assertEqual(iteration["checks"][0]["stats"]["count"], count)

    def test_polygraphy_loads_our_plan_and_we_read_its_plan_and_results(self):
        inputs = self.root / "inputs.json"
        outputs = self.root / "results.json"
        oracle = self.root / "reference.engine"
        upstream(
            "run",
            self.engine,
            "--trt",
            "--input-shapes",
            "x:[16,2]",
            "--iterations",
            "3",
            "--save-inputs",
            inputs,
            "--save-outputs",
            outputs,
        )
        replay = ["--load-inputs", inputs, "--load-outputs", outputs, *EXACT]
        self.assert_exact(report("run", self.engine, *replay), 3)
        upstream("convert", self.model, "--convert-to", "trt", "-o", oracle, *BOUNDS)
        self.assert_exact(report("run", oracle, *replay, "--stream"), 3)
        self.assert_exact(
            report("run", self.engine, oracle, "--load-inputs", inputs, *EXACT), 3
        )

    def test_run_compare_and_detect_an_actual_bias(self):
        output = self.root / "combined.engine"
        result = report(
            "run",
            self.model,
            "--onnxrt",
            "--trt",
            "--save-engine",
            output,
            "--load-timing-cache",
            self.cache,
            "--shape",
            "x",
            "8,2",
            "--iterations",
            "4",
            "--warm-up",
            "2",
            "--threads",
            "1",
            *EXACT,
        )
        self.assert_exact(result, 4)
        self.assertTrue(output.is_file())
        result = report(
            "run",
            self.changed,
            output,
            "--stream",
            "--threads",
            "1",
            "--shape",
            "x",
            "8,2",
            "--iterations",
            "3",
            *EXACT,
            status=1,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["first_failure"], "y")
        self.assertEqual(result["pairs"][0]["mismatched"], 3)

    def test_shared_criteria_on_live_tensor_rt_and_onnx_outputs(self):
        scores = self.root / "multi.json"
        flags = ["--compare", "distance_metrics", "--cosine-similarity-threshold", "-1"]
        live = report(
            "run",
            self.changed,
            self.engine,
            "--stream",
            "--threads",
            "1",
            "--shape",
            "x",
            "8,2",
            "--iterations",
            "3",
            *flags,
            "--l2-threshold",
            "0",
            "--save-accuracy-results",
            scores,
            status=1,
        )
        self.assertEqual(live["criteria"], ["l2", "cosine_similarity"])
        l2, cosine = live["comparisons"]
        self.assertEqual(l2["first_failure"], "y")
        self.assertEqual([r["pairs"][0]["matched"] for r in (l2, cosine)], [0, 3])
        revised = report("check", "accuracy", scores, *flags, "--l2-threshold", "10")
        self.assertTrue(revised["passed"])
        for report_before, report_after in zip(
            live["comparisons"], revised["comparisons"], strict=True
        ):
            before = report_before["pairs"][0]["iterations"]
            after = report_after["pairs"][0]["iterations"]
            for a, b in zip(before, after, strict=True):
                self.assertEqual(
                    [c["metric"]["value"] for c in a["checks"]],
                    [c["metric"]["value"] for c in b["checks"]],
                )

    def test_multiple_profiles_bounds_and_timing_cache(self):
        engine = self.root / "multi.plan"
        cache = self.root / "new.cache"
        report(
            "convert",
            self.model,
            "-o",
            engine,
            "--trt-min-shapes",
            "x:[1,2]",
            "--trt-opt-shapes",
            "x:[4,2]",
            "--trt-max-shapes",
            "x:[8,2]",
            "--trt-min-shapes",
            "x:[16,2]",
            "--trt-opt-shapes",
            "x:[24,2]",
            "--trt-max-shapes",
            "x:[64,2]",
            "--load-timing-cache",
            self.cache,
            "--save-timing-cache",
            cache,
        )
        self.assertGreater(cache.stat().st_size, 0)
        info = report("inspect", "model", engine, "--profile", "1")
        self.assertEqual(info["num_profiles"], 2)
        self.assertEqual(info["inputs"][0]["min_shape"], [16, 2])
        self.assertLessEqual(info["activation_memory"]["profile_bytes"], info["device_memory"])
        for profile, size in [(0, 1), (0, 8), (1, 16), (1, 32), (1, 64)]:
            with self.subTest(profile=profile, size=size):
                result = report(
                    "run",
                    self.model,
                    engine,
                    "--threads",
                    "1",
                    "--shape",
                    "x",
                    f"{size},2",
                    "--optimization-profile",
                    str(profile),
                    "--allocation-strategy",
                    "profile" if size in (8, 16, 64) else "runtime",
                    "--iterations",
                    "2",
                    *EXACT,
                )
                self.assert_exact(result, 2)
        self.assertIn("dimension", call("run", engine, "--shape", "x", "32,2", status=2))
        self.assertIn("profile", call("run", engine, "--profile", "2", status=2))

    def test_execution_shape_and_data_dependent_empty_output(self):
        model = self.root / "nonzero.onnx"
        onnx.save(
            graph(
                [node("NonZero", ["x"], ["y"], name="positions")],
                [port("x", FP, [2, 3])],
                [port("y", T.INT64, [2, "n"])],
            ),
            model,
        )
        engine = self.root / "nonzero.engine"
        call("convert", model, "-o", engine)
        feeds = self.root / "inputs.json"
        samples = [[0, 3, 0, 2, 0, 1], [0] * 6, [1] * 6, [1, 0, 1, 0, 0, 0]]
        feeds.write_text(
            json.dumps(
                {
                    "inputs": [
                        {
                            "tensors": [
                                {
                                    "name": "x",
                                    "dtype": "float32",
                                    "shape": [2, 3],
                                    "data": sample,
                                }
                            ]
                        }
                        for sample in samples
                    ]
                }
            )
        )
        for mode in ([], PLUGIN_WORKER):
            with self.subTest(worker=bool(mode)):
                result = report(
                    "run",
                    model,
                    engine,
                    "--load-inputs",
                    feeds,
                    "--allocation-strategy",
                    "runtime",
                    "--threads",
                    "1",
                    *EXACT,
                    *mode,
                )
                self.assert_exact(result, 4)
                iterations = result["pairs"][0]["iterations"]
                self.assertEqual(
                    [row["checks"][0]["actual"]["shape"] for row in iterations],
                    [[2, 3], [2, 0], [2, 6], [2, 2]],
                )

    def test_shape_tensor_input(self):
        model = self.root / "reshape.onnx"
        onnx.save(
            graph(
                [node("Reshape", ["x", "shape"], ["y"], name="reshape")],
                [port("x", FP, [6]), port("shape", T.INT64, [2])],
                [port("y", FP, ["rows", "cols"])],
            ),
            model,
        )
        engine = self.root / "reshape.engine"
        call(
            "convert",
            model,
            "-o",
            engine,
            "--trt-min-shapes",
            "shape:[1,1]",
            "--trt-opt-shapes",
            "shape:[2,3]",
            "--trt-max-shapes",
            "shape:[6,6]",
        )
        for mode in ([], PLUGIN_WORKER):
            with self.subTest(worker=bool(mode)):
                result = report(
                    "run",
                    model,
                    engine,
                    "--values",
                    "shape",
                    "3,2",
                    "--allocation-strategy",
                    "runtime",
                    "--threads",
                    "1",
                    *EXACT,
                    *mode,
                )
                self.assert_exact(result, 1)
                self.assertEqual(
                    result["pairs"][0]["iterations"][0]["checks"][0]["actual"]["shape"], [3, 2]
                )

    def test_capability_and_rejected_network(self):
        self.assertTrue(report("inspect", "capability", self.model)["supported"])
        bad = self.root / "bad.onnx"
        out = self.root / "bad.engine"
        onnx.save(
            graph(
                [node("NoSuchMtcOp", ["x"], ["y"], name="bad")],
                [port("x", FP, [2, 3])],
                [port("y", FP, [2, 3])],
            ),
            bad,
        )
        diag = report("inspect", "capability", bad, status=1)
        self.assertFalse(diag["supported"])
        self.assertEqual(diag["errors"][0]["op"], "NoSuchMtcOp")
        self.assertIn("parser", call("convert", bad, "-o", out, status=2))
        self.assertFalse(out.exists())

    def test_failures_preserve_artifacts(self):
        out = self.root / "saved.engine"
        for args in [
            ["--trt-opt-shapes", "z:[2,2]"],
            ["--trt-opt-shapes", "x:[4,3]"],
            ["--load-timing-cache", self.root / "missing"],
            ["--plugins", self.root / "missing.so"],
            ["--device", "256"],
        ]:
            with self.subTest(args=args):
                call("convert", self.model, "-o", out, *args, status=2)
                self.assertFalse(out.exists())
        out.write_bytes(b"keep")
        call("convert", self.model, "-o", out, status=2)
        self.assertEqual(out.read_bytes(), b"keep")

    def test_record_and_replay_builder_choices_in_both_directions(self):
        choices = self.root / "choices.json"
        oracle = self.root / "oracle.json"
        copy = self.root / "copy.json"
        fixed = ["--input-shapes", "x:[4,2]"]
        call(
            "convert",
            self.model,
            "-o",
            self.root / "one.engine",
            *fixed,
            "--save-tactics",
            choices,
        )
        loaded = report("inspect", "tactics", choices)
        self.assertGreater(len(loaded["replay"]), 0)
        upstream("inspect", "tactics", choices)
        upstream(
            "convert",
            self.model,
            "--convert-to",
            "trt",
            "-o",
            self.root / "two.engine",
            *fixed,
            "--save-tactics",
            oracle,
            "--profiling-verbosity",
            "detailed",
        )
        call(
            "convert",
            self.model,
            "-o",
            self.root / "three.engine",
            *fixed,
            "--load-tactics",
            oracle,
            "--save-tactics",
            copy,
        )
        self.assertEqual(json.loads(oracle.read_text()), json.loads(copy.read_text()))
        self.assertEqual(
            report("inspect", "diff-tactics", "--good", oracle, "--bad", copy)["candidates"], {}
        )
        corrupt = self.root / "unavailable.json"
        key = next(iter(loaded["replay"]))
        loaded["replay"][key]["tactic"] = 2**63 - 1
        corrupt.write_text(json.dumps(loaded))
        target = self.root / "never.engine"
        self.assertIn(
            "tactic",
            call(
                "convert", self.model, "-o", target, *fixed, "--load-tactics", corrupt, status=2
            ),
        )
        self.assertFalse(target.exists())

    def test_chunked_transfers_tail_and_prior_iteration_ownership(self):
        # Two values past the first MiB. Different feeds expose stale writes
        # and aliases between consecutive outputs.
        for count in (131073, 262144):
            with self.subTest(rows=count):
                result = report(
                    "run",
                    self.model,
                    "--onnxrt",
                    "--trt",
                    "--threads",
                    "1",
                    "--input-shapes",
                    f"x:[{count},2]",
                    "--iterations",
                    "3",
                    "--range",
                    "-2",
                    "2",
                    *EXACT,
                )
                self.assert_exact(result, 3)
                for iteration in result["pairs"][0]["iterations"]:
                    self.assertEqual(iteration["checks"][0]["stats"]["count"], 2 * count)
