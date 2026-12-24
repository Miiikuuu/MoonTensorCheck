# SPDX-License-Identifier: Apache-2.0
"""Opt-in real TensorRT-RTX device checks. Run separately from CPU builds."""

import unittest

import numpy as np
from polygraphy.backend.trt import EngineFromBytes, TrtRunner
from polygraphy.comparator import RunResults
from polygraphy.logger import G_LOGGER
from rtx_support import BOUNDS, EXACT, RtxCase, invoke, report, upstream
from test_walkthrough import walkthrough

from cli_support import CLI


class GpuWalkthrough(unittest.TestCase):
    def test_walkthrough(self):
        walkthrough(self, device=True)


class Device(RtxCase):
    def setUp(self):
        super().setUp()
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        built = report("convert", self.model, "-o", self.engine, "--use-gpu", *BOUNDS)
        self.assertEqual(built["targets"], ["CURRENT"])

    def exact(self, result, count):
        self.assertTrue(result["passed"])
        (pair,) = result["pairs"]
        self.assertEqual(pair["matched"], count)
        self.assertEqual(pair["mismatched"], 0)
        self.assertEqual(pair["total"], count)

    def test_cross_loading_both_engine_directions(self):
        poly = self.root / "polygraphy.rtx"
        poly.write_bytes(upstream(self.model, use_gpu=True))
        feed_dir = self.root / "feeds"
        feed_dir.mkdir()
        outputs = []
        with TrtRunner(EngineFromBytes(self.engine.read_bytes())) as runner:
            for index, rows in enumerate([1, 8, 4, 3]):
                x = (np.arange(rows * 2, dtype=np.float32) - 4).reshape(rows, 2)
                np.savez(feed_dir / f"{index}.npz", x=x)
                result = runner.infer({"x": x})
                expected = np.maximum(0, x)
                np.testing.assert_array_equal(result["y"], expected)
                np.testing.assert_array_equal(result["sum"], expected.sum(axis=1))
                outputs.append({key: np.array(arr, copy=True) for key, arr in result.items()})
        runs = RunResults()
        runs.add(outputs, runner_name="upstream")
        golden = self.root / "golden.json"
        runs.save(str(golden))
        for engine, mode in [(self.engine, []), (poly, ["--stream"])]:
            with self.subTest(engine=engine):
                self.exact(
                    report(
                        "run",
                        engine,
                        "--load-inputs",
                        feed_dir,
                        "--load-outputs",
                        golden,
                        *EXACT,
                        *mode,
                    ),
                    len(outputs),
                )

    def test_network_run_cached_streaming_and_regression(self):
        saved = self.root / "saved.rtx"
        data = ("--iterations", "3", "--input-shapes", "x:[4,2]", "--range", "-2", "2", *EXACT)
        self.exact(
            report("run", self.model, "--onnxrt", "--rtx", "--save-engine", saved, *data), 3
        )
        self.assertTrue(saved.stat().st_size)
        self.exact(report("run", self.model, "--onnxrt", "--rtx", "--stream", *data), 3)
        self.exact(report("run", self.model, self.engine, *data), 3)
        different = report("run", self.changed, saved, *data, status=1)
        (pair,) = different["pairs"]
        self.assertEqual(pair["mismatched"], 3)
        self.assertEqual(pair["iterations"][0]["first_failure"], "y")

    def test_inspection_profiles_cache_and_replay(self):
        layers = self.root / "layers.json"
        info = report("inspect", "model", self.engine, "--save-layer-info", layers)
        self.assertEqual(info["kind"], "engine")
        self.assertEqual(info["profile"], 0)
        self.assertEqual(info["inputs"][0]["min_shape"], [1, 2])
        self.assertEqual(info["inputs"][0]["max_shape"], [8, 2])
        self.assertTrue(layers.stat().st_size)
        cache = self.root / "jit.cache"
        args = (
            "run",
            self.model,
            self.engine,
            "--input-shapes",
            "x:[3,2]",
            "--iterations",
            "2",
            *EXACT,
        )
        self.exact(
            report(*args, "--rtx-specialization", "eager", "--save-runtime-cache", cache), 2
        )
        self.assertGreater(cache.stat().st_size, 0)
        original = cache.read_bytes()
        self.exact(report(*args, "--load-runtime-cache", cache), 2)
        invoke(CLI, *args, "--save-runtime-cache", cache, status=2)
        self.assertEqual(original, cache.read_bytes())
        corrupt = self.root / "bad.cache"
        corrupt.write_bytes(b"broken")
        invoke(CLI, *args, "--load-runtime-cache", corrupt, status=2)

    def test_profile_selection_rejects_out_of_bounds(self):
        plan = self.root / "profiles.rtx"
        report(
            "convert",
            self.model,
            "-o",
            plan,
            *BOUNDS,
            "--trt-min-shapes",
            "x:[9,2]",
            "--trt-opt-shapes",
            "x:[10,2]",
            "--trt-max-shapes",
            "x:[16,2]",
        )
        options = ("run", self.model, plan, "--input-shapes", "x:[12,2]", *EXACT)
        self.exact(report(*options, "--optimization-profile", "1"), 1)
        invoke(CLI, *options, "--optimization-profile", "0", status=2)
        invoke(CLI, *options, "--optimization-profile", "2", status=2)
        inspect = report("inspect", "model", plan, "--optimization-profile", "1")
        self.assertEqual(inspect["num_profiles"], 2)
        self.assertEqual(inspect["inputs"][0]["min_shape"], [9, 2])


if __name__ == "__main__":
    unittest.main()
