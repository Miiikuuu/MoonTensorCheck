# SPDX-License-Identifier: Apache-2.0

"""Check scalar scores and inclusive threshold decisions against Polygraphy."""

import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
from polygraphy.comparator import (
    CosineSimilarityCompareFunc,
    IterationResult,
    L2CompareFunc,
    PsnrCompareFunc,
    SnrCompareFunc,
)
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

METRICS = {
    "l2": (L2CompareFunc, "l2_norm", 1e-5),
    "cosine": (CosineSimilarityCompareFunc, "cosine_similarity", 0.997),
    "psnr": (PsnrCompareFunc, "psnr", 30.0),
    "snr": (SnrCompareFunc, "snr", 20.0),
}


def tensor(name, values):
    values = np.asarray(values, dtype=np.float64)

    def encode(x):
        if np.isnan(x):
            return "NaN"
        if np.isinf(x):
            return "Inf" if x > 0 else "-Inf"
        return float(x)

    return {
        "name": name,
        "dtype": "float64",
        "shape": list(values.shape),
        "data": [encode(x) for x in values.flat],
    }


class MetricParity(unittest.TestCase):
    def test_scores(self):
        rng = np.random.default_rng(166)
        pairs = [
            ([], []),
            (3.0, 4.0),
            ([0.0], [0.0]),
            ([-2, -4], [-2, -4.5]),
            ([0, 0], [3, 4]),
            ([1, 2], [-1, -2]),
            ([1, 0], [0, 1]),
            ([0, 2], [1, 1]),
            ([1, np.inf], [0, np.inf]),
            ([np.inf], [0]),
            ([0], [np.nan]),
            ([np.nan], [1]),
            ([-np.inf], [1]),
            ([1.0e200], [0.0]),
            ([0.0], [1.0e-200]),
            ([[0, 1], [2, 3]], [[0, 0.99], [2.1, 3.01]]),
        ]
        for n in (7, 8, 9, 127, 128, 129, 8191, 8192, 8193, 16387):
            x = rng.normal(size=n)
            pairs.append((x, x + rng.normal(scale=0.01, size=n)))
        names = [f"output_{i}" for i in range(len(pairs))]
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, f"{i}.json") for i in range(2)]
            for side, path in enumerate(paths):
                tensors = [tensor(names[i], pair[side]) for i, pair in enumerate(pairs)]
                path.write_text(
                    json.dumps({"tensors": tensors}, allow_nan=False), encoding="utf8"
                )

            for mode, (comparator, field, default) in METRICS.items():
                result = invoke(
                    *paths, "--metric", mode, "--threshold-for", names[4], "0", "--json"
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                checks = json.loads(result.stdout, parse_constant=self.fail)["checks"]
                self.assertEqual([c["name"] for c in checks], names)
                for i, (x, y) in enumerate(pairs):
                    with (
                        self.subTest(mode=mode, i=i),
                        G_LOGGER.verbosity(G_LOGGER.CRITICAL),
                        np.errstate(all="ignore"),
                        warnings.catch_warnings(),
                    ):
                        warnings.simplefilter("ignore", RuntimeWarning)
                        # Scalar metrics take reference first. This order matters for dB.
                        compare = comparator({names[4]: 0} if i == 4 else None)
                        expected = compare(
                            IterationResult({names[i]: np.asarray(x, dtype=np.float64)}),
                            IterationResult({names[i]: np.asarray(y, dtype=np.float64)}),
                        )[names[i]]
                        self.assertNotIn("stats", checks[i])
                        score = checks[i]["metric"]
                        self.assertEqual(score["metric"], mode)
                        self.assertEqual(score["threshold"], 0 if i == 4 else default)
                        self.assertIs(score["passed"], bool(expected))
                        self.assertEqual(
                            checks[i]["status"], "pass" if expected else "mismatch"
                        )
                        observed = float(score["value"])
                        target = float(getattr(expected, field))
                        self.assertTrue(
                            (math.isnan(observed) and math.isnan(target))
                            or math.isclose(observed, target, rel_tol=2e-14, abs_tol=1e-14),
                            (observed, target),
                        )

    def test_thresholds_and_errors(self):
        paths = (EXAMPLES / "layers" / "fp32.json", EXAMPLES / "layers" / "fp16.json")
        result = invoke(
            *paths, "--metric", "l2", "--threshold", "0.006", "--threshold-for", "conv", "0.005"
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn('FAIL first_failure="conv"', result.stdout)
        self.assertIn("maximum=0.005", result.stdout)
        for args in (
            ["--metric", "invalid"],
            ["--metric", "l2", "--threshold", "-1"],
            ["--metric", "cosine", "--threshold", "1.1"],
            ["--metric", "cosine", "--threshold-for", "conv", "-1.1"],
            ["--metric", "snr", "--threshold", "inf"],
            ["--metric", "psnr", "--threshold-for", "typo", "1"],
            [
                "--metric",
                "psnr",
                "--threshold-for",
                "conv",
                "1",
                "--threshold-for",
                "conv",
                "1",
            ],
            ["--threshold", "0.01"],
            ["--metric", "snr", "--atol", "0"],
            ["--metric", "l2", "--check-error-stat", "elemwise"],
            ["--metric", "l2", "--equal-inf"],
            ["--metric", "l2", "--metric", "psnr"],
            ["--metric", "psnr", "--threshold", "5", "--threshold", "5"],
        ):
            with self.subTest(args=args):
                self.assertEqual(invoke(*paths, *args).returncode, 2)
        self.assertEqual(invoke("--validate", paths[0], "--metric", "snr").returncode, 2)
        self.assertEqual(invoke(*paths, "--metric", "psnr", "--threshold", "-15").returncode, 0)


if __name__ == "__main__":
    unittest.main()
