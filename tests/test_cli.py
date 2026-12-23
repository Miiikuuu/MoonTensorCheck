"""Black-box checks against the compiled MoonBit executable and NVIDIA Polygraphy."""

import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import IterationResult, SimpleCompareFunc
from polygraphy.logger import G_LOGGER

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
CLI = ROOT / "_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"


def invoke(*args):
    return subprocess.run(
        [CLI, *args], capture_output=True, encoding="utf8", timeout=15, check=False
    )


def read_tensors(path):
    return {
        t["name"]: np.asarray(t["data"], dtype=np.float64).reshape(t["shape"])
        for t in json.loads(path.read_text(encoding="utf8"))["tensors"]
    }


def oracle(compare, name, actual, reference):
    # Polygraphy uses its second argument as the relative-error denominator.
    with G_LOGGER.verbosity(G_LOGGER.CRITICAL), np.errstate(all="ignore"):
        return compare(
            IterationResult({name: actual}, runner_name="actual"),
            IterationResult({name: reference}, runner_name="reference"),
        )[name]


class TensorCLI(unittest.TestCase):
    def check_pair(self, reference, actual, *, atol=1e-5, rtol=1e-5, equal_inf=False):
        args = [reference, actual, "--json", "--atol", str(atol), "--rtol", str(rtol)]
        if equal_inf:
            args.append("--equal-inf")
        result = invoke(*args)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, 0 if report["passed"] else 1)
        self.assertEqual((report["atol"], report["rtol"]), (atol, rtol))
        self.assertEqual(report["equal_inf"], equal_inf)
        expected, observed = read_tensors(reference), read_tensors(actual)
        names = list(expected) + [name for name in observed if name not in expected]
        self.assertEqual([c["name"] for c in report["checks"]], names)
        compare = SimpleCompareFunc(
            check_shapes=True, atol=atol, rtol=rtol, check_error_stat="elemwise",
            infinities_compare_equal=equal_inf,
        )
        for check in report["checks"]:
            name = check["name"]
            with self.subTest(name=name):
                if name not in expected or name not in observed:
                    # Strict name matching is a MoonTensorCheck contract.
                    status = "missing" if name in expected else "unexpected"
                    self.assertEqual(check["status"], status)
                    self.assertNotIn("stats", check)
                    continue
                a, b = observed[name], expected[name]
                verdict = oracle(compare, name, a, b)
                if a.shape != b.shape:
                    self.assertFalse(verdict)
                    self.assertEqual(check["status"], "shape_mismatch")
                    self.assertNotIn("stats", check)
                    continue
                self.assertEqual(check["status"], "pass" if verdict else "mismatch")
                stats = check["stats"]
                self.assertEqual(stats["count"], a.size)
                # SimpleCompareFunc returns a verdict, not a mismatch mask.
                # Ask it about each pair independently to check counts and positions.
                failed = [
                    i for i, (x, y) in enumerate(zip(a.flat, b.flat))
                    if not oracle(compare, name, np.array([x]), np.array([y]))
                ]
                self.assertEqual(stats["mismatches"], len(failed))
                self.assertEqual(stats["mismatch_ratio"], len(failed) / a.size)
                self.assertEqual(
                    [s["index"] for s in stats["samples"]],
                    [list(np.unravel_index(i, a.shape)) for i in failed[:10]],
                )
                for key, value in [("max_abs_diff", verdict.max_absdiff),
                                   ("max_rel_diff", verdict.max_reldiff)]:
                    if not math.isnan(value):
                        self.assertTrue(math.isclose(float(stats[key]), value, rel_tol=1e-12))
        failures = [c["name"] for c in report["checks"] if c["status"] != "pass"]
        self.assertEqual(report["passed"], not failures)
        self.assertEqual(report.get("first_failure"), failures[0] if failures else None)
        return report

    def test_matmul(self):
        base = EXAMPLES / "matmul"
        ref, actual = base / "reference.json", base / "actual.json"
        report = self.check_pair(ref, actual, atol=0.001, rtol=0)
        stats = report["checks"][0]["stats"]
        self.assertEqual(stats["mismatches"], 1)
        self.assertEqual(stats["max_abs_index"], [1, 2])
        self.assertAlmostEqual(stats["max_abs_diff"], 0.004)
        text = invoke(ref, actual, "--atol", "0.001", "--rtol", "0")
        self.assertEqual(text.returncode, 1)
        self.assertIn("[1,2] reference=1 actual=1.004", text.stdout)

    def test_layers(self):
        base = EXAMPLES / "layers"
        report = self.check_pair(base / "fp32.json", base / "fp16.json", atol=0.001, rtol=0)
        self.assertEqual(report["first_failure"], "conv")
        stats = report["checks"][1]["stats"]
        self.assertEqual(stats["mismatch_ratio"], 0.25)
        self.assertEqual(stats["max_abs_index"], [0, 0])

    def test_regression(self):
        base = EXAMPLES / "regression"
        ref = base / "reference.json"
        self.assertTrue(self.check_pair(ref, base / "pass.json")["passed"])
        report = self.check_pair(ref, base / "fail.json")
        self.assertEqual(
            [c["status"] for c in report["checks"]],
            ["shape_mismatch", "mismatch", "missing", "unexpected"],
        )
        default = invoke(ref, base / "pass.json", "--json")
        self.assertEqual(default.returncode, 0)
        self.assertEqual(json.loads(default.stdout)["atol"], 1e-5)

    def check_vectors(self, expected, observed, **options):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("reference.json", "actual.json")]
            for path, values in zip(paths, [expected, observed]):
                tensor = dict(name="x", shape=[len(values)], dtype="float64", data=values)
                path.write_text(json.dumps({"tensors": [tensor]}, allow_nan=False), encoding="utf8")
            return self.check_pair(*paths, **options)["checks"][0]["stats"]

    def test_tolerance_boundaries_and_random_values(self):
        self.check_vectors([0, 0, 1, -8, 7, 8], [0, 2**-53, 1.2, -9, 8, 7],
                           atol=0.125, rtol=0.125)
        self.check_vectors([0, 0, 1e-300], [2**-52, 2**-51, 3e-300], atol=0, rtol=1)
        rng = np.random.default_rng(42)
        for scale in [1e-5, 1.0, 1e4]:
            a = scale * rng.normal(size=48)
            b = a + rng.normal(size=a.size) * (abs(a) * 1e-3 + 1e-6)
            self.check_vectors(a.tolist(), b.tolist(), atol=1e-6, rtol=1e-3)

    def test_nonfinite(self):
        for equal_inf in [True, False]:
            stats = self.check_vectors(
                ["NaN", "Inf", "-Inf", "Inf", 1, 3],
                ["NaN", "Inf", "-Inf", "-Inf", "Inf", 3],
                equal_inf=equal_inf,
            )
            self.assertEqual(stats["mismatches"], 3 if equal_inf else 5)
            self.assertEqual((stats["nan_pairs"], stats["inf_pairs"]), (1, 4))
            self.assertEqual(stats["samples"][0]["actual"], "NaN")

    def test_invalid_cli_and_input(self):
        path = EXAMPLES / "matmul/reference.json"
        for args in [
            [], [path], [path, path, "--unknown"], [path, path, "--rtol"],
            [path, path, "--rtol", "NaN"], [path, path, "--atol", "-1"],
            [path, path, "--atol", "1e999"], [path, path, "--atol", "bad"],
            [path, ROOT / "README.md"], [path, ROOT / "no-such-file.json"],
        ]:
            with self.subTest(args=args):
                result = invoke(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertIn("error:", result.stderr)
        self.assertEqual(invoke("--help").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
