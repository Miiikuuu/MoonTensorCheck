# SPDX-License-Identifier: Apache-2.0

"""Cross-check numeric behavior against the pinned NVIDIA Polygraphy release."""

import json
import math
import tempfile
import unittest
import warnings
from itertools import product
from pathlib import Path

import numpy as np
from polygraphy.comparator import Comparator, IterationResult, RunResults, SimpleCompareFunc
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke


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


class PolygraphyParity(unittest.TestCase):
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
            check_shapes=True,
            atol=atol,
            rtol=rtol,
            check_error_stat="elemwise",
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
                self.check_values(compare, check, observed[name], expected[name])
        failures = [c["name"] for c in report["checks"] if c["status"] != "pass"]
        self.assertEqual(report["passed"], not failures)
        self.assertEqual(report.get("first_failure"), failures[0] if failures else None)
        return report

    def check_values(self, compare, check, actual, reference):
        name = check["name"]
        verdict = oracle(compare, name, actual, reference)
        if actual.shape != reference.shape:
            self.assertFalse(verdict)
            self.assertEqual(check["status"], "shape_mismatch")
            self.assertNotIn("stats", check)
            return
        self.assertEqual(check["status"], "pass" if verdict else "mismatch")
        stats = check["stats"]
        self.assertEqual(stats["count"], actual.size)
        if actual.size == 0:
            # The oracle supplies a zero maximum for empty tensors. Our
            # report omits extrema when there is no corresponding sample.
            self.assertEqual(stats["mismatches"], 0)
            self.assertEqual(stats["mismatch_ratio"], 0)
            self.assertNotIn("max_abs_diff", stats)
            self.assertNotIn("max_rel_diff", stats)
            return
        # SimpleCompareFunc returns a verdict without a mismatch mask.
        # Ask it about each pair independently to check counts and positions.
        failed = [
            i
            for i, (x, y) in enumerate(zip(actual.flat, reference.flat, strict=True))
            if not oracle(compare, name, np.array([x]), np.array([y]))
        ]
        self.assertEqual(stats["mismatches"], len(failed))
        self.assertEqual(stats["mismatch_ratio"], len(failed) / actual.size)
        self.assertEqual(
            [s["index"] for s in stats["samples"]],
            [list(np.unravel_index(i, actual.shape)) for i in failed[:10]],
        )
        for key, value in [
            ("max_abs_diff", verdict.max_absdiff),
            ("max_rel_diff", verdict.max_reldiff),
        ]:
            if not math.isnan(value):
                self.assertTrue(math.isclose(float(stats[key]), value, rel_tol=1e-12))

    def test_named_tolerances(self):
        directory = EXAMPLES / "layers"
        ref, actual = directory / "fp32.json", directory / "fp16.json"
        for abs_map, rel_map in [
            ({"": 0.001, "conv": 0.006}, {"": 0.0, "pool": 0.0002}),
            ({"": 0.1, "normalize": 0.0}, {"": 0.1, "normalize": 0.0}),
            ({"": 0.0}, {"": 0.0, "conv": 0.001, "normalize": 0.001}),
        ]:
            args = [ref, actual, "--json"]
            for option, bounds in [("--atol", abs_map), ("--rtol", rel_map)]:
                for name, bound in bounds.items():
                    args.extend([option + "-for", name] if name else [option])
                    args.append(str(bound))
            with self.subTest(options=args), G_LOGGER.verbosity(G_LOGGER.CRITICAL):
                compare = SimpleCompareFunc(
                    atol=abs_map, rtol=rel_map, check_error_stat="elemwise"
                )
                verdicts = compare(
                    IterationResult(read_tensors(actual)), IterationResult(read_tensors(ref))
                )
                result = invoke(*args)
                report = json.loads(result.stdout)
                self.assertEqual(result.returncode, 0 if all(verdicts.values()) else 1)
                for check in report["checks"]:
                    name = check["name"]
                    self.assertEqual(check["status"] == "pass", bool(verdicts[name]))
                    for key, bounds in [("atol", abs_map), ("rtol", rel_map)]:
                        self.assertEqual(
                            check.get(key, report[key]), bounds.get(name, bounds[""])
                        )

    def test_validate_materialized_outputs(self):
        source = EXAMPLES / "validation/outputs.json"
        tensors = read_tensors(source)
        with tempfile.TemporaryDirectory() as folder, G_LOGGER.verbosity(G_LOGGER.CRITICAL):
            path = Path(folder) / "outputs.json"
            for selection in [list(tensors), ["scores"], ["loss"]]:
                doc = json.loads(source.read_text(encoding="utf8"))
                doc["tensors"] = [t for t in doc["tensors"] if t["name"] in selection]
                path.write_text(json.dumps(doc), encoding="utf8")
                results = RunResults()
                results.add(
                    [{name: tensors[name] for name in selection}], runner_name="candidate"
                )
                for nan in (True, False):
                    for inf in (True, False):
                        args = ["--validate", path, "--json"]
                        if not nan:
                            args.append("--no-check-nan")
                        if inf:
                            args.append("--check-inf")
                        with (
                            self.subTest(names=selection, nan=nan, inf=inf),
                            np.errstate(invalid="ignore"),
                        ):
                            expected = Comparator.validate(
                                results, check_nan=nan, check_inf=inf
                            )
                            result = invoke(*args)
                            self.assertEqual(
                                result.returncode, 0 if expected else 1, result.stderr
                            )
                            self.assertEqual(
                                json.loads(result.stdout)["passed"], bool(expected)
                            )

    def check_stat(
        self, actual, reference, mode, q=None, *, equal_inf=False, atol=0.5, rtol=0.02
    ):
        a = np.asarray(actual, dtype=np.float64)
        b = np.asarray(reference, dtype=np.float64)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("ref.json", "candidate.json")]
            for path, values in zip(paths, [reference, actual], strict=True):
                tensor = dict(name="x", shape=[len(values)], data=values, dtype="float64")
                path.write_text(
                    json.dumps({"tensors": [tensor]}, allow_nan=False), encoding="utf8"
                )
            args = [
                *paths,
                "--json",
                "--check-error-stat",
                mode,
                "--atol",
                "0",
                "--rtol",
                str(rtol),
                "--atol-for",
                "x",
                str(atol),
            ]
            if q is not None:
                args.extend(["--error-quantile", str(q)])
            if equal_inf:
                args.append("--equal-inf")
            result = invoke(*args)
        self.assertEqual(result.stderr, "")
        report = json.loads(result.stdout, parse_constant=self.fail)
        stats = report["checks"][0]["stats"]
        d = stats["decision"]
        compare = SimpleCompareFunc(
            check_error_stat=mode,
            error_quantile=q,
            atol={"": 0.0, "x": atol},
            rtol=rtol,
            infinities_compare_equal=equal_inf,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            expected = oracle(compare, "x", a, b)
        self.assertEqual(result.returncode, 0 if expected else 1)
        self.assertEqual(report["passed"], bool(expected))
        self.assertEqual(d["passed"], bool(expected))
        self.assertEqual(d["check_error_stat"], mode)
        if mode == "quantile":
            self.assertEqual(d["error_quantile"], 0.99 if q is None else q)
        for key in ("abs", "rel"):
            measured = float(d[key + "_diff"])
            target = getattr(expected, mode + "_" + key + "diff")
            if math.isnan(target):
                self.assertTrue(math.isnan(measured))
            else:
                self.assertEqual(measured, target)
        return stats

    def test_scalar_statistics(self):
        for a, b in [
            ([], []),
            ([1.5, 102], [1, 100]),
            ([1, 1, 1, 2], [1, 1, 1, 1]),
            ([0, 0, 1, 2], [0, 0, 0, 0]),
            (["NaN", 0], [1, 1]),
            (["Inf"], [1]),
            ([1, "Inf"], [1, 1]),
            ([1, 2, "Inf"], [1, 1, 1]),
            ([1, 2, 3, "Inf"], [1, 1, 1, 1]),
            ([1, 2, 3, 4], [1, 2, 3, "Inf"]),
            ([1e308, 1e308], [0, 0]),
        ]:
            for mode in ["max", "mean", "median", "quantile"]:
                for q in [None, 0.0, 0.25, 0.5, 0.75, 1.0] if mode == "quantile" else [None]:
                    with self.subTest(mode=mode, q=q, actual=a, reference=b):
                        self.check_stat(a, b, mode, q)
        for mode in ["max", "mean", "median", "quantile"]:
            for equal in [True, False]:
                with self.subTest(mode=mode, equal_inf=equal):
                    self.check_stat(["Inf", "-Inf"], ["Inf", "-Inf"], mode, equal_inf=equal)

    def test_statistics_with_named_bounds(self):
        base = EXAMPLES / "statistics"
        ref, actual = base / "reference.json", base / "actual.json"
        for mode in ["elemwise", "max", "mean", "median", "quantile"]:
            with self.subTest(mode=mode), G_LOGGER.verbosity(G_LOGGER.CRITICAL):
                compare = SimpleCompareFunc(
                    check_error_stat=mode,
                    atol={"": 0.5, "spike": 1.0},
                    rtol={"": 0.02, "mixed": 0.01},
                )
                expected = compare(
                    IterationResult(read_tensors(actual)), IterationResult(read_tensors(ref))
                )
                result = invoke(
                    ref,
                    actual,
                    "--check-error-stat",
                    mode,
                    "--atol",
                    "0.5",
                    "--rtol",
                    "0.02",
                    "--atol-for",
                    "spike",
                    "1",
                    "--rtol-for",
                    "mixed",
                    "0.01",
                    "--json",
                )
                for item in json.loads(result.stdout)["checks"]:
                    self.assertEqual(item["status"] == "pass", bool(expected[item["name"]]))
                self.assertEqual(result.returncode, 0 if all(expected.values()) else 1)

    def test_per_output_statistics(self):
        base = EXAMPLES / "statistics"
        ref, actual = base / "reference.json", base / "actual.json"
        expected, observed = read_tensors(ref), read_tensors(actual)
        modes = ["elemwise", "max", "mean", "median", "quantile"]
        for default, spike in product(modes, repeat=2):
            with (
                self.subTest(default=default, spike=spike),
                G_LOGGER.verbosity(G_LOGGER.CRITICAL),
            ):
                args = [
                    ref,
                    actual,
                    "--json",
                    "--atol",
                    "0.5",
                    "--rtol",
                    "0.02",
                    "--atol-for",
                    "spike",
                    "1",
                    "--check-error-stat",
                    default,
                    "--check-error-stat-for",
                    "spike",
                    spike,
                ]
                quantiles = {}
                if default == "quantile" or (default == "mean" and spike == "quantile"):
                    quantiles[""] = 0.75
                    args.extend(["--error-quantile", "0.75"])
                if spike == "quantile" and default in ("quantile", "elemwise"):
                    quantiles["spike"] = 0.5
                    args.extend(["--error-quantile-for", "spike", "0.5"])
                compare = SimpleCompareFunc(
                    check_error_stat={"": default, "spike": spike},
                    error_quantile=quantiles or None,
                    atol={"": 0.5, "spike": 1.0},
                    rtol=0.02,
                )
                verdicts = compare(IterationResult(observed), IterationResult(expected))
                result = invoke(*args)
                self.assertEqual(
                    result.returncode, 0 if all(verdicts.values()) else 1, result.stderr
                )
                report = json.loads(result.stdout, parse_constant=self.fail)
                failed = [k for k in expected if not verdicts[k]]
                self.assertEqual(report.get("first_failure"), failed[0] if failed else None)
                self.assertEqual([c["name"] for c in report["checks"]], list(expected))
                for check in report["checks"]:
                    name = check["name"]
                    mode = spike if name == "spike" else default
                    target = verdicts[name]
                    self.assertEqual(check["status"] == "pass", bool(target))
                    if mode == "elemwise":
                        self.assertNotIn("decision", check["stats"])
                        continue
                    decision = check["stats"]["decision"]
                    self.assertEqual(decision["check_error_stat"], mode)
                    self.assertEqual(decision["passed"], bool(target))
                    for key in ("abs", "rel"):
                        self.assertEqual(
                            decision[key + "_diff"], getattr(target, mode + "_" + key + "diff")
                        )
                    if mode == "quantile":
                        self.assertEqual(
                            decision["error_quantile"],
                            quantiles.get(name, quantiles.get("", 0.99)),
                        )
                    else:
                        self.assertNotIn("error_quantile", decision)

    def test_float32_reduction_boundaries(self):
        rng = np.random.default_rng(68)
        for size in [1, 3, 7, 8, 9, 127, 128, 129, 8191, 8192, 8193, 17411]:
            with self.subTest(size=size):
                values = np.exp(rng.normal(0, 4, size=size)).tolist()
                self.check_stat(values, [1.0] * size, "mean")
        for bound in (1 / 3, float(np.float32(1 / 3))):
            self.check_stat([1, 1, 2], [1, 1, 1], "mean", atol=bound, rtol=0)

    def test_empty_tensor(self):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            self.check_vectors([], [])

    def test_example_pairs(self):
        for directory, ref, actual, atol, rtol in [
            ("matmul", "reference", "actual", 0.001, 0),
            ("layers", "fp32", "fp16", 0.001, 0),
            ("regression", "reference", "pass", 1e-5, 1e-5),
            ("regression", "reference", "fail", 1e-5, 1e-5),
        ]:
            with self.subTest(directory=directory, candidate=actual):
                base = EXAMPLES / directory
                self.check_pair(
                    base / f"{ref}.json", base / f"{actual}.json", atol=atol, rtol=rtol
                )

    def check_vectors(self, expected, observed, **options):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("reference.json", "actual.json")]
            for path, values in zip(paths, [expected, observed], strict=True):
                tensor = dict(name="x", shape=[len(values)], dtype="float64", data=values)
                path.write_text(
                    json.dumps({"tensors": [tensor]}, allow_nan=False), encoding="utf8"
                )
            return self.check_pair(*paths, **options)["checks"][0]["stats"]

    def test_mooncakes_score_example_checks_each_limit_independently(self):
        for atol, rtol, mismatches in [(0.25, 0.25, 1), (0.5, 0.25, 0), (0.25, 0.5, 0)]:
            with self.subTest(atol=atol, rtol=rtol):
                stats = self.check_vectors([0, 1], [0, 1.5], atol=atol, rtol=rtol)
                self.assertEqual(stats["mismatches"], mismatches)

    def test_tolerance_boundaries_and_random_values(self):
        self.check_vectors(
            [0, 0, 1, -8, 7, 8], [0, 2**-53, 1.2, -9, 8, 7], atol=0.125, rtol=0.125
        )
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
