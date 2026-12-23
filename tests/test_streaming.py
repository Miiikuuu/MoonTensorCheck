# SPDX-License-Identifier: Apache-2.0

"""Exercise both sides of the iteration directory protocol."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import RunResults
from polygraphy.json import load_json, save_json
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke


def matrix(values, names=("reference", "test")):
    result = RunResults()
    for i, name in enumerate(names):
        samples = [{"x": np.array([1.0, v if i else 0.0])} for v in values]
        result.add(samples, runner_name=name, runtime=(i + 1) / 100)
    return result


class Streaming(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.directory = self.work / "stream"
        self.source = self.work / "matrix.json"

    def report(self, *args):
        result = invoke("--runs", *args, "--json")
        self.assertIn(result.returncode, (0, 1), result.stderr)
        self.assertEqual(result.stderr, "")
        data = json.loads(result.stdout, parse_constant=self.fail)
        self.assertEqual(result.returncode, int(not data["passed"]))
        return data

    def test_upstream_writes_native_reads(self):
        runs = matrix([0.0, 0.0, 3.0, 0.25, 0.0])
        runs.save(str(self.source))
        with IterationWriter(str(self.directory)) as writer:
            for row in runs.split():
                writer.append(row)
        for flags in (
            (),
            ("--validate",),
            ("--fail-fast", "--pair", "1", "0"),
            ("--metric", "l2", "--threshold", "0.65", "--check-average"),
            ("--check-error-stat", "max", "--check-average"),
            ("--top-k", "1"),
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    self.report(self.source, *flags), self.report(self.directory, *flags)
                )
        both = self.report(self.directory, self.source)
        self.assertEqual(both["pairs"][0]["total"], 10)
        self.assertEqual(both["first_iteration"], 2)

    def test_split_and_read_with_upstream(self):
        runs = matrix([0.0, 8.0, 1.0])
        runs.save(str(self.source))
        self.directory.mkdir()
        flags = ("data", "split", self.source, "-o", self.directory, "--polygraphy")
        result = invoke(*flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        files = sorted(p.name for p in self.directory.iterdir())
        self.assertEqual(files, [f"{i:010d}.json" for i in range(3)])
        for expected, actual in zip(
            runs.split(), RunResults.load_streaming(str(self.directory)), strict=True
        ):
            self.assertEqual(list(expected.keys()), list(actual.keys()))
            for name in expected.keys():
                self.assertEqual(expected[name][0].runtime, actual[name][0].runtime)
                np.testing.assert_array_equal(expected[name][0]["x"], actual[name][0]["x"])
        self.assertEqual(invoke(*flags).returncode, 2)
        self.assertEqual(self.report(self.source), self.report(self.directory))
        native = self.work / "native"
        path = EXAMPLES / "runs" / "three.json"
        self.assertEqual(invoke("data", "split", path, "-o", native).returncode, 0)
        self.assertEqual(self.report(path), self.report(native))

    def test_order_uneven_files_and_early_stop(self):
        self.directory.mkdir()
        for name in [".hidden.json", "log.txt"]:
            (self.directory / name).write_text("{", encoding="utf8")
        self.assertEqual(invoke("--runs", self.directory).returncode, 2)
        matrix([3.0]).save(str(self.directory / "2.json"))
        matrix([0.0, 0.0]).save(str(self.directory / "10.json"))
        report = self.report(
            self.directory, "--metric", "l2", "--threshold", "1", "--check-average"
        )
        self.assertTrue(report["passed"])
        self.assertEqual(report["pairs"][0]["averages"][0]["metric"]["value"], 1)
        final = self.report(self.directory, "--fail-fast")
        self.assertFalse(final["stopped_early"])
        self.assertEqual(final["first_iteration"], 2)
        bad = self.directory / "z.json"
        bad.write_text("{", encoding="utf8")
        self.assertTrue(self.report(self.directory, "--fail-fast")["stopped_early"])
        error = invoke("--runs", self.directory)
        self.assertEqual(error.returncode, 2)
        self.assertIn(bad.name, error.stderr)
        matrix([np.nan]).save(str(self.directory / "25.json"))
        validation = self.report(self.directory, "--validate", "--fail-fast")
        self.assertFalse(validation["passed"])
        self.assertEqual(validation["checks"][-1]["iteration"], 3)
        self.assertEqual(validation["checks"][-1]["runner_index"], 1)

    def test_unicode_scalar_path_order(self):
        self.directory.mkdir()
        matrix([0]).save(str(self.directory / "\ue000.json"))
        matrix([1]).save(str(self.directory / "\U00010000.json"))
        self.assertEqual(self.report(self.directory)["first_iteration"], 1)

    def test_reject_changes_in_runner_layout(self):
        self.directory.mkdir()
        matrix([0.0, 0.0]).save(str(self.source))
        for names in (("test", "reference"), ("only",)):
            matrix([1.0], names).save(str(self.directory / "extra.json"))
            for flags in ((), ("--validate",)):
                failure = invoke("--runs", self.source, self.directory, *flags)
                self.assertEqual(failure.returncode, 2)
                self.assertIn("iteration 2", failure.stderr)
                self.assertIn("extra.json", failure.stderr)

    def test_split_input_sets_and_preserve_hidden_files(self):
        rows = [{"ids": np.array([i], dtype="int32")} for i in range(3)]
        save_json(rows, str(self.source))
        flags = ("data", "split", self.source, "-o", self.directory, "--polygraphy")
        self.directory.mkdir()
        sentinel = self.directory / ".keep"
        sentinel.write_text("unchanged", encoding="utf8")
        self.assertEqual(invoke(*flags).returncode, 2)
        self.assertEqual(sentinel.read_text(encoding="utf8"), "unchanged")
        sentinel.unlink()
        result = invoke(*flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        for row, path in zip(rows, sorted(self.directory.iterdir()), strict=True):
            np.testing.assert_array_equal(row["ids"], load_json(str(path))["ids"])


if __name__ == "__main__":
    unittest.main()
