# SPDX-License-Identifier: Apache-2.0

"""Differential tests for Top-K postprocessing and final-axis index comparison."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import IndicesCompareFunc, IterationResult, TopKPostprocessFunc
from polygraphy.logger import G_LOGGER

from array_support import tensor
from cli_support import EXAMPLES, invoke


def write(path, arrays):
    doc = {"tensors": [tensor(name, data) for name, data in arrays.items()]}
    path.write_text(json.dumps(doc, allow_nan=False), encoding="utf8")


class RankingParity(unittest.TestCase):
    def test_top_k(self):
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp, "input.json")
            for shape in [(0,), (2, 0, 3), (2, 5, 7), (5, 1), (101,), (17, 16)]:
                arrays = {
                    "tied": rng.choice(
                        [0.0, -0.0, 2.0, 2.0, 3.0, np.inf, -np.inf, np.nan], size=shape
                    ),
                    "random": rng.normal(size=shape),
                }
                write(source, arrays)
                for axis in range(-len(shape), len(shape)):
                    for k in (1, 3, 9, 256):
                        with self.subTest(shape=shape, axis=axis, k=k):
                            expected = TopKPostprocessFunc((k, axis))(IterationResult(arrays))
                            result = invoke("--top-k", str(k), "--axis", str(axis), source)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            (a, b) = json.loads(result.stdout)["tensors"]
                            for t in (a, b):
                                self.assertEqual(t["dtype"], "int32")
                                indices = expected[t["name"]]
                                self.assertEqual(t["shape"], list(indices.shape))
                                self.assertEqual(t["data"], indices.ravel().tolist())

    def test_index_comparison(self):
        rng = np.random.default_rng(144)
        cases = [
            ([[0, 1, 2], [2, 1, 0]], [[1, 0, 8], [1, 0, 2]]),
            ([0.0, 1.0, 2.0, 3.0], [-0.0, 0.0, 2.0, 1.0]),
            ([1, 2, 1, 2], [1, 2, 2, 1]),
            ([np.nan, 1], [np.nan, 1]),
            ([], []),
        ]
        for n in (1, 2, 10, 31, 80):
            cases.append(
                (rng.integers(0, 8, size=(2, 3, n)), rng.integers(0, 8, size=(2, 3, n)))
            )
        a = {f"o{i}": np.asarray(x, dtype=np.float64) for i, (x, _) in enumerate(cases)}
        b = {
            f"o{i}": np.asarray(y, dtype=np.float64)
            for i, (_, y) in reversed(list(enumerate(cases)))
        }
        with tempfile.TemporaryDirectory() as tmp, G_LOGGER.verbosity(G_LOGGER.CRITICAL):
            paths = (Path(tmp, "a.json"), Path(tmp, "b.json"))
            write(paths[0], a)
            write(paths[1], b)
            for k in (None, 1, 3, 11):
                for tol in (0, 1, 2, 5, 128):
                    with self.subTest(k=k, tol=tol):
                        opts = ["--indices"] if k is None else ["--top-k", str(k)]
                        actual = invoke(
                            *paths,
                            *opts,
                            "--index-tolerance",
                            str(tol),
                            "--index-tolerance-for",
                            "o0",
                            "1",
                            "--json",
                        )
                        outputs = [IterationResult(arrays) for arrays in (a, b)]
                        if k is not None:
                            outputs = [TopKPostprocessFunc(k)(it) for it in outputs]
                        expected = IndicesCompareFunc({"": tol, "o0": 1})(*outputs)
                        self.assertEqual(
                            actual.returncode, int(not all(expected.values())), actual.stderr
                        )
                        checks = json.loads(actual.stdout, parse_constant=self.fail)["checks"]
                        self.assertEqual([c["name"] for c in checks], list(a))
                        for c in checks:
                            name = c["name"]
                            self.assertEqual(c["status"] == "pass", bool(expected[name]))
                            index = c["indices"]
                            self.assertLessEqual(len(index["samples"]), 10)
                            shape = outputs[0][name].shape
                            effective = 1 if name == "o0" else tol
                            self.assertEqual(index["index_tolerance"], effective)
                            self.assertEqual(
                                index["checked"],
                                np.prod(shape[:-1]) * max(0, shape[-1] - effective),
                            )

    def test_round_trip_and_invalid_options(self):
        paths = (EXAMPLES / "ranking" / "reference.json", EXAMPLES / "ranking" / "actual.json")
        with tempfile.TemporaryDirectory() as tmp:
            ranks = []
            for path in paths:
                dest = Path(tmp, path.name)
                dest.write_text(invoke(path, "--top-k", "3").stdout, encoding="utf8")
                ranks.append(dest)
            first = invoke(*paths, "--top-k", "3", "--json")
            second = invoke(*ranks, "--indices", "--json")
            self.assertEqual(first.returncode, 1, first.stderr)
            self.assertEqual(second.returncode, 1, second.stderr)
            self.assertEqual(
                json.loads(first.stdout)["checks"][0]["indices"],
                json.loads(second.stdout)["checks"][0]["indices"],
            )
            self.assertEqual(
                invoke(*ranks, "--indices", "--index-tolerance", "1").returncode, 0
            )
        for args in (
            ["--axis", "0"],
            ["--top-k", "0"],
            ["--top-k", "-1"],
            ["--top-k", "1.5"],
            ["--top-k", "2", "--axis", "2"],
            ["--top-k", "1", "--top-k", "2"],
            ["--indices", "--index-tolerance", "-1"],
            ["--indices", "--atol", "0"],
            ["--indices", "--top-k", "2"],
            ["--index-tolerance", "1"],
            ["--indices", "--index-tolerance-for", "typo", "1"],
            [
                "--indices",
                "--index-tolerance-for",
                "logits",
                "1",
                "--index-tolerance-for",
                "logits",
                "2",
            ],
        ):
            with self.subTest(args=args):
                self.assertEqual(invoke(*paths, *args).returncode, 2)
        self.assertEqual(
            invoke(paths[0], "--top-k", "2", "--index-tolerance", "0").returncode, 2
        )


if __name__ == "__main__":
    unittest.main()
