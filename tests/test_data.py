# SPDX-License-Identifier: Apache-2.0

"""Native interchange with Polygraphy run files, inputs and data commands."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.comparator import RunResults
from polygraphy.json import load_json, save_json
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke


class DataInterop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))

    def ok(self, *args):
        response = invoke(*args)
        self.assertEqual(response.returncode, 0, response.stderr)
        self.assertEqual(response.stderr, "")
        return response.stdout

    def test_saved_run_round_trip_and_extraction(self):
        runs = RunResults()
        for name, seconds in [("CPU", None), ("运行器", 0.002)]:
            runs.add(
                [
                    {
                        "x": np.asfortranarray(np.arange(12, dtype="f4").reshape(3, 4)),
                        "label": np.array(4, dtype="i8"),
                    },
                    {
                        "x": np.array([0.25, 1.5, -2.0], dtype="f2"),
                        "label": np.array(5, dtype="i8"),
                    },
                ],
                runner_name=name,
                runtime=seconds,
            )
        source = self.work / "runs.json"
        native = self.work / "native.json"
        destination = self.work / "encoded.json"
        runs.save(str(source))
        self.ok("--runs", source)
        self.ok("data", "convert", source, "-o", native)
        self.ok("data", "convert", native, "--polygraphy", "-o", destination)
        self.assertEqual(
            self.ok("--runs", source, "--json"), self.ok("--runs", destination, "--json")
        )
        out = RunResults.load(str(destination))
        self.assertEqual(list(runs.keys()), list(out.keys()))
        for name, samples in runs.items():
            self.assertEqual(len(out[name]), len(samples))
            for a, b in zip(samples, out[name], strict=True):
                self.assertEqual(a.runtime, b.runtime)
                self.assertEqual(a.runner_name, b.runner_name)
                for key in a:
                    self.assertEqual(a[key].dtype, b[key].dtype)
                    np.testing.assert_array_equal(a[key], b[key])
        selected = self.work / "selected.npz"
        self.ok("data", "convert", source, "--runner", "1", "--iteration", "1", "-o", selected)
        with np.load(selected, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["x"], runs["运行器"][1]["x"])
        subset = self.work / "subset.json"
        self.ok("data", "convert", source, "--runner", "1", "--polygraphy", "-o", subset)
        inputs = load_json(str(subset))
        self.assertEqual(len(inputs), 2)
        np.testing.assert_array_equal(inputs[0]["x"], runs["运行器"][0]["x"])

    def upstream_data(self, command, paths):
        expected = self.work / f"{command}-polygraphy.json"
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; main()",
                "data",
                command,
                *paths,
                "-o",
                expected,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        return load_json(str(expected))

    def test_data_operations_against_upstream_cli(self):
        paths = []
        for name in ("a", "b"):
            path = self.work / f"{name}.json"
            save_json([{name: np.array([i, 2 * i], dtype="f4")} for i in range(3)], str(path))
            paths.append(path)
        for command in ("concat", "merge"):
            with self.subTest(command=command):
                ours = self.work / f"{command}-moon.json"
                self.ok("data", command, *paths, "-o", ours, "--polygraphy")
                left = load_json(str(ours))
                if command == "merge":
                    # 0.53.6 shares one OrderedDict between all padded rows.
                    # Compare independently merged samples to avoid that alias.
                    originals = [load_json(str(path)) for path in paths]
                    right = []
                    for i, rows in enumerate(zip(*originals, strict=True)):
                        inputs = []
                        for j, row in enumerate(rows):
                            one = self.work / f"row-{i}-{j}.json"
                            save_json([row], str(one))
                            inputs.append(one)
                        right.extend(self.upstream_data("merge", inputs))
                    self.assertEqual([sample["a"][0] for sample in left], [0, 1, 2])
                else:
                    right = self.upstream_data(command, paths)
                self.assertEqual(len(left), len(right))
                for a, b in zip(left, right, strict=True):
                    self.assertEqual(list(a), list(b))
                    for name in a:
                        np.testing.assert_array_equal(a[name], b[name])
        joined = self.work / "joined.json"
        self.ok("data", "join", paths[0], paths[0], "-o", joined)
        self.ok("--runs", joined)
        colliding = self.work / "collision.json"
        self.assertEqual(invoke("data", "merge", joined, "-o", colliding).returncode, 2)
        self.ok("data", "merge", joined, "--overwrite", "-o", colliding)
        self.assertEqual(len(json.loads(colliding.read_text())["inputs"]), 3)

    def test_concat_runs(self):
        source = EXAMPLES / "runs" / "three.json"
        dest = self.work / "long.json"
        self.ok("data", "concat", source, source, "-o", dest, "--polygraphy")
        (first, second, third) = RunResults.load(str(dest)).values()
        self.assertEqual([len(first), len(second), len(third)], [6, 6, 6])
        np.testing.assert_array_equal(second[1]["scores"], second[4]["scores"])

    def test_inspect_histogram(self):
        source = self.work / "file.npz"
        x = np.array([1.0, -1.0, 2.0, 0.0, np.nan, np.inf, -np.inf])
        np.savez(source, x=x, y=np.array([], dtype="f4"), z=np.array([1e308, -1e308]))
        summary = json.loads(
            self.ok("inspect", "data", source, "--num-items", "2", "--histogram", "--json")
        )
        x_info, empty, z = summary["samples"][0]["tensors"]
        finite = x[np.isfinite(x)]
        self.assertEqual(x_info["histogram"], np.histogram(finite, bins=10)[0].tolist())
        self.assertEqual(x_info["values"], [1, -1])
        self.assertEqual(x_info["mean"], float(finite.mean()))
        self.assertEqual(x_info["nan_count"], 1)
        self.assertEqual(x_info["positive_inf"], 1)
        self.assertEqual(x_info["negative_inf"], 1)
        self.assertNotIn("mean", empty)
        self.assertEqual(z["mean"], 0)
        run = EXAMPLES / "runs" / "three.json"
        for args, expected in [([], 3), (["--all"], 9)]:
            rows = json.loads(self.ok("inspect", "data", run, *args, "--json"))["samples"]
            self.assertEqual(len(rows), expected)
            self.assertNotIn("values", rows[0]["tensors"][0])

    def test_packed_and_general_json_paths(self):
        runs = RunResults()
        rng = np.random.default_rng(123)
        for i in range(3):
            samples = []
            for n in (257, 785, 1024):
                sample = {
                    "array": rng.normal(size=n).astype("f4"),
                    "块": rng.normal(size=n),
                    "flag": np.array([i], dtype="u1"),
                }
                if i == 1:
                    sample = dict(reversed(list(sample.items())))
                samples.append(sample)
            runs.add(samples, runner_name=f"runner{i}")
        original = self.work / "base.json"
        runs.save(str(original))
        doc = json.loads(original.read_text())
        fast = self.work / "fast.json"
        slow = self.work / "escaped.json"
        text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        fast.write_text(text, encoding="utf8")
        slow.write_text(text.replace('"array":', '"arr\\u0061y":'), encoding="utf8")
        reports = []
        for source in (fast, slow):
            result = invoke("--runs", source, "--metric", "l2", "--json")
            self.assertEqual(result.returncode, 1, result.stderr)
            reports.append(json.loads(result.stdout))
            dest = self.work / f"rewritten-{source.name}"
            self.ok("data", "convert", source, "--polygraphy", "-o", dest)
            round_trip = RunResults.load(str(dest))
            for name, iterations in runs.items():
                for sample, row in zip(iterations, round_trip[name], strict=True):
                    self.assertEqual(list(sample.keys()), list(row.keys()))
                    for key in sample:
                        np.testing.assert_array_equal(sample[key], row[key])
        self.assertEqual(*reports)
        for malformed in (
            text.replace('"array":"', '"array":"","extra":"', 1),
            text.replace('"array":"', '"array":"AA==","array":"', 1),
            text.replace('"array":"', '"array":"!', 1),
            text[:-1],
        ):
            bad = self.work / "malformed.json"
            bad.write_text(malformed, encoding="utf8")
            self.assertEqual(invoke("--runs", bad).returncode, 2)

    def test_bad_archives_and_flags(self):
        runs = EXAMPLES / "runs" / "three.json"
        target = self.work / "bad.json"
        for arguments in (
            ["data", "convert", runs, "--iteration", "0"],
            ["data", "convert", runs, "--runner", "-1"],
            ["data", "concat", runs, EXAMPLES / "matmul" / "reference.json"],
            ["data", "merge", runs, EXAMPLES / "matmul" / "reference.json", "--overwrite"],
            ["data", "join", runs, "--overwrite"],
        ):
            result = invoke(*arguments, "-o", target)
            self.assertEqual(result.returncode, 2)
            self.assertFalse(target.exists())
        poly = self.work / "poly.json"
        self.ok("data", "convert", runs, "--polygraphy", "-o", poly)
        for field, value in [
            ("runtime", []),
            ("runtime", -1),
            ("polygraphy_class", "Fake"),
            ("runner_name", "different"),
            ("array", "!bad!"),
            ("array", "AAAA"),
            ("values", {}),
        ]:
            with self.subTest(field=field):
                doc = json.loads(poly.read_text())
                row = doc["lst"][0][1][0]
                if field == "array":
                    row["outputs"]["scores"]["values"]["array"] = value
                elif field == "values":
                    row["outputs"]["scores"]["values"] = value
                else:
                    row[field] = value
                target.write_text(json.dumps(doc))
                self.assertEqual(invoke("--runs", target).returncode, 2)
        self.assertEqual(invoke("inspect", "data", runs, "--num-items", "-2").returncode, 2)


if __name__ == "__main__":
    unittest.main()
