# SPDX-License-Identifier: Apache-2.0
"""An indexed input list must behave like its small and split equivalents."""

import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from consumer_support import blocks
from polygraphy.comparator import StreamingDataLoader
from polygraphy.json import save_json
from polygraphy.logger import G_LOGGER

from cli_support import CLI, EXAMPLES, ROOT, invoke

BLOCK = 128 * 1024


class IndexedInputs(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.data = self.work / "feeds.json"
        self.native = self.work / "inputs.json"
        self.spec = self.work / "spec.json"

    def call(self, *args, status=0):
        result = invoke(*args)
        self.assertEqual(result.returncode, status, result.stderr or result.stdout[:180])
        if status == 2:
            self.assertEqual(result.stdout, "")
            self.assertTrue(result.stderr)
            return result.stderr
        self.assertEqual(result.stderr, "")
        return result.stdout

    def inspect(self, path, *flags):
        return json.loads(
            self.call("inspect", "data", path, *flags, "--json"), parse_constant=self.fail
        )

    def set_shape(self, n):
        self.spec.write_text(
            json.dumps({"inputs": [{"name": "x", "shape": [n], "dtype": "float32"}]})
        )

    def test_bilingual_example_replays_the_last_input(self):
        en, zh = (
            (ROOT / "docs/INDEXED_RUNS.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(en, "sh"), blocks(zh, "sh"))
        (self.work / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        target = self.work / "target"
        target.mkdir()
        reader = CLI.parents[2] / "examples/runs/read/read.exe"
        outputs = []
        for line in blocks(en, "sh")[1].splitlines():
            cmd, *args = shlex.split(line)
            result = subprocess.run(
                [{"$cli": CLI, "$reader": reader}[cmd], *args],
                cwd=self.work,
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            outputs.append(result.stdout.strip())
        source = target / "feeds.json"
        self.assertGreater(source.stat().st_size, 2 * BLOCK)
        self.assertEqual(outputs[1], "PASS inputs=512")
        preview = json.loads(outputs[2])
        self.assertEqual(preview["iteration_count"], 512)
        self.assertEqual(len(preview["samples"]), 1)
        last = json.loads(outputs[3])
        self.assertEqual(last["iteration"], 511)
        self.assertEqual(last["inputs"][0]["shape"], [8, 4])
        self.assertEqual(last["inputs"][-1]["mean"], 1.25)
        expected = list(StreamingDataLoader(str(source)))[-1]
        with np.load(target / "last.npz") as actual:
            self.assertEqual(list(actual), list(expected))
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key], strict=True)

    def test_polygraphy_inputs_native_inputs_and_streamed_feeds(self):
        key = '输入[]"{}'
        feeds = [
            {"x": np.arange(17000 + i, dtype="f4") + i, key: np.array([i], dtype="i4")}
            for i in range(5)
        ]
        save_json(feeds, str(self.data))
        self.call("data", "convert", self.data, "-o", self.native)
        expected = self.inspect(self.data, "-a", "--histogram", "-n", "3")
        self.assertEqual(expected["iteration_count"], 5)
        self.assertEqual(expected["kind"], "inputs")
        for sample, feed in zip(expected["samples"], feeds, strict=True):
            for item, (name, values) in zip(sample["tensors"], feed.items(), strict=True):
                self.assertEqual(item["name"], name)
                self.assertEqual(item["values"], values[:3].tolist())
                self.assertAlmostEqual(item["mean"], float(values.mean(dtype=np.float64)))
        for source in [self.data, self.native]:
            with self.subTest(file=source.name):
                self.assertGreater(source.stat().st_size, 2 * BLOCK)
                self.assertEqual(len(self.inspect(source)["samples"]), 1)
                self.assertEqual(
                    self.inspect(source, "--all", "--histogram", "-n", "3"), expected
                )
                folder = self.work / source.stem
                self.call("data", "split", source, "-o", folder, "--polygraphy")
                self.assertEqual(
                    self.inspect(folder, "--all", "--histogram", "-n", "3"), expected
                )
                for actual, feed in zip(StreamingDataLoader(str(folder)), feeds, strict=True):
                    self.assertEqual(list(actual), list(feed))
                    for name, value in feed.items():
                        np.testing.assert_array_equal(actual[name], value, strict=True)
                extracted = source.with_suffix(".npz")
                self.call("data", "convert", source, "--iteration", "3", "-o", extracted)
                with np.load(extracted) as actual:
                    for name, value in feeds[3].items():
                        np.testing.assert_array_equal(actual[name], value, strict=True)
                meta = source.with_suffix(".spec.json")
                self.call("data", "metadata", source, "--iteration", "4", "-o", meta)
                self.assertEqual(json.loads(meta.read_text())["inputs"][0]["shape"], [17004])
                self.call(
                    "data",
                    "convert",
                    source,
                    "--runner",
                    "0",
                    "--iteration",
                    "1",
                    "-o",
                    self.spec,
                    status=2,
                )
                self.assertFalse(self.spec.exists())

    def test_json_key_with_a_backslash_cannot_become_an_archive_path(self):
        key = "input\\nested"
        save_json([{key: np.ones(60000)}], str(self.data))
        summary = self.inspect(self.data)
        self.assertEqual(summary["samples"][0]["tensors"][0]["name"], key)
        archive = self.work / "invalid.npz"
        error = self.call(
            "data", "convert", self.data, "--iteration", "0", "-o", archive, status=2
        )
        self.assertIn("invalid NPZ output name", error)
        self.assertFalse(archive.exists())

    def test_multibatch_empty_inputs_and_ambiguous_extensions(self):
        data = {"tensors": [{"name": "x", "shape": [1], "dtype": "float32", "data": [1]}]}
        rows = [data, {}, {"tensors": []}] * 65
        self.data.write_text(json.dumps(rows))
        expected = self.inspect(self.data, "-a", "-s")
        self.assertEqual(expected["iteration_count"], 195)
        for document in [
            rows,
            {"inputs": rows},
            {"inputs": rows, "extension": [{"invalid": 0}]},
        ]:
            self.native.write_text(json.dumps(document) + " " * (2 * BLOCK))
            self.assertEqual(self.inspect(self.native, "-a", "-s"), expected)
        self.spec.write_text('{"inputs":[]}')
        self.data.write_text('[{},{"tensors":[]}]' + " " * (2 * BLOCK))
        self.assertEqual(
            self.call("data", "check", self.spec, self.data).strip(), "PASS inputs=2"
        )
        self.native.write_text("{}")
        self.assertEqual(
            self.call("data", "check", self.spec, self.native).strip(), "PASS inputs=1"
        )

    def test_input_check_counts_globally_and_a_corrupt_tail_takes_precedence(self):
        self.set_shape(17000)
        feeds = [{"x": np.arange(17000, dtype="f4")} for _ in range(7)]
        save_json(feeds, str(self.data))
        self.assertEqual(
            self.call("data", "check", self.spec, self.data).strip(), "PASS inputs=7"
        )
        feeds[3]["x"] = np.arange(16999, dtype="f4")
        save_json(feeds, str(self.native))
        self.assertIn(
            "input=10 ", self.call("data", "check", self.spec, self.data, self.native, status=1)
        )
        bad = json.loads(self.native.read_text())
        bad[-1]["x"]["array"] = "!bad"
        self.native.write_text(json.dumps(bad))
        for args in [
            ("data", "check", self.spec, self.native),
            ("inspect", "data", self.native),
            (
                "data",
                "convert",
                self.native,
                "--iteration",
                "0",
                "-o",
                self.work / "selected.json",
            ),
            (
                "data",
                "metadata",
                self.native,
                "--iteration",
                "1",
                "-o",
                self.work / "meta.json",
            ),
            ("data", "split", self.native, "-o", self.work / "split"),
        ]:
            reason = self.call(*args, status=2)
            self.assertIn("input iteration 6", reason)
        for name in ("selected.json", "meta.json", "split"):
            self.assertFalse((self.work / name).exists())

    def test_random_access_reads_only_the_selected_input(self):
        reader = CLI.parents[2] / "examples/runs/read/read.exe"
        feeds = [{"x": np.array([float(i)])} for i in range(4)]
        save_json(feeds, str(self.data))
        self.call("data", "convert", self.data, "-o", self.native)
        for path in (self.native, self.data):
            document = json.loads(path.read_text())
            rows = document if isinstance(document, list) else document["inputs"]
            rows[2] = {"bad": "not a tensor"}
            path.write_text(json.dumps(document))
            result = subprocess.run(
                [reader, path, "3"], text=True, capture_output=True, check=True, timeout=10
            )
            selected = json.loads(result.stdout)
            self.assertEqual(selected["iteration"], 3)
            self.assertEqual(selected["iteration_count"], 4)
            self.assertEqual(selected["inputs"][0]["mean"], 3.0)
            bad = subprocess.run(
                [reader, path, "2"], text=True, capture_output=True, timeout=10
            )
            self.assertEqual(bad.returncode, 2)
            self.assertFalse(bad.stdout)
            self.assertIn("input iteration 2", bad.stderr)
            self.call("inspect", "data", path, status=2)

    def test_boundaries_escaped_fields_numeric_errors_and_failed_split(self):
        tensor = {"name": '张量"}[]', "dtype": "float32", "shape": [2], "data": [1.0, 2.0]}
        row = {"tensors": [tensor]}
        text = json.dumps({"inputs": [row, row]}, ensure_ascii=False)
        self.data.write_text(text)
        expected = self.inspect(self.data, "-s", "-a")
        start = text.index("[") + 1
        for token in ["张量", '\\"', "data", "1.0", "]}"]:
            pos = len(text[: text.index(token)].encode())
            self.native.write_text(
                text[:start] + " " * (BLOCK - pos - 1) + text[start:] + " " * BLOCK
            )
            self.assertEqual(self.inspect(self.native, "-s", "-a"), expected)
        escaped = text.replace('"data"', r'"d\u0061ta"')
        self.native.write_text(escaped + " " * (2 * BLOCK))
        self.assertEqual(self.inspect(self.native, "-s", "-a"), expected)
        for bad in [
            text.replace("1.0", "1.0e", 1),
            text.replace('"data":', '"data":[],"data":', 1),
            text.replace("[2]", "[4]", 1),
            text[:-1],
            '{"inputs":[true]}',
        ]:
            self.native.write_text(bad + " " * (2 * BLOCK))
            self.call("inspect", "data", self.native, status=2)
        valid = {"tensors": [dict(tensor, name="x", data=list(range(40000)), shape=[40000])]}
        invalid = {"tensors": [dict(tensor, data=[1, 0], shape=[3])]}
        self.native.write_text(json.dumps({"inputs": [valid, invalid]}))
        empty = self.work / "kept"
        empty.mkdir()
        self.call("data", "split", self.native, "-o", empty, status=2)
        self.assertEqual(list(empty.iterdir()), [])
