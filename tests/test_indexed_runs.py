# SPDX-License-Identifier: Apache-2.0
"""Differential tests for range reads, small documents and iteration directories."""

import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from consumer_support import blocks
from polygraphy.comparator import RunResults
from polygraphy.json.serde import IterationWriter
from polygraphy.logger import G_LOGGER

from cli_support import CLI, EXAMPLES, ROOT, invoke

BLOCK = 128 * 1024
LAYERS = EXAMPLES / "trt/layers.json"


class IndexedRuns(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.large = self.work / "large.json"
        self.small = self.work / "small.json"

    def run_cli(self, *args, status=0):
        result = invoke(*args)
        self.assertEqual(result.returncode, status, result.stderr or result.stdout[:200])
        if status == 2:
            self.assertEqual(result.stdout, "")
            return result.stderr
        self.assertEqual(result.stderr, "")
        return result.stdout

    def compare(self, left, right):
        for flags in [
            ["--validate", "--check-inf"],
            ["--metric", "l2", "--check-average"],
            ["--pair", 1, 0, "--fail-fast"],
        ]:
            command = ["--runs", left, *map(str, flags), "--json"]
            other = ["--runs", right, *map(str, flags), "--json"]
            a = invoke(*command)
            b = invoke(*other)
            self.assertIn(a.returncode, (0, 1), a.stderr)
            self.assertEqual((a.returncode, a.stderr), (b.returncode, b.stderr), b.stderr)
            self.assertEqual(json.loads(a.stdout), json.loads(b.stdout))
        for flags in [[], ["--all", "--histogram", "--show-values", "--num-items", "3"]]:
            first = self.run_cli("inspect", "data", left, *flags, "--json")
            second = self.run_cli("inspect", "data", right, *flags, "--json")
            self.assertEqual(json.loads(first), json.loads(second))
        common = [
            "inspect",
            "model",
            LAYERS,
            "--trt",
            "--show",
            "layers",
            "--json",
            "--combine-tensor-info",
        ]
        first = json.loads(self.run_cli(*common, left))["inspector"]
        second = json.loads(self.run_cli(*common, right))["inspector"]
        self.assertEqual(first, second)
        self.assertGreater(first["TensorInfo"]["matched_ports"], 0)

    def test_polygraphy_native_and_directory(self):
        runs = RunResults()
        for runner in range(2):
            samples = []
            for i in range(4):
                values = np.arange(10000 + i, dtype=np.float32)
                if runner and i % 2:
                    values[0] += 0.25
                samples.append({"scores": values, '引号"[]{}': np.array([i], dtype="i4")})
            runs.add(samples, runner_name="模型" + str(runner), runtime=0.012)
        runs.save(str(self.large))
        directory = self.work / "from-polygraphy"
        with IterationWriter(str(directory)) as writer:
            for row in runs.split():
                writer.append(row)
        self.assertGreater(self.large.stat().st_size, 2 * BLOCK)
        self.compare(self.large, directory)
        native = self.work / "native.json"
        self.run_cli("data", "convert", self.large, "-o", native)
        self.assertGreater(native.stat().st_size, 2 * BLOCK)
        self.compare(self.large, native)
        split = self.work / "from-moon"
        self.run_cli("data", "split", native, "--polygraphy", "-o", split)
        self.compare(self.large, split)
        for i, row in enumerate(runs.split()):
            decoded = RunResults.load(str(split / f"{i:010}.json"))
            for name, samples in row.items():
                np.testing.assert_array_equal(decoded[name][0]["scores"], samples[0]["scores"])
                self.assertEqual(decoded[name][0].runtime, samples[0].runtime)
        for source in [self.large, native]:
            with self.subTest(source=source.name):
                out = source.with_suffix(".npz")
                self.run_cli(
                    "data", "convert", source, "--runner", "1", "--iteration", "3", "-o", out
                )
                with np.load(out) as archive:
                    np.testing.assert_array_equal(archive["scores"], runs["模型1"][3]["scores"])
                spec = source.with_suffix(".meta.json")
                self.run_cli(
                    "data", "metadata", source, "--runner", "0", "--iteration", "2", "-o", spec
                )
                self.assertIn("10002", spec.read_text())

    def test_bilingual_walkthrough(self):
        en, zh = (
            (ROOT / "docs/INDEXED_RUNS.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(en, "sh"), blocks(zh, "sh"))
        setup, cli, reader, mkdir, *lines = blocks(en, "sh")[0].splitlines()
        self.assertEqual(setup, "moon build --release -j 1")
        self.assertEqual(
            cli, "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
        )
        self.assertEqual(
            reader, "reader=_build/native/release/build/examples/runs/read/read.exe"
        )
        self.assertEqual(mkdir, "mkdir -p target")
        (self.work / "target").mkdir()
        (self.work / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        outputs = []
        for line in lines:
            command, *args = shlex.split(line)
            binary = {"$cli": CLI, "$reader": CLI.parents[2] / "examples/runs/read/read.exe"}[
                command
            ]
            result = subprocess.run(
                [binary, *args],
                capture_output=True,
                cwd=self.work,
                text=True,
                check=True,
                timeout=15,
            )
            if result.stdout.strip():
                outputs.append(json.loads(result.stdout))
        matrix, directory, all_rows, selected = outputs
        self.assertEqual(matrix, directory)
        self.assertEqual(directory["pairs"][0]["matched"], 2)
        self.assertEqual(len(all_rows["samples"]), 9)
        self.assertEqual(selected["iteration"], 1)

    def test_example_reads_only_the_requested_row(self):
        example = CLI.parents[2] / "examples/runs/read/read.exe"
        source = EXAMPLES / "runs/three.json"
        self.run_cli("data", "convert", source, "--polygraphy", "-o", self.small)

        def select(path, index, status=0):
            result = subprocess.run(
                [example, path, str(index)],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            self.assertEqual(result.returncode, status, result.stderr)
            if status:
                self.assertFalse(result.stdout)
                return
            return json.loads(result.stdout)

        second = select(source, 1)
        self.assertEqual(select(self.small, 1), second)
        self.assertEqual(second["iteration"], 1)
        self.assertEqual(second["iteration_count"], 3)
        self.assertEqual([r["name"] for r in second["runners"]], ["reference", "fp16", "int8"])
        broken = json.loads(source.read_text())
        broken["runners"][0]["iterations"][2]["runtime"] = -1
        self.large.write_text(json.dumps(broken))
        self.assertEqual(select(self.large, 1), second)
        for index in [-1, 2, 3]:
            select(self.large, index, status=2)

    def test_every_kind_of_boundary_and_ambiguous_extension(self):
        doc = json.loads((EXAMPLES / "runs/three.json").read_text())
        for runner in doc["runners"]:
            runner["name"] = '同名"\\[]{}'
        text = json.dumps(doc, ensure_ascii=False)
        self.small.write_text(text)
        for i, token in enumerate(["同名", '\\"', "iterations", "outputs", "]}", '"data"']):
            before = text.index(token)
            pad = BLOCK - len(text[:before].encode()) - 1
            self.large.write_text("{" + " " * pad + text[1:] + " " * (BLOCK + i))
            self.compare(self.large, self.small)
        doc["runners"][0]["extension"] = [{"outputs": {"tensors": []}}]
        self.large.write_text(json.dumps(doc) + " " * (2 * BLOCK))
        self.compare(self.large, self.small)

    def test_multiple_aligned_batches_keep_order_and_check_the_last_row(self):
        doc = json.loads((EXAMPLES / "runs/three.json").read_text())
        count = 195
        for runner in doc["runners"]:
            runner["iterations"] *= count // 3
        self.large.write_text(json.dumps(doc) + " " * (2 * BLOCK))
        args = ("--all", "--num-items", "1", "--json")
        report = json.loads(self.run_cli("inspect", "data", self.large, *args))
        self.assertEqual(report["iteration_count"], count)
        self.assertEqual(
            [(s["runner_index"], s["iteration"]) for s in report["samples"]],
            [(r, i) for r in range(3) for i in range(count)],
        )
        out = self.work / "split"
        self.run_cli("data", "split", self.large, "-o", out)
        self.assertEqual(len(list(out.glob("*.json"))), count)
        self.assertEqual(json.loads(self.run_cli("inspect", "data", out, *args)), report)
        # Copy just the last row since repeated Python list entries share objects.
        rows = doc["runners"][-1]["iterations"]
        rows[-1] = dict(rows[-1], runtime=-1)
        self.large.write_text(json.dumps(doc) + " " * (2 * BLOCK))
        error = self.run_cli("--runs", self.large, "--fail-fast", status=2)
        self.assertIn("iteration 194", error)
        broken = self.work / "broken"
        self.run_cli("data", "split", self.large, "-o", broken, status=2)
        self.assertFalse(broken.exists())

    def test_reject_bad_tail_even_when_only_the_first_iteration_is_requested(self):
        original = (EXAMPLES / "runs/three.json").read_text()
        root = json.loads(original)
        for change in ["shape", "duplicate", "runtime", "ragged", "truncated", "bad number"]:
            with self.subTest(change=change):
                data = json.loads(original)
                runner = data["runners"][-1]
                last = runner["iterations"][-1]
                if change == "shape":
                    last["outputs"]["tensors"][0]["shape"] = [9]
                elif change == "runtime":
                    last["runtime"] = -1
                elif change == "ragged":
                    runner["iterations"].pop()
                elif change == "bad number":
                    last["outputs"]["tensors"][0]["data"][0] = "no"
                else:
                    self.assertEqual(root, data)
                text = json.dumps(data)
                if change == "duplicate":
                    before, after = text.rsplit('"outputs":', 1)
                    text = before + '"outputs":{},"outputs":' + after
                if change == "truncated":
                    text = text[:-1]
                self.large.write_text(text + " " * (2 * BLOCK))
                self.run_cli("--runs", self.large, "--fail-fast", status=2)
                self.run_cli("inspect", "data", self.large, status=2)
                output = self.work / "out.json"
                self.run_cli(
                    "data",
                    "convert",
                    self.large,
                    "--runner",
                    "0",
                    "--iteration",
                    "0",
                    "-o",
                    output,
                    status=2,
                )
                self.run_cli(
                    "inspect",
                    "model",
                    LAYERS,
                    "--trt",
                    "--save-layer-info",
                    output,
                    "--combine-tensor-info",
                    self.large,
                    status=2,
                )
                self.assertFalse(output.exists())
                directory = self.work / "new"
                self.run_cli("data", "split", self.large, "-o", directory, status=2)
                self.assertFalse(directory.exists())
                existing = self.work / "empty"
                existing.mkdir(exist_ok=True)
                self.run_cli("data", "split", self.large, "-o", existing, status=2)
                self.assertEqual(list(existing.iterdir()), [])

    def test_escapes_and_malformed_base64(self):
        self.run_cli(
            "data", "convert", EXAMPLES / "runs/three.json", "--polygraphy", "-o", self.small
        )
        text = self.small.read_text()
        self.large.write_text(text.replace('"array":', '"arr\\u0061y":') + " " * (2 * BLOCK))
        self.compare(self.small, self.large)
        doc = json.loads(text)
        for change in ["name", "base64", "class"]:
            bad = json.loads(text)
            last = bad["lst"][-1][1][-1]
            if change == "name":
                last["runner_name"] = "other"
            elif change == "class":
                last["polygraphy_class"] = "Fake"
            else:
                entry = next(iter(last["outputs"].values()))
                entry["values"]["array"] = "!invalid"
            self.assertNotEqual(doc, bad)
            self.large.write_text(json.dumps(bad) + " " * (2 * BLOCK))
            reason = self.run_cli("inspect", "data", self.large, status=2)
            self.assertIn("iteration 2", reason)
