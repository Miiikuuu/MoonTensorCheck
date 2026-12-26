# SPDX-License-Identifier: Apache-2.0
"""Layer statistics must work with no TensorRT library or GPU installed."""

import json
import os
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from consumer_support import blocks
from polygraphy.backend.trt.util import TensorInfo
from polygraphy.comparator import RunResults
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, ROOT, invoke

LAYERS = EXAMPLES / "trt/layers.json"
SAMPLES = EXAMPLES / "runs/three.json"


def stats_text(summary):
    return ", min={min:.2f}, max={max:.2f}, avg={avg:.2f}".format(**summary)


class SavedInspector(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.enterContext(patch.dict(os.environ, MTC_TRT_BRIDGE=str(self.work / "missing.so")))

    def write(self, name, data):
        path = self.work / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def inspect(self, outputs, *options, layers=LAYERS):
        response = invoke(
            "inspect",
            "model",
            layers,
            "--trt",
            "--show",
            "layers",
            "--combine-tensor-info",
            outputs,
            *options,
            "--json",
        )
        self.assertEqual(response.returncode, 0, response.stderr)
        self.assertEqual(response.stderr, "")
        return json.loads(response.stdout)

    def test_bilingual_offline_commands(self):
        text = (ROOT / "docs/TRT_TENSOR_INFO.md").read_text(encoding="utf8")
        en, zh = text.split("## 简体中文\n")
        self.assertEqual(blocks(en, "sh"), blocks(zh, "sh"))
        build, cli, cmd = blocks(en, "sh")[0].splitlines()
        self.assertEqual(build, "moon build --release -j 1")
        self.assertEqual(
            cli, "cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
        )
        command, *args = shlex.split(cmd)
        self.assertEqual(command, "$cli")
        args = [ROOT / arg if arg.startswith("examples/") else arg for arg in args]
        out = invoke(*args)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(json.loads(out.stdout), self.inspect(SAMPLES))

    def test_first_sample_and_repeated_ports(self):
        dest = self.work / "layers.json"
        result = self.inspect(SAMPLES, "--save-layer-info", dest)["inspector"]
        self.assertEqual(json.loads(dest.read_text()), result)
        self.assertEqual(
            result["TensorInfo"],
            {
                "source": "MoonTensorCheck",
                "runner": "reference",
                "iteration": 0,
                "matched_tensors": 2,
                "matched_ports": 3,
                "total_ports": 4,
                "unmatched_tensors": [],
            },
        )
        a, b = result["Layers"]
        self.assertNotIn("TensorStatistics", a["Inputs"][0])
        self.assertEqual(a["Outputs"][0], b["Inputs"][0])
        self.assertEqual(
            a["Outputs"][0]["TensorStatistics"],
            {"min": 2, "max": 3, "avg": 2.5, "count": 2, "dtype": "float32", "shape": [2]},
        )
        self.assertEqual(b["Outputs"][0]["TensorStatistics"]["avg"], 1)
        # Repeated runs can replace our own annotations, not someone else's fields.
        self.assertEqual(self.inspect(SAMPLES, layers=dest)["inspector"], result)
        self.assertEqual(
            invoke(
                "inspect",
                "model",
                dest,
                "--trt",
                "--save-layer-info",
                dest,
                "--combine-tensor-info",
                SAMPLES,
            ).returncode,
            2,
        )
        self.assertEqual(json.loads(dest.read_text()), result)

    def test_oracle_polygraphy_first_runner_and_iteration(self):
        values = self.work / "values.json"
        runs = RunResults()
        for name, offset in [("first", 0), ("later", 100)]:
            runs.add(
                [
                    {
                        "scores": np.array([-2.5, 0.25, 9], dtype="f4") + offset + j,
                        "label": np.array(j + offset, dtype="i4"),
                        "Scores": np.array([1000], dtype="f4"),
                    }
                    for j in range(2)
                ],
                runner_name=name,
            )
        runs.save(str(values))
        oracle = TensorInfo(str(values))
        doc = self.inspect(values)["inspector"]
        self.assertEqual(doc["TensorInfo"]["unmatched_tensors"], ["Scores"])
        self.assertEqual(doc["TensorInfo"]["runner"], "first")
        for layer in doc["Layers"]:
            for key in ("Inputs", "Outputs"):
                for port in layer[key]:
                    summary = port.get("TensorStatistics")
                    self.assertEqual(
                        stats_text(summary) if summary else "",
                        oracle.get_tensor_statistics(port["Name"]),
                    )
        self.assertEqual(doc["Layers"][1]["Outputs"][0]["TensorStatistics"]["shape"], [])

    def test_archives_refresh_a_saved_report_and_do_not_read_later_files(self):
        previous = self.inspect(SAMPLES)
        # Keep opaque fields and identifiers beyond the range of exact doubles.
        previous["engine_id"] = 2**60 + 5
        previous["inspector"]["Layers"][1]["vendor_extension"] = {"number": 2**63 - 1}
        report = self.write("report.json", previous)
        seq = self.work / "samples"
        seq.mkdir()
        np.savez_compressed(seq / "10.npz", label=np.array([4], dtype="i4"))
        (seq / "2.json").write_text("must not be loaded")
        (seq / ".0.json").write_text("hidden")
        current = self.inspect(seq, layers=report)
        self.assertEqual(current["engine_id"], previous["engine_id"])
        result = current["inspector"]
        self.assertIsNone(result["TensorInfo"]["runner"])
        self.assertEqual(result["TensorInfo"]["matched_ports"], 1)
        first, last = result["Layers"]
        self.assertNotIn("TensorStatistics", first["Outputs"][0])
        self.assertNotIn("TensorStatistics", last["Inputs"][0])
        self.assertEqual(last["vendor_extension"]["number"], 2**63 - 1)
        self.assertEqual(last["Outputs"][0]["TensorStatistics"]["avg"], 4)
        single = self.work / "unnamed.npy"
        np.save(single, np.array(8.25))
        self.assertEqual(
            self.inspect(single)["inspector"]["TensorInfo"]["unmatched_tensors"], ["array"]
        )

    def test_nonfinite_values_empty_arrays_and_compensated_mean(self):
        cases = [
            (["NaN", "Inf", 0], ["NaN"] * 3),
            (["-Inf", "Inf"], ["-Inf", "Inf", "NaN"]),
            ([1, "Inf"], [1, "Inf", "Inf"]),
            (["-Inf", 2], ["-Inf", 2, "-Inf"]),
            (["-Inf"], ["-Inf"] * 3),
            (["Inf"], ["Inf"] * 3),
            ([], [None] * 3),
            ([1e308, 1e308], [1e308] * 3),
            ([1e16, 3, -1e16], [-1e16, 1e16, 1]),
        ]
        for data, expected in cases:
            with self.subTest(data=data):
                path = self.write(
                    "out.json",
                    {
                        "tensors": [
                            {
                                "name": "scores",
                                "dtype": "float64",
                                "shape": [len(data)],
                                "data": data,
                            }
                        ]
                    },
                )
                port = self.inspect(path)["inspector"]["Layers"][0]["Outputs"][0]
                item = port["TensorStatistics"]
                self.assertEqual(item["count"], len(data))
                self.assertEqual([item["min"], item["max"]], expected[:2])
                if isinstance(expected[2], (float, int)):
                    self.assertAlmostEqual(item["avg"], expected[2])
                else:
                    self.assertEqual(item["avg"], expected[2])

    def test_invalid_input_fails_before_saving(self):
        dest = self.work / "absent.json"
        for doc in [
            None,
            {},
            {"Layers": []},
            {"Layers": ["name"]},
            {"Layers": [{}]},
            {"Layers": [{"Inputs": {}}]},
            {"Layers": [{"Outputs": [{"Name": " "}]}]},
            {"Layers": [{"Outputs": [{"Name": "scores", "TensorStatistics": 0}]}]},
            {"Layers": [], "inspector": {"Layers": []}},
            {"Layers": [], "TensorInfo": "keep"},
        ]:
            with self.subTest(doc=doc):
                r = invoke(
                    "inspect",
                    "model",
                    self.write("bad.json", doc),
                    "--trt",
                    "--save-layer-info",
                    dest,
                    "--combine-tensor-info",
                    SAMPLES,
                )
                self.assertEqual(r.returncode, 2, r.stdout)
                self.assertFalse(dest.exists())
                self.assertNotIn("missing.so", r.stderr)
        bad = self.work / "duplicate.json"
        bad.write_text('{"Layers":[],"Layers":[{"Outputs":[{"Name":"scores"}]}]}')
        self.assertIn(
            "invalid TensorRT inspector JSON",
            invoke(
                "inspect",
                "model",
                bad,
                "--trt",
                "--show",
                "all",
                "--combine-tensor-info",
                SAMPLES,
            ).stderr,
        )
        data = self.write("feeds.json", [{"tensors": []}])
        self.assertIn(
            "requires outputs",
            invoke(
                "inspect",
                "model",
                LAYERS,
                "--trt",
                "--show",
                "all",
                "--combine-tensor-info",
                data,
            ).stderr,
        )

    def test_options_before_loading_engines(self):
        combine = ["--combine-tensor-info", SAMPLES]
        options = ["--show", "layers", *combine]
        for args in [
            ["x.engine", *combine],
            ["x.onnx", "--trt", *options],
            ["x.engine", *options, *combine],
            ["x.engine", "--show", "layers", "--combine-tensor-info", "--json"],
            ["x.engine", "--show", "layers", "--combine-tensor-info"],
            [LAYERS, *options, "--device", "0"],
            [LAYERS, *options, "--python-plugins", "x.py", "--allow-python"],
            [LAYERS, *options, "--plugins", "x.so"],
            [LAYERS, *options, "--save-input-metadata", self.work / "unexpected"],
            [LAYERS, *options, "--allocation-strategy", "runtime"],
        ]:
            with self.subTest(args=args):
                response = invoke("inspect", "model", *args)
                self.assertEqual(response.returncode, 2, response.stdout)
                self.assertNotIn("missing.so", response.stderr)
                self.assertFalse(list(self.work.iterdir()))
