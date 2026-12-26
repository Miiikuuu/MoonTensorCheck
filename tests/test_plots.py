# SPDX-License-Identifier: Apache-2.0
"""Validate numeric SVG payloads, pairing, file safety and Polygraphy parity."""

import json
import math
import shlex
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
from consumer_support import blocks, run_consumer
from polygraphy.comparator import SimpleCompareFunc
from polygraphy.comparator import util as comp_util
from test_matching import outputs
from test_polygraphy import oracle
from test_saved_runners import column, save

from cli_support import EXAMPLES, ROOT, invoke

SVG = "{http://www.w3.org/2000/svg}"


def series(path, axis="atol"):
    panel = ET.parse(path).find(f".//{SVG}g[@id='{axis}']")
    return [item.attrib for item in panel if "data-error" in item.attrib]


def plot_name(i=0, a=0, b=1, output=0, kind="heatmap"):
    return f"{i:010d}-pair-{a}-{b}-output-{output:04d}-{kind}.svg"


class ErrorPlots(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dir = self.root / "output charts"
        self.ref = self.root / "ref.npy"
        self.actual = self.root / "test.npy"
        self.heat = self.dir / plot_name()
        self.scatter = self.dir / plot_name(kind="metrics")

    def check(self, *args, status=1, kind="both"):
        flags = []
        if kind in ("both", "heat"):
            flags.extend(["--save-heatmaps", self.dir])
        if kind in ("both", "scatter"):
            flags.extend(["--save-error-metrics-plot", self.dir])
        normal = invoke(*args, "--json")
        plotted = invoke(*args, *flags, "--json")
        self.assertEqual(plotted.returncode, status, plotted.stderr + plotted.stdout[:200])
        self.assertEqual(plotted.stderr, "")
        self.assertEqual(normal.stdout, plotted.stdout)
        self.assertEqual(normal.returncode, plotted.returncode)
        return json.loads(plotted.stdout)

    def test_bilingual_guide_compiles_and_plots_all_outputs(self):
        text = (ROOT / "docs/ERROR_PLOTS.md").read_text()
        english, chinese = text.split("## 简体中文\n")
        self.assertEqual(blocks(english), blocks(chinese))
        demo, _ = blocks(english, "sh")
        args = shlex.split(demo.removeprefix("moon run cmd/moontensorcheck -- "))
        args = [ROOT / arg if arg.startswith("examples/") else arg for arg in args]
        args = [self.dir if arg == "target/layer-maps" else arg for arg in args]
        result = invoke(*args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertEqual(json.loads(result.stdout)["first_failure"], "conv")
        self.assertEqual(len(list(self.dir.glob("*.svg"))), 6)
        sample = ROOT / "docs/images/mnist-error-map.svg"
        self.assertEqual(
            [int(c["data-index"]) for c in series(sample) if int(c["data-failed"])], [3]
        )
        package, function = blocks(english, "moonbit")
        checks = """
///|
test "call the error plot package from another project" {
  let baseline = @mtc.from_tensors([{name:"scores",shape:[2],dtype:"float64",data:[0,1]}])
  let actual = @mtc.from_tensors([{name:"scores",shape:[2],dtype:"float64",data:[0,2]}])
  let (report, plots) = error_maps(baseline, actual)
  assert_false(report.passed)
  assert_eq(plots.length(), 2)
  assert_true(plots[0].contains("scores") && plots[1].contains("FAIL"))
}
"""
        run_consumer(package, [function], checks)

    def test_polygraphy_renderer_inputs_and_cli_verdict(self):
        reference = np.array([[-2.0, 0.0, 0.5], [1.0, 8.0, 5.0]])
        actual = reference + np.array([[0.625, 0, 0.25], [0.0, 1.0, -0.125]])
        np.save(self.ref, reference)
        np.save(self.actual, actual)
        # Capture exactly what Polygraphy passes to matplotlib. Its comparator,
        # difference calculation, tolerances and decision all run unchanged.
        compare = SimpleCompareFunc(
            atol=0.15,
            rtol=0.05,
            save_heatmaps=str(self.root),
            save_error_metrics_plot=str(self.root),
        )
        with (
            patch.object(comp_util, "build_heatmaps") as heat,
            patch.object(comp_util, "scatter_plot_error_magnitude") as scatter,
        ):
            score = oracle(compare, "array", actual, reference)
        self.assertEqual(heat.call_count, 2)
        self.assertEqual(scatter.call_count, 1)
        result = self.check(self.ref, self.actual, "--atol", "0.15", "--rtol", "0.05")
        self.assertEqual(result["passed"], bool(score))
        for k, axis in enumerate(["atol", "rtol"]):
            grid = series(self.heat, axis)
            expected = heat.call_args_list[k].args[0].ravel()
            np.testing.assert_array_equal([float(c["data-error"]) for c in grid], expected)
            self.assertEqual(sum(int(c["data-failed"]) for c in grid), 3)
            markers = series(self.scatter, axis)
            self.assertEqual(len(markers), 6)
            for marker in markers:
                i = int(marker["data-index"])
                self.assertEqual(float(marker["data-error"]), scatter.call_args.args[k].flat[i])
                self.assertEqual(
                    float(marker["data-x"]), abs(scatter.call_args.args[2].flat[i])
                )

    def test_renamed_transpose_and_rank_zero(self):
        run = EXAMPLES / "matching"
        self.check(
            run / "reference.json",
            run / "regression.json",
            "--match-outputs",
            "polygraphy",
            "--no-shape-check",
        )
        self.assertEqual(len(list(self.dir.glob("*.svg"))), 4)
        self.assertEqual(
            [float(c["data-error"]) for c in series(self.heat)], [0, 0, 0, 0, 0, 3]
        )
        self.assertIn("[1,2]", self.heat.read_text())
        self.assertIn("HEAD/SCORES:0", self.heat.read_text())
        self.dir = self.root / "scalar"
        for path in (self.ref, self.actual):
            np.save(path, np.asarray(0.0))
        self.check(self.ref, self.actual, status=0)
        self.assertEqual(series(self.dir / plot_name())[0]["data-index"], "0")

    def test_nan_inf_and_zero_denominator(self):
        np.save(self.ref, [np.inf, -np.inf, np.nan, 0, 1])
        np.save(self.actual, [np.inf, np.inf, 1, 1, np.inf])
        self.check(self.ref, self.actual, "--equal-inf")
        absolute = [float(c["data-error"]) for c in series(self.heat)]
        relative = [float(c["data-error"]) for c in series(self.heat, "rtol")]
        np.testing.assert_array_equal(absolute, [0, np.inf, np.nan, 1, np.inf])
        np.testing.assert_array_equal(relative, [0, np.nan, np.nan, 2**52, np.inf])
        for axis in ["atol", "rtol"]:
            points = series(self.scatter, axis)
            self.assertEqual(len(points), 1)
            self.assertEqual(points[0]["data-index"], "3")
        for path in self.dir.glob("*"):
            for node in ET.parse(path).iter():
                for key in ("cx", "cy", "x", "y", "width", "height"):
                    if key in node.attrib:
                        self.assertTrue(math.isfinite(float(node.attrib[key])))

    def test_large_rank_pools_preserve_peak_and_counts(self):
        shape = (4, 58, 173)
        ref = np.ones(shape)
        actual = ref.copy()
        actual[3, 55, 96] = 12
        actual[0, 0, :3] = 2
        np.save(self.ref, ref)
        np.save(self.actual, actual)
        self.check(self.ref, self.actual)
        cells = series(self.heat)
        self.assertEqual(len(cells), 96 * 24)
        self.assertIn("[3,55,96]", self.heat.read_text())
        for marks in [cells, series(self.scatter)]:
            self.assertEqual(sum(int(c["data-count"]) for c in marks), ref.size)
            self.assertEqual(sum(int(c["data-failed"]) for c in marks), 4)
            peak = max(marks, key=lambda c: float(c["data-error"]))
            self.assertEqual(float(peak["data-error"]), 11)
            self.assertEqual(int(peak["data-index"]), np.argmax(actual))

    def test_untrusted_names_stay_text_and_existing_files_survive(self):
        name = "../x</text><script>alert(1)</script>&amp;\x01"
        src = self.root / "inputs.json"
        src.write_text(json.dumps(outputs({name: [0, 1]})))
        self.check(src, src, kind="heat", status=0)
        self.assertEqual(list(self.dir.iterdir()), [self.heat])
        root = ET.parse(self.heat)
        self.assertFalse(root.findall(f".//{SVG}script"))
        self.assertIn(name[:-1], root.find(f"{SVG}title").text)
        before = self.heat.read_bytes()
        self.assertEqual(invoke(src, src, "--save-heatmaps", self.dir).returncode, 2)
        self.assertEqual(self.heat.read_bytes(), before)
        alias = self.root / "link"
        alias.symlink_to(self.dir, target_is_directory=True)
        self.assertEqual(invoke(src, src, "--save-error-metrics-plot", alias).returncode, 2)
        self.assertFalse(self.scatter.exists())

    def test_pair_order_and_fail_fast_keep_global_iteration_numbers(self):
        columns = [
            column("one", [2, 2, 2]),
            column("two", [2, 3, 2]),
            column("three", [2, 2, 2]),
        ]
        paths = []
        for i in range(3):
            paths.append(
                save(
                    self.root / f"{i}.json",
                    *[{**c, "iterations": [c["iterations"][i]]} for c in columns],
                    pad=True,
                )
            )
        self.check(
            "--runs",
            *paths,
            "--pair",
            "2",
            "0",
            "--pair",
            "1",
            "2",
            "--compare",
            "l2",
            "simple",
            "--validate",
            "--fail-fast",
            kind="heat",
        )
        expected = {plot_name(i, a, b) for i in range(2) for a, b in [(2, 0), (1, 2)]}
        self.assertEqual({p.name for p in self.dir.iterdir()}, expected)
        self.assertIn("[2] three → [0] one", (self.dir / plot_name(0, 2, 0)).read_text())
        last = self.dir / plot_name(1, 1, 2)
        self.assertIn("Iteration 1", last.read_text())
        self.assertEqual(series(last)[1]["data-error"], "1")

    def test_skip_structural_mismatches_without_shifting_the_next_pair(self):
        first = column("short", [1])
        first["iterations"][0]["outputs"] = outputs({"scores": [0.0]})
        src = save(self.root / "runs.json", first, column("cpu", [1]), column("gpu", [1]))
        self.check("run", "--load-outputs", src, kind="scatter")
        self.assertEqual(
            [p.name for p in self.dir.iterdir()], [plot_name(0, 1, 2, kind="metrics")]
        )

    def test_indexed_file_flushes_multiple_batches_with_global_indices(self):
        # The indexed reader currently requests up to 128 rows at once.
        # Use a short final batch as well as a normal full batch.
        values = [2.0] * 136
        path = save(self.root / "data.json", column("a", values), column("b", values), pad=True)
        self.check("--runs", path, status=0, kind="heat")
        self.assertEqual(
            {x.name for x in self.dir.glob("*.svg")}, {plot_name(i) for i in range(136)}
        )
        self.assertIn("Iteration 135", (self.dir / plot_name(135)).read_text())

    def test_reject_incompatible_commands_before_writing(self):
        sample = EXAMPLES / "runs/three.json"
        path = EXAMPLES / "layers/fp32.json"
        for args in [
            [path, "--validate"],
            [path, path, "--indices"],
            [path, path, "--metric", "l2"],
            ["--runs", sample, "--compare", "quality_metrics"],
            ["check", "accuracy", sample],
            ["run", "--load-outputs", sample, "--validate"],
            [path, path, "--save-heatmaps", self.dir],
            ["--runs", sample, "--save-accuracy-results", self.dir],
        ]:
            with self.subTest(args=args):
                result = invoke(*args, "--save-heatmaps", self.dir)
                self.assertEqual(result.returncode, 2)
                self.assertIn("error:", result.stderr)
                self.assertFalse(result.stdout)
                self.assertFalse(self.dir.exists())
