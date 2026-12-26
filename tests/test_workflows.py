# SPDX-License-Identifier: Apache-2.0

"""Run the bilingual workflow examples with isolated outputs."""

import json
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import CLI, ROOT


class Workflows(unittest.TestCase):
    def test_workflows(self):
        text = (ROOT / "docs/WORKFLOWS.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        pattern = r"```sh\n(.*?)\n```"
        snippets = re.findall(pattern, english, re.DOTALL)
        self.assertTrue(snippets)
        self.assertEqual(snippets, re.findall(pattern, chinese, re.DOTALL))
        prefix = "moon run cmd/moontensorcheck -- "
        with tempfile.TemporaryDirectory() as name:
            for i, block in enumerate(snippets):
                with self.subTest(block=i):
                    reports = []
                    for line in block.splitlines():
                        self.assertTrue(line.startswith(prefix))
                        args = shlex.split(line.removeprefix(prefix))
                        args = [ROOT / a if a.startswith("examples/") else a for a in args]
                        result = subprocess.run(
                            [CLI, *args],
                            cwd=Path(name),
                            capture_output=True,
                            encoding="utf8",
                            check=False,
                            timeout=15,
                        )
                        self.assertEqual(result.returncode, 0, result.stderr)
                        if "--json" in args:
                            reports.append(json.loads(result.stdout, parse_constant=self.fail))
                    if i == 0:
                        self.assertEqual(len(reports), 2)
                        self.assertEqual(reports[0], reports[1])
                        self.assertEqual(reports[0]["pairs"][0]["matched"], 2)
                    elif i == 1:
                        original, updated, median = reports
                        self.assertEqual(original["pairs"][0]["matched"], 3)
                        self.assertEqual(updated["pairs"][0]["matched"], 2)
                        self.assertEqual(updated["aggregation"], "average")
                        summary = median["pairs"][0]["iterations"][1]["checks"][0]["summary"]
                        self.assertEqual(summary["check_error_stat"], "median")
                        self.assertEqual(summary["atol"], 0.15)
                    elif i == 3:
                        inputs, scores = reports
                        self.assertEqual(inputs["kind"], "inputs")
                        self.assertEqual(len(inputs["samples"]), 3)
                        for sample in inputs["samples"]:
                            for tensor in sample["tensors"]:
                                self.assertLessEqual(len(tensor["values"]), 2)
                        comparison = scores["comparisons"][0]
                        self.assertTrue(comparison["passed"])
                        pair = comparison["pairs"][0]
                        self.assertEqual((pair["matched"], pair["total"]), (2, 3))
                        self.assertEqual(len(pair["iterations"]), 1)
                        self.assertAlmostEqual(pair["averages"][0]["metric"]["value"], 0.25 / 3)
                    elif i == 4:
                        grouped, revised = reports
                        self.assertEqual(grouped["criteria"], ["l2", "cosine_similarity"])
                        self.assertTrue(grouped["passed"])
                        pair = grouped["comparisons"][0]["pairs"][0]
                        self.assertEqual(
                            (pair["reference"], pair["actual"]), ("baseline.json", "fp16-steps")
                        )
                        self.assertEqual((pair["matched"], pair["total"]), (2, 3))
                        self.assertEqual(revised["pairs"][0]["matched"], 3)


if __name__ == "__main__":
    unittest.main()
