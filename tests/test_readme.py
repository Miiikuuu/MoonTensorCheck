# SPDX-License-Identifier: Apache-2.0

"""Run the CLI examples and compile the public API from a separate consumer module."""

import json
import os
import re
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import ROOT, invoke


def blocks(markdown, language=r"\w+"):
    return re.findall(rf"```{language}\n(.*?)\n```", markdown, re.DOTALL)


class ReadmeExamples(unittest.TestCase):
    def setUp(self):
        english, chinese = (
            (ROOT / "README.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(english), blocks(chinese))
        self.english = english

    def test_cli_examples(self):
        # Run only the example arguments against the built CLI. Never execute
        # shell snippets, environment setup or installation commands.
        prefix = "moon run cmd/moontensorcheck -- "
        commands = [
            line.removeprefix(prefix)
            for snippet in blocks(self.english, "sh")
            for line in snippet.splitlines()
            if line.startswith(prefix)
        ]
        failures = [
            None,
            "product",
            "conv",
            "features",
            None,
            "mixed",
            None,
            None,
            "conv",
            "logits",
            None,
            "scores",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            "loss",
            "scores",
        ]
        self.assertEqual(len(commands), len(failures))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for command, failure in zip(commands, failures, strict=True):
            with self.subTest(command=command):
                args = shlex.split(command)
                args = [ROOT / x if x.startswith("examples/") else x for x in args]
                args = [
                    Path(temp.name, x)
                    if x in ("scores.npz", "logits.npy", "saved.json", "sample.npz")
                    else x
                    for x in args
                ]
                result = invoke(*args)
                self.assertEqual(result.returncode, int(failure is not None), result.stderr)
                self.assertEqual(result.stderr, "")
                if args[0] == "data":
                    self.assertTrue(Path(args[args.index("-o") + 1]).is_file())
                elif args[0] == "inspect":
                    report = json.loads(result.stdout, parse_constant=self.fail)
                    self.assertEqual(report["kind"], "runs")
                    self.assertEqual(report["iteration_count"], 3)
                    self.assertEqual(len(report["samples"]), 9)
                elif args[0] == "convert":
                    self.assertTrue(Path(args[2]).is_file())
                elif "--json" in args:
                    report = json.loads(result.stdout, parse_constant=self.fail)
                    self.assertEqual(report.get("first_failure"), failure)
                    self.assertIs(report["passed"], failure is None)
                else:
                    last = "PASS" if failure is None else f'FAIL first_failure="{failure}"'
                    self.assertEqual(result.stdout.splitlines()[-1], last)

    def test_library_examples(self):
        english = self.english
        package, *functions = blocks(english, "moonbit")
        (sample,) = blocks(english, "json")
        json.loads(sample)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            consumer = work / "consumer"
            consumer.mkdir()
            version = re.search(
                r'^version = "([^"]+)"', (ROOT / "moon.mod").read_text(encoding="utf8"), re.M
            )[1]
            self.assertIn(f'"Miiikuuu/moon_tensor_check@{version}"', english)
            (consumer / "moon.mod").write_text(
                'name = "examples/consumer"\nversion = "0.1.0"\n'
                f'import {{ "Miiikuuu/moon_tensor_check@{version}", }}\n',
                encoding="utf8",
            )
            (consumer / "moon.pkg").write_text(package, encoding="utf8")
            (consumer / "examples.mbt").write_text("\n\n".join(functions), encoding="utf8")
            literal = "\n".join(f"    #|{line}" for line in sample.splitlines())
            (consumer / "examples_wbtest.mbt").write_text(
                'test "JSON and in-memory examples" {\n  let input =\n'
                + literal
                + """
  assert_true(check(input, input))
  let layers = @mtc.from_tensors([
    {name: "conv", shape: [], dtype: "float32", data: [1.0]},
    {name: "pool", shape: [], dtype: "float32", data: [2.0]},
  ])
  assert_true(check_layers(layers, layers))
  let spike : @mtc.Tensor = {name:"spike", shape:[4], dtype:"float64", data:[1,1,1,1]}
  let p75 = compare_p75(@mtc.from_tensors([spike]), @mtc.from_tensors([{..spike, data:[1,1,1,5]}]))
  let decision : @mtc.Decision = p75.checks[0].stats.unwrap().decision.unwrap()
  assert_true(p75.passed && decision.abs_diff == 1.0)
  let report = compare_in_memory()
  assert_true(report.first_failure == Some("scores"))
  let sample = report.checks[0].stats.unwrap().samples[0]
  assert_true(sample.index == [1] && sample.abs_diff == 0.5)
}
""",
                encoding="utf8",
            )
            # Write only inside the temporary directory even when TMPDIR
            # is nested in an existing MoonBit module.
            members = [os.path.relpath(ROOT, work), "./consumer"]
            (work / "moon.work").write_text(
                f"members = {json.dumps(members, ensure_ascii=False)}\n", encoding="utf8"
            )
            subprocess.run(
                ["moon", "test", "consumer", "--target", "native", "--deny-warn"],
                cwd=work,
                check=True,
                timeout=120,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
