# SPDX-License-Identifier: Apache-2.0

"""Compile the documented public API from a separate consumer module."""

import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from cli_support import ROOT


def blocks(markdown, language=r"\w+"):
    return re.findall(rf"```{language}\n(.*?)\n```", markdown, re.DOTALL)


class ReadmeExamples(unittest.TestCase):
    def test_library_examples(self):
        english, chinese = (
            (ROOT / "README.md").read_text(encoding="utf8").split("## 简体中文\n")
        )
        self.assertEqual(blocks(english), blocks(chinese))
        package, *functions = blocks(english, "moonbit")
        (sample,) = blocks(english, "json")
        json.loads(sample)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            consumer = work / "consumer"
            consumer.mkdir()
            (consumer / "moon.mod").write_text(
                'name = "examples/consumer"\nversion = "0.1.0"\n'
                'import { "Miiikuuu/moon_tensor_check@0.1.0", }\n',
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
