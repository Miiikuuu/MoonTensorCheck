# SPDX-License-Identifier: Apache-2.0
"""Use documented input and output scripts from a separate native MoonBit module."""

import json
import os
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from consumer_support import blocks, run_consumer

from cli_support import EXAMPLES, ROOT, invoke


class InputScriptApi(unittest.TestCase):
    def test_pull_collect_close_and_metadata(self):
        text = (ROOT / "docs/INPUT_SCRIPTS.md").read_text()
        english, chinese = text.split("## 简体中文\n")
        self.assertEqual(blocks(english), blocks(chinese))
        package, example = blocks(english, "moonbit")
        path = json.dumps(str(EXAMPLES / "inputs/load_data.py"), ensure_ascii=False)
        checks = """
///|
test "import a Python input loader by package path" {
  let path = SCRIPT_PATH
  let x = first_feed(path).unwrap().get("x").unwrap()
  assert_true(x.shape == [1,2])
  assert_true(x.data == [-0.5,-0.25])
  let src = @loader.open(path)
  defer src.close()
  let first = src.next().unwrap()
  let remaining = src.collect()
  assert_eq(remaining.length(), 2)
  assert_true(first.get("x").unwrap().data == x.data)
  assert_true(remaining.sample(0).get("x").unwrap().shape == [3,2])
  assert_true(src.next() is None)
  src.close()
  src.close()
  let other = @loader.open(path, function="tokens")
  let rows = other.collect(metadata=@mtc.metadata([
    @mtc.spec("tokens", "int32", [Dynamic, Fixed(4)]),
    @mtc.spec("mask", "bool", [Dynamic, Fixed(4)]),
    @mtc.spec("scale", "float32", []),
  ]))
  assert_eq(rows.length(), 2)
  assert_true(rows.sample(0).get("scale").unwrap().data == [1.25])
}
""".replace("SCRIPT_PATH", path)
        with patch.dict(os.environ, MTC_PYTHON=sys.executable):
            run_consumer(package, [example], checks)


class OutputScriptApi(unittest.TestCase):
    def test_documented_commands(self):
        text = (ROOT / "docs/OUTPUT_SCRIPTS.md").read_text(encoding="utf8")
        english, _ = text.split("## 简体中文\n")
        (python,) = blocks(english, "python")
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, MTC_PYTHON=sys.executable),
        ):
            script = EXAMPLES / "ascend/mnist_outputs.py"
            local = Path(folder, "classes.py")
            local.write_text(python, encoding="utf8")
            commands = [line for block in blocks(english, "sh") for line in block.splitlines()]
            self.assertEqual(len(commands), 5)
            for command in commands:
                argv = shlex.split(command.removeprefix("moon run cmd/moontensorcheck -- "))
                args = []
                for arg in argv:
                    if arg.startswith("examples/"):
                        arg = str(ROOT / arg)
                    elif arg.startswith("classes.py:"):
                        arg = str(local) + arg[len("classes.py") :]
                    elif arg == "drift.json":
                        arg = str(Path(folder) / arg)
                    args.append(arg)
                out = invoke(*args)
                self.assertEqual(out.returncode, 0, out.stderr + out.stdout[:300])
                self.assertTrue(json.loads(out.stdout)["passed"])
                if str(script) in args:
                    self.assertEqual(json.loads(out.stdout)["pairs"][0]["matched"], 11)

    def test_standalone_consumer(self):
        text = (ROOT / "docs/OUTPUT_SCRIPTS.md").read_text(encoding="utf8")
        english, chinese = text.split("## 简体中文\n")
        self.assertEqual(blocks(english), blocks(chinese))
        package, example = blocks(english, "moonbit")
        package += '\nimport { "moonbitlang/core/test", } for "wbtest"\n'
        path = json.dumps(str(EXAMPLES / "ascend/mnist_outputs.py"), ensure_ascii=False)
        checks = """
///|
test "standalone script comparison and shutdown" {
  let path = SCRIPT_PATH
  let tensor = @mtc.from_tensors([
    {
      name: "Plus214_Output_0",
      shape: [1, 10],
      dtype: "float32",
      data: [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
  ])
  let row : @mtc.IterationResult = { outputs: tensor, runtime: None }
  let runs = @mtc.from_runs([
    { name: "A", iterations: [row] },
    { name: "B", iterations: [row] },
  ])
  let result = check_digits(path, runs)
  assert_true(result.passed)
  assert_true(result.criteria == ["digits"])
  let hooks = @script.open(postprocess={ path, function: "postprocess_outputs" })
  defer hooks.close()
  let outputs = hooks.postprocess("A", row)
  assert_true(outputs.get("digit").unwrap().data == [0.0])
  ignore(@test.expect_error(() => hooks.compare("A", row, "B", row)))
  hooks.close()
  hooks.close()
  ignore(@test.expect_error(() => hooks.postprocess("A", row)))
  ignore(@test.expect_error(() => @script.open()))
  let scores = @mtc.from_scores({ "drift": Scalar("l2", 0.001, 0.002) })
  assert_true(scores.passed)
  let scored = @script.open(
    compare={ path, function: "DigitDrift" },
    check_average=true,
  )
  defer scored.close()
  let processed = { ..row, outputs, }
  let comparison = scored.compare("A", processed, "B", processed)
  assert_true(comparison.passed)
  assert_true(comparison.checks[1].metric is Some({ value: 0.0, .. }))
  let report = @mtc.compare_accuracy(runs, compare_func=(_, _) => comparison)
  let saved = [@mtc.saved_accuracy(report)]
  assert_true(scored.reevaluate(saved).passed)
  assert_true(@mtc.reevaluate_with_thresholds(saved, {
    "digit": MetricLimit("l2", 0.0),
    "confidence": MetricLimit("l2", 0.002),
  }).passed)
  ignore(@test.expect_error(() => @mtc.reevaluate_with_thresholds(saved, {
    "digit": MetricLimit("l2", 0.0),
  })))
  scored.close()
  ignore(@test.expect_error(() => scored.reevaluate(saved)))
}
""".replace("SCRIPT_PATH", path)
        with patch.dict(os.environ, MTC_PYTHON=sys.executable):
            run_consumer(package, [example], checks)
