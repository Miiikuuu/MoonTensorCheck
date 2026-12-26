# SPDX-License-Identifier: Apache-2.0
"""Use the documented script loader from a separate native MoonBit module."""

import json
import os
import sys
import unittest
from unittest.mock import patch

from consumer_support import blocks, run_consumer

from cli_support import EXAMPLES, ROOT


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
