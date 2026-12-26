# SPDX-License-Identifier: Apache-2.0
"""Lazy Python feeds, typed binary transport and real ONNX Runtime inference."""

import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from onnx import TensorProto
from polygraphy.json import load_json
from polygraphy.logger import G_LOGGER
from test_onnxrt import compare_rows, identities

from cli_support import CLI, EXAMPLES, invoke, invoke_polygraphy

EXAMPLE = EXAMPLES / "inputs/load_data.py"


class ScriptInputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.enterContext(patch.dict(os.environ, MTC_PYTHON=sys.executable))
        self.root = Path(tmp.name)
        self.model = self.root / "identity.onnx"
        self.script = self.root / "input loader.py"
        self.meta = self.root / "input.json"
        self.output = self.root / "outputs.json"
        self.events = self.root / "events"
        identities(self.model, [("x", TensorProto.FLOAT, ["n", 2])])
        self.meta.write_text(
            json.dumps({"inputs": [{"name": "x", "dtype": "float32", "shape": ["n", 2]}]})
        )

    def call(self, *args, status=0):
        result = invoke(*args)
        self.assertEqual(result.returncode, status, result.stderr + result.stdout[:500])
        if status == 2:
            self.assertFalse(result.stdout)
            self.assertIn("error:", result.stderr)
            return result.stderr
        return result.stdout

    def factory(self, source):
        self.script.write_text(
            "import numpy as np\nfrom pathlib import Path\n"
            "def log(value):\n"
            "    with Path(__file__).with_name('events').open('a') as f:\n"
            "        print(value, file=f)\n" + source
        )

    def test_named_factory_output_matches_polygraphy_cli_and_lint_uses_it(self):
        source = f"{EXAMPLE}:load_data"
        oracle = self.root / "oracle.json"
        invoke_polygraphy(
            "run",
            self.model,
            "--onnxrt",
            "--data-loader-script",
            source,
            "--save-inputs",
            oracle,
            "--sequential-runners",
            check=True,
        )
        expected = load_json(str(oracle))
        self.assertEqual([row["x"].shape for row in expected], [(1, 2), (3, 2), (2, 2)])
        for i, flags in enumerate([[], ["--stream"], ["--use-subprocess"]]):
            dest = self.root / f"inputs-{i}"
            text = self.call(
                "run",
                self.model,
                self.model,
                "--data-loader-script",
                source,
                "--save-inputs",
                dest,
                "--threads",
                "1",
                "--polygraphy",
                *flags,
                "--json",
                "--validate",
                "--compare",
                "simple",
                "l2",
            )
            result = json.loads(text)
            self.assertTrue(result["passed"])
            self.assertEqual(len(result["validation"]["checks"]), 6)
            compare_rows(self, [load_json(str(p)) for p in sorted(dest.iterdir())], expected)
        self.call(
            "data",
            "generate",
            self.meta,
            "--data-loader-script",
            EXAMPLE,
            "--polygraphy",
            "-o",
            self.output,
        )
        compare_rows(self, load_json(str(self.output)), expected)
        lint = self.call(
            "check",
            "lint",
            self.model,
            "--data-loader-script",
            EXAMPLE,
            "--threads",
            "1",
            "--json",
        )
        self.assertTrue(json.loads(lint)["passed"])

    def test_one_call_per_run_sibling_import_reused_arrays_and_stream_lookahead(self):
        (self.root / "values.py").write_text("VALUES = [1.25, 3.5, 2.25]\n")
        self.factory("""
def batches():
    from values import VALUES
    log('begin')
    print('loader output goes to stderr')
    x = np.empty((3,2),np.float32)
    try:
        for value in VALUES:
            log(value)
            x.fill(value)
            yield {'x':x}
    finally:
        log('end')
""")
        for i, flags in enumerate(
            [["--warm-up", "2"], ["--stream"], ["--use-subprocess", "--warm-up", "1"]]
        ):
            self.events.unlink(missing_ok=True)
            dest = self.root / f"rows-{i}"
            result = self.call(
                "run",
                self.model,
                self.model,
                "--threads",
                "1",
                "--data-loader-script",
                f"{self.script}:batches",
                *flags,
                "--save-outputs",
                dest,
                "--json",
            )
            self.assertEqual(json.loads(result)["pairs"][0]["matched"], 3)
            self.assertEqual(
                self.events.read_text().splitlines(), ["begin", "1.25", "3.5", "2.25", "end"]
            )
            saved = [json.loads(p.read_text()) for p in sorted(dest.iterdir())]
            for row, value in zip(saved, (1.25, 3.5, 2.25), strict=True):
                for run in row["runners"]:
                    self.assertEqual(
                        run["iterations"][0]["outputs"]["tensors"][0]["data"], [value] * 6
                    )

    def test_logs_stay_on_stderr_even_with_buffered_python_stdout(self):
        self.factory("""
print("loader imported")
def load_data():
    print("preprocessing")
    yield {"x": np.ones((1, 2), np.float32)}
""")
        proc = invoke(
            "run",
            self.model,
            "--threads",
            "1",
            "--validate",
            "--json",
            "--data-loader-script",
            self.script,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)["passed"])
        self.assertEqual(proc.stderr.count("loader imported"), 1)
        self.assertEqual(proc.stderr.count("preprocessing"), 1)

    def test_controls_logical_reads_and_closes_an_early_generator(self):
        self.factory("""
def load_data():
    try:
        for i in range(8):
            log(i)
            yield {'x':np.array([[np.nan if i == 1 else i,0]],np.float32)}
    finally:
        log('closed')
""")
        result = self.call(
            "run",
            self.model,
            "--threads",
            "1",
            "--data-loader-script",
            self.script,
            "--stream",
            "--validate",
            "--fail-fast",
            "--json",
            status=1,
        )
        report = json.loads(result)
        self.assertEqual(report["first_failure"], "x_out")
        self.assertEqual([check["iteration"] for check in report["checks"]], [0, 1])
        self.assertEqual(self.events.read_text().splitlines(), ["0", "1", "2", "closed"])

    def test_typed_arrays_with_shared_memory_and_socket(self):
        self.factory("""
def load_data():
    x=np.arange(32769,dtype='>f4')
    for i in range(2):
        yield {'vector':x[::-1], 'empty':np.empty((0,7), np.int32),
               'scalar':np.array(3.25,np.float64), 'bool':np.array([True,False])}
        x+=1
""")
        specs = [
            ("vector", "float32", [32769]),
            ("empty", "int32", [0, 7]),
            ("scalar", "float64", []),
            ("bool", "bool", [2]),
        ]
        self.meta.write_text(
            json.dumps({"inputs": [dict(name=k, dtype=d, shape=s) for k, d, s in specs]})
        )
        for shm in ("0", "1"):
            dest = self.root / ("rows-" + shm)
            with patch.dict(os.environ, MTC_WORKER_SHM=shm):
                self.call(
                    "data",
                    "generate",
                    self.meta,
                    "--data-loader-script",
                    self.script,
                    "--stream",
                    "--polygraphy",
                    "-o",
                    dest,
                )
            rows = [load_json(str(p)) for p in sorted(dest.iterdir())]
            self.assertEqual(len(rows), 2)
            for index, row in enumerate(rows):
                self.assertEqual(list(row), [k for k, _, _ in specs])
                np.testing.assert_array_equal(
                    row["vector"], np.arange(32769, dtype="f")[::-1] + index, strict=True
                )
                self.assertEqual(row["empty"].shape, (0, 7))
                self.assertEqual(row["scalar"].shape, ())
                self.assertEqual(row["scalar"].item(), 3.25)
                self.assertEqual(row["bool"].tolist(), [True, False])

    def test_script_generation_is_lazy_and_passes_paths_literally(self):
        self.factory("""
log('import')
def load_data():
    return [{'x':np.ones((1,2),dtype=np.float32)}]
""")
        name = self.root / "literal $value '引号'.py"
        self.script.rename(name)
        script = self.root / "replay.py"
        self.call(
            "run",
            self.model,
            "--threads",
            "1",
            "--data-loader-script",
            name,
            "--gen-script",
            script,
            "--json",
            "--use-subprocess",
        )
        program = runpy.run_path(str(script))
        self.assertFalse(self.events.exists())
        result = program["run"](CLI, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.events.read_text(), "import\n")
        self.assertEqual(len(json.loads(result.stdout)["runners"]), 1)

    def test_parse_conflicts_skip_import_and_failures_leave_no_cached_result(self):
        self.factory("log('import')\ndef load_data():\n    return []\n")
        loader = ("--data-loader-script", self.script)
        for extra in (
            ["--load-inputs", self.meta],
            ["--seed", "1"],
            ["--iters", "2"],
            ["--val-range", "[0,1]"],
            list(loader),
            ["--gen", self.script],
        ):
            self.call("run", self.model, *loader, *extra, status=2)
        self.call("run", "--load-outputs", self.meta, *loader, status=2)
        self.call(
            "data", "generate", self.meta, *loader, "--seed", "1", "-o", self.output, status=2
        )
        self.call("check", "lint", self.model, "--static", *loader, status=2)
        self.assertFalse(self.events.exists())
        for code, message in [
            ("pass", "callable"),
            ("def load_data(): return []", "no samples"),
            ("def load_data(): return {'x': 0}", "iterable"),
            ("def load_data(): yield None", "mapping"),
            ("def load_data(): yield {1: 0}", "names"),
            ("def load_data(): yield {'x':np.array(['string'])}", "unsupported"),
            ("def load_data(): yield {'x':np.zeros([1,3],np.float32)}", "x"),
            (
                "def load_data():\n    yield {'x':np.zeros([1,2],np.float32)}\n    raise RuntimeError('late failure')",
                "late failure",
            ),
        ]:
            with self.subTest(code=code):
                self.factory(code)
                error = self.call(
                    "data", "generate", self.meta, *loader, "-o", self.output, status=2
                )
                self.assertIn(message, error)
                self.assertFalse(self.output.exists())

    def test_empty_dictionary_is_one_input_free_sample(self):
        self.meta.write_text('{"inputs":[]}')
        self.factory("def load_data(): return [{}, {}]\n")
        self.call(
            "data",
            "generate",
            self.meta,
            "--data-loader-script",
            self.script,
            "-o",
            self.output,
        )
        self.assertEqual(
            json.loads(self.output.read_text()), {"inputs": [{"tensors": []}, {"tensors": []}]}
        )

    def test_invalid_calibration_arguments_do_not_execute_user_code(self):
        self.factory("log('unsafe')\ndef load_data(): return []\n")
        target = self.root / "unused.engine"
        for flags in (
            [],
            ["--int8", "--load-inputs", self.meta],
            ["--int8", "--calibration-data", self.meta],
            ["--int8", "--calibration-cache", self.meta],
            ["--int8", "--iters", "3"],
        ):
            self.call(
                "convert",
                self.model,
                "--data-loader-script",
                self.script,
                "-o",
                target,
                *flags,
                status=2,
            )
        self.assertFalse(self.events.exists())
        self.assertFalse(target.exists())
