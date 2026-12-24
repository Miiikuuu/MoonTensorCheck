# SPDX-License-Identifier: Apache-2.0
"""Run trusted TensorRT Python plugins on a GPU with both SDK clients."""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, graph, node, port
from trt_support import EXACT, call, invoke, report

from cli_support import CLI, EXAMPLES, ROOT

QDP = EXAMPLES / "plugins/qdp"
PLUGIN = QDP / "copy_plugin.py"
TRUST = ["--allow-python", "--python-plugins", PLUGIN]
PROFILES = [
    "--trt-min-shapes",
    "x:[1,32]",
    "--trt-opt-shapes",
    "x:[4,32]",
    "--trt-max-shapes",
    "x:[8,32]",
]

# Register independently of the MoonTensorCheck worker. Read its engine,
# save upstream outputs for replay, then compile an engine in the other direction.
ORACLE = """
import runpy, sys
from pathlib import Path
import numpy as np
from polygraphy.backend.trt import (TrtRunner, EngineBytesFromNetwork, EngineFromBytes,
                                   NetworkFromOnnxBytes, CreateConfig, Profile)
from polygraphy.comparator import RunResults
root = Path.cwd()
plugin = runpy.run_path(sys.argv[1])
with TrtRunner(EngineFromBytes(Path("native.engine").read_bytes())) as runner:
    batches = []
    for i, size in enumerate([1,8,3]):
        data = np.arange(size*32, dtype=np.float32).reshape(size,32) - 19
        np.savez(f"feeds/{i}.npz", x=data)
        outputs = runner.infer({"x":data})
        for name, slope in [("h", 0.25), ("y", 0.03125)]:
            np.testing.assert_array_equal(outputs[name], np.where(data < 0, data * slope, data))
        batches.append({name: value.copy() for name, value in outputs.items()})
result = RunResults()
result.add(batches, runner_name="upstream")
result.save("upstream.json")
config = CreateConfig(profiles=[Profile().add("x",min=(1,32),opt=(4,32),max=(8,32))])
network = NetworkFromOnnxBytes(Path("copy.onnx").read_bytes())
Path("poly.engine").write_bytes(bytes(EngineBytesFromNetwork(network, config=config)()))
"""


class Walkthrough(unittest.TestCase):
    def test_bilingual_commands(self):
        text = (ROOT / "docs/PYTHON_PLUGINS.md").read_text(encoding="utf8")
        en, zh = text.split("## 简体中文\n")
        pattern = r"\x60{3}sh\n(.*?)\n\x60{3}"
        sections = re.findall(pattern, en, re.DOTALL)
        self.assertEqual(sections, re.findall(pattern, zh, re.DOTALL))
        self.assertEqual(len(sections), 3)
        commands = "\n".join(sections).splitlines()
        self.assertEqual(commands.pop(0), 'export MTC_TRT_PYTHON="$(command -v python)"')
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, MTC_TRT_PYTHON=sys.executable),
        ):
            root = Path(tmp)
            (root / "examples").symlink_to(EXAMPLES, target_is_directory=True)
            results = []
            for line in commands:
                args = shlex.split(line)
                if args[:4] == ["moon", "run", "cmd/moontensorcheck", "--"]:
                    cmd = [CLI, *args[4:]]
                elif args[:4] == ["moon", "run", "examples/plugins/qdp", "--"]:
                    cmd = [CLI.parents[2] / "examples/plugins/qdp/qdp.exe", *args[4:]]
                else:
                    self.assertEqual(
                        args, ["python", "examples/plugins/generate.py", "target/qdp-demo"]
                    )
                    cmd = [sys.executable, *args[1:]]
                results.append(invoke(*cmd, directory=root).stdout)
            self.assertEqual(len(results), 7)
            self.assertEqual(json.loads(results[4])["pairs"][0]["matched"], 3)
            self.assertIn("Verified two outputs", results[5])
            search = json.loads(results[6])
            self.assertEqual(search["matches"], {"Copy": 2})
            self.assertEqual(search["num_combinations_tested"], 4)
            self.assertTrue(all(t["passed"] for t in search["trials"]), search["trials"])


class PythonPlugins(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "examples").symlink_to(EXAMPLES, target_is_directory=True)
        self.demo = self.root / "target/qdp-demo"
        invoke(sys.executable, EXAMPLES / "plugins/generate.py", self.demo)
        self.source = self.demo / "activations.onnx"
        self.copy = self.demo / "copy.onnx"
        self.native = self.demo / "native.engine"
        self.cache = self.demo / "timing.cache"
        self.matches = self.demo / "matches.yaml"
        call(
            "plugin", "match", self.source, "--plugin-dir", QDP / "patterns", "-o", self.matches
        )
        call("plugin", "replace", self.source, "--config", self.matches, "-o", self.copy)
        nodes = onnx.load(self.copy).graph.node
        self.assertEqual(sum(n.op_type == "Copy" and n.domain == "mtc" for n in nodes), 2)

    def test_network_view_with_python_plugin_and_offline_replay(self):
        fmt = ["--convert-to", "onnx-like-trt-network"]
        view = self.demo / "plugin-view.onnx"
        replay = self.demo / "replayed.onnx"
        saved = self.demo / "network.json"
        call("convert", self.copy, *fmt, "-o", view, "--python-plugins", PLUGIN, status=2)
        self.assertFalse(view.exists())
        call("convert", self.copy, *fmt, "-o", view, *TRUST)
        model = onnx.load(view)
        self.assertEqual(sum(n.op_type.startswith("PLUGIN") for n in model.graph.node), 2)
        text = call(
            "inspect", "model", self.copy, "--trt", "--show", "layers", "--json", *TRUST
        )
        saved.write_text(text)
        with patch.dict(os.environ, MTC_TRT_BRIDGE="/missing/bridge.so"):
            call("convert", saved, *fmt, "-o", replay)
        self.assertEqual(view.read_bytes(), replay.read_bytes())

    def test_cross_loading_and_fresh_process_registration(self):
        network = report("inspect", "model", self.copy, "--trt", *TRUST)
        self.assertGreaterEqual(len(network["layers"]), 4)
        self.assertIn("act_0", [layer["name"] for layer in network["layers"]])
        extra = self.demo / "first.py"
        extra.write_text("print('registered extra module')\n", encoding="utf8")
        built = invoke(
            CLI,
            "convert",
            self.copy,
            "-o",
            self.native,
            *PROFILES,
            "--save-timing-cache",
            self.cache,
            "--allow-python",
            "--python-plugins",
            extra,
            PLUGIN,
            "--json",
        )
        # The SDK can log a failed Python callback yet return a plan.
        self.assertNotIn("[ERROR]", built.stderr)
        self.assertNotIn("get_fields_to_serialize", built.stderr)
        plan = json.loads(built.stdout)
        self.assertEqual(self.native.stat().st_size, plan["size"])
        self.assertGreater(self.cache.stat().st_size, 0)
        info = report("inspect", "model", self.native, "--show", "layers", *TRUST)
        self.assertEqual(info["profiles"][0]["x"]["max"], [8, 32])
        self.assertIn("Layers", info["inspector"])
        (self.demo / "feeds").mkdir()
        invoke(sys.executable, "-c", ORACLE, PLUGIN, directory=self.demo)
        for engine, mode in [(self.native, []), (self.demo / "poly.engine", ["--stream"])]:
            with self.subTest(engine=engine):
                result = report(
                    "run",
                    self.source,
                    engine,
                    "--load-inputs",
                    self.demo / "feeds",
                    "--load-outputs",
                    self.demo / "upstream.json",
                    *mode,
                    *EXACT,
                    *TRUST,
                )
                self.assertTrue(result["passed"])
                self.assertEqual([s["matched"] for s in result["pairs"]], [3, 3])
        reason = call("run", self.native, status=2)
        self.assertIn("TensorRT", reason)

    def test_packed_example_and_unregistered_socket_mode(self):
        sample = CLI.parents[2] / "examples/plugins/qdp/qdp.exe"
        for shm in ["1", "0"]:
            with self.subTest(shared=shm), patch.dict(os.environ, MTC_WORKER_SHM=shm):
                run = invoke(sample, "--allow-python", directory=self.root)
                self.assertIn("Verified two outputs for 8193 rows and 1 row", run.stdout)

    def test_variable_device_output_crosses_transfer_threshold(self):
        size = 65536
        original = graph(
            [node("NonZero", ["x"], ["positions"], name="nonzero")],
            [port("x", FP, [size])],
            [port("positions", onnx.TensorProto.INT64, [1, "count"])],
        )
        onnx.save(original, self.source)
        original.graph.node[0].input[0] = "copied"
        original.graph.node.insert(
            0,
            node(
                "Copy",
                ["x"],
                ["copied"],
                name="copy_input",
                domain="mtc",
                plugin_namespace="mtc",
                plugin_version="1",
                precision="float32",
            ),
        )
        original.opset_import.append(onnx.helper.make_opsetid("mtc", 1))
        onnx.save(original, self.copy)
        call("convert", self.copy, "-o", self.native, *TRUST)
        feeds = self.demo / "dynamic"
        feeds.mkdir()
        lengths = [size, 0, 3, size // 2 - 1, size // 2, size // 2 + 1, 0]
        for i, count in enumerate(lengths):
            x = np.zeros(size, dtype=np.float32)
            x[:count] = 1
            np.savez(feeds / f"{i}.npz", x=x)
        result = report(
            "run",
            self.source,
            self.native,
            "--load-inputs",
            feeds,
            "--threads",
            "1",
            "--stream",
            *TRUST,
            *EXACT,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["pairs"][0]["matched"], len(lengths))
        shapes = [it["checks"][0]["actual"]["shape"] for it in result["pairs"][0]["iterations"]]
        self.assertEqual(shapes, [[1, count] for count in lengths])

    def test_autotune_cached_rules_and_check_all_candidates(self):
        output = self.demo / "tuned.onnx"
        result = report(
            "plugin",
            "autotune",
            self.source,
            "--load-config-yaml",
            self.matches,
            "--timing-cache",
            self.cache,
            "--input-shapes",
            "x:[4,32]",
            "--iterations",
            "2",
            "--range",
            "-1",
            "1",
            "--warm-up",
            "1",
            "--repeats",
            "3",
            "--autotune-mode",
            "exhaustive",
            "-o",
            output,
            *EXACT,
            *TRUST,
        )
        self.assertEqual(result["matches"], {"Copy": 2})
        self.assertEqual(result["num_combinations_tested"], 4)
        self.assertEqual(len(result["trials"]), 3)
        for trial in result["trials"]:
            self.assertTrue(trial["passed"], trial)
        self.assertGreater(self.cache.stat().st_size, 0)
        trial = report(
            "run",
            self.source,
            output,
            "--trt",
            "--input-shapes",
            "x:[3,32]",
            "--iterations",
            "2",
            "--range",
            "-2",
            "2",
            *EXACT,
            *TRUST,
        )
        self.assertEqual(trial["pairs"][0]["matched"], 2)

    def test_upstream_python_plugins_and_yaml_replay(self):
        fixed = onnx.load(self.source)
        for tensor in [*fixed.graph.input, *fixed.graph.output]:
            tensor.type.tensor_type.shape.dim[0].dim_value = 4
        onnx.save(fixed, self.source)
        config = self.demo / "poly.yaml"
        reference = self.demo / "upstream.onnx"
        trial = subprocess.run(
            [
                sys.executable,
                "-c",
                "from polygraphy.tools import main; raise SystemExit(main())",
                "plugin",
                "autotune",
                self.source,
                "--plugin-dir",
                QDP / "patterns",
                "--python-plugins",
                PLUGIN,
                "--save-config-yaml",
                config,
                "--max-combinations",
                "3",
                "-o",
                reference,
            ],
            capture_output=True,
            text=True,
            cwd=self.demo,
            timeout=180,
        )
        log = trial.stdout + trial.stderr
        self.assertIn("Imported: copy_plugin.py", log, log)
        self.assertNotIn("Failed to test replacement", log, log)
        if trial.returncode:
            # Polygraphy 0.53.6 does not export an unchanged baseline.
            self.assertIn("Final strategy: 0 replacements", log, log)
            self.assertIn("No optimization strategy found", log, log)
            self.assertFalse(reference.exists())
        else:
            self.assertTrue(reference.exists())
        out = self.demo / "optimized.onnx"
        result = report(
            "plugin",
            "autotune",
            self.source,
            "--load-config-yaml",
            config,
            "--max-combinations",
            "3",
            "--warm-up",
            "1",
            "--repeats",
            "3",
            "--range",
            "-1",
            "1",
            "-o",
            out,
            *EXACT,
            *TRUST,
        )
        self.assertEqual(result["matches"], {"Copy": 2})
        self.assertTrue(result["trials"])
        for entry in result["trials"]:
            self.assertTrue(entry["passed"], entry)
        candidates = [out, reference] if reference.exists() else [out]
        for path in candidates:
            result = report(
                "run",
                self.source,
                path,
                "--trt",
                "--iterations",
                "2",
                "--range",
                "-2",
                "2",
                *EXACT,
                *TRUST,
            )
            self.assertEqual(result["pairs"][0]["matched"], 2)

    def test_missing_plugin_extension(self):
        library = self.demo / "libmtc_trt.so"
        library.touch()
        with patch.dict(os.environ, MTC_TRT_BRIDGE=str(library)):
            msg = call("convert", self.copy, "-o", self.native, *TRUST, status=2)
        self.assertIn("MTC_TRT_PYTHON_PLUGINS=ON", msg)
        self.assertFalse(self.native.exists())

    def test_import_errors_leave_no_artifacts_or_partial_registration(self):
        module = self.demo / "broken.py"
        marker = self.demo / "started"
        module.write_text(
            "from pathlib import Path\nPath(__file__).with_name('started').touch()\n"
            "raise RuntimeError('deliberate plugin failure')\n",
            encoding="utf8",
        )
        args = [
            "convert",
            self.copy,
            "-o",
            self.native,
            "--save-timing-cache",
            self.cache,
            "--python-plugins",
            module,
        ]
        self.assertIn("--allow-python", call(*args, status=2))
        self.assertFalse(marker.exists())
        alias = self.demo / "alias.py"
        alias.symlink_to(module)
        self.assertIn("distinct", call(*args, alias, "--allow-python", status=2))
        self.assertFalse(marker.exists())
        reason = call(*args, "--allow-python", status=2)
        self.assertIn("deliberate plugin failure", reason)
        self.assertTrue(marker.exists())
        self.assertFalse(self.cache.exists())
        self.assertFalse(self.native.exists())

    def test_numerically_wrong_plugin_cannot_win(self):
        broken = self.demo / "zero.py"
        source = PLUGIN.read_text(encoding="utf8")
        self.assertIn("cuda.cudaMemcpyAsync(", source)
        broken.write_text(
            source.split("    (status,) = cuda.cudaMemcpyAsync(", 1)[0]
            + "    (status,) = cuda.cudaMemsetAsync(outputs[0].data_ptr, 0, x.numel() * 4, stream)\n"
            + "    if int(status): raise RuntimeError(str(status))\n",
            encoding="utf8",
        )
        output = self.demo / "protected.onnx"
        result = report(
            "plugin",
            "autotune",
            self.source,
            "--plugin-dir",
            QDP / "patterns",
            "--allow-python",
            "--python-plugins",
            broken,
            "--input-shapes",
            "x:[4,32]",
            "--iterations",
            "2",
            "--range",
            "-1",
            "1",
            "--warm-up",
            "0",
            "--repeats",
            "1",
            "--max-combinations",
            "2",
            *EXACT,
            "-o",
            output,
        )
        self.assertEqual(result["selected"], [])
        self.assertFalse(result["trials"][0]["passed"])
        self.assertIn("output mismatch", result["trials"][0]["error"])
        self.assertEqual(
            [n.op_type for n in onnx.load(output).graph.node],
            [n.op_type for n in onnx.load(self.source).graph.node],
        )
