# SPDX-License-Identifier: Apache-2.0

"""External weight layouts and structure-only editing on real ONNX graphs."""

import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import numpy_helper
from test_external import external, two_weights

from cli_support import CLI

SEPARATE = "--no-save-all-tensors-to-one-file"
IGNORE = "--ignore-external-data"
SAVE = "--save-external-data"
THRESHOLD = "--external-data-size-threshold"


def references(path):
    model = onnx.load(path, load_external_data=False)
    return [
        {item.key: item.value for item in t.external_data}
        for t in model.graph.initializer
        if t.external_data
    ]


class ExternalLayout(GraphCase):
    def test_save_and_reopen_both_directions_with_polygraphy(self):
        original = two_weights()
        source = self.save(original)
        oracle = self.root / "oracle.onnx"
        options = [SAVE, SEPARATE, THRESHOLD, "0"]
        proc = polygraphy("convert", source, "--convert-to", "onnx", "-o", oracle, *options)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.call("convert", source, "-o", self.output, *options, "--verify")
        expected = [t.raw_data for t in original.graph.initializer]
        self.assertEqual(len(references(oracle)), 2)
        for model in [self.output, oracle]:
            with self.subTest(model=model):
                locations = [ref["location"] for ref in references(model)]
                self.assertEqual(len(set(locations)), 2)
                self.assertEqual(
                    [(self.root / name).read_bytes() for name in locations], expected
                )
                onnx.checker.check_model(model, full_check=True)
        self.assertEqual(
            references(self.output),
            [
                {"location": "out.onnx.data.0", "offset": "0", "length": "48"},
                {"location": "out.onnx.data.1", "offset": "0", "length": "12"},
            ],
        )
        embedded = self.root / "packed.onnx"
        self.call("convert", oracle, embedded, "--verify")
        self.assertEqual(references(embedded), [])
        restored = self.root / "restored.onnx"
        proc = polygraphy("convert", self.output, "--convert-to", "onnx", "-o", restored)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(references(restored), [])
        feeds = {"x": np.arange(28, dtype="f").reshape(7, 4)}
        reference = execute(source, feeds)[0]
        for model in [oracle, self.output, embedded, restored]:
            np.testing.assert_array_equal(execute(model, feeds)[0], reference, strict=True)

    def test_basenames_and_threshold_never_trust_initializer_names(self):
        model = two_weights()
        model.graph.initializer[0].name = "../dangerous"
        model.graph.node[0].input[1] = "../dangerous"
        self.save(model)
        self.call(
            "surgeon",
            "sanitize",
            self.model,
            "-o",
            self.output,
            "--external-data-path",
            "w",
            SEPARATE,
            THRESHOLD,
            "48",
            "--verify",
        )
        self.assertEqual(
            references(self.output), [{"location": "w.0", "length": "48", "offset": "0"}]
        )
        self.assertEqual((self.root / "w.0").read_bytes(), model.graph.initializer[0].raw_data)
        self.assertFalse((self.root / "w.1").exists())
        empty = self.root / "empty.onnx"
        self.call("convert", self.model, empty, SAVE, "small", SEPARATE, THRESHOLD, "1K")
        self.assertFalse(list(self.root.glob("small*")))
        self.assertEqual(empty.read_bytes(), self.model.read_bytes())
        plain = self.root / "plain.onnx"
        self.call("convert", self.model, plain, SEPARATE)
        self.assertEqual(plain.read_bytes(), self.model.read_bytes())

    def test_rollback_keeps_the_preexisting_file(self):
        self.save(two_weights())
        prior = self.root / "w.1"
        prior.write_bytes(b"preexisting")
        args = ["convert", self.model, self.output, SAVE, "w", SEPARATE, THRESHOLD, "0"]
        self.call(*args, status=2)
        self.assertEqual(prior.read_bytes(), b"preexisting")
        self.assertFalse(self.output.exists())
        self.assertFalse((self.root / "w.0").exists())
        self.call(*args, SEPARATE, status=2)
        self.assertFalse(self.output.exists())
        self.call("convert", self.model, self.output, SAVE, "../w", SEPARATE, status=2)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires RLIMIT_NOFILE")
    def test_file_descriptor_use_is_bounded(self):
        weights = [
            numpy_helper.from_array(np.array([i], dtype="f"), f"w{i}") for i in range(80)
        ]
        nodes = [node("Sum", ["x", *(w.name for w in weights)], ["z"])]
        self.save(graph(nodes, [port("x", FP, [1])], [port("z", FP, [1])], weights))
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "import os, resource, sys\n"
                "resource.setrlimit(resource.RLIMIT_NOFILE, (40, 40))\n"
                "os.execv(sys.argv[1], sys.argv[1:])",
                CLI,
                "convert",
                self.model,
                self.output,
                SAVE,
                SEPARATE,
                THRESHOLD,
                "0",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(references(self.output)), 80)
        onnx.checker.check_model(self.output, full_check=True)


class StructureOnly(GraphCase):
    def setUp(self):
        super().setUp()
        original = two_weights()
        self.payloads = {}
        for t in original.graph.initializer:
            path = self.root / f"{t.name}.bin"
            self.payloads[path] = t.raw_data
            external(t, path.name, 0, len(t.raw_data))
        self.model.write_bytes(original.SerializeToString())

    def test_inspect_and_cut_without_runtime_then_restore_only_the_retained_weight(self):
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent")):
            info = self.report("inspect", "model", self.model, IGNORE)
            self.assertEqual(
                [w["external_data"] for w in info["initializers"]], ["w.bin", "bias.bin"]
            )
            self.call(
                "surgeon",
                "extract",
                self.model,
                "--inputs",
                "y:[batch,3]:float32",
                IGNORE,
                "-o",
                self.output,
            )
            self.assertFalse(any(path.exists() for path in self.payloads))
            self.assertEqual(references(self.output), references(self.model)[1:])
        bias = self.root / "bias.bin"
        bias.write_bytes(self.payloads[bias])
        onnx.checker.check_model(self.output, full_check=True)
        x = np.arange(9, dtype="f").reshape(3, 3)
        np.testing.assert_array_equal(
            execute(self.output, {"y": x})[0], x + np.arange(3, dtype="f"), strict=True
        )

    def test_copy_preserves_the_same_references_as_polygraphy(self):
        oracle = self.root / "oracle.onnx"
        args = ["convert", self.model, IGNORE, "--convert-to", "onnx", "-o"]
        proc = polygraphy(*args, oracle)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.call(*args, self.output)
        self.assertEqual(references(oracle), references(self.model))
        self.assertEqual(references(self.output), references(oracle))
        self.assertFalse(any(path.exists() for path in self.payloads))
        for path, data in self.payloads.items():
            path.write_bytes(data)
        self.call("run", oracle, self.output, "--threads", "1", "--atol", "0", "--rtol", "0")

    def test_missing_or_contradictory_settings_do_not_leave_artifacts(self):
        self.call("convert", self.model, self.output, status=2)
        for flags in [
            [IGNORE],
            ["--verify"],
            ["--do-shape-inference"],
            ["--fold-constants"],
            ["--fp-to-fp16"],
            ["--external-data-dir", self.root],
            [SAVE],
            [SEPARATE],
        ]:
            with self.subTest(flags=flags):
                self.call("convert", self.model, self.output, IGNORE, *flags, status=2)
                self.assertFalse(self.output.exists())
        self.call("inspect", "model", self.model, IGNORE, "--ext", self.root, status=2)
        self.call("run", self.model, IGNORE, status=2)
        self.call("surgeon", "prune", self.model, IGNORE, "-o", self.output, status=2)
        self.call(
            "convert",
            self.model,
            "-o",
            self.root / "w.bin",
            "--convert-to",
            "onnx",
            IGNORE,
            status=2,
        )
        self.assertFalse(any(path.exists() for path in self.payloads))
        self.assertFalse(self.output.exists())

    def test_16_gib_external_weight_is_only_metadata(self):
        # No large tensor or sparse file is created. Only a protobuf is stored.
        w = numpy_helper.from_array(np.array([0], dtype="f"), "matrix")
        w.dims[:] = [65536, 65536]
        external(w, "absent.bin", 1 << 32, 1 << 34)
        model = graph(
            [node("Identity", ["matrix"], ["y"])],
            [],
            [port("y", FP, [65536, 65536])],
            [w],
        )
        self.model.write_bytes(model.SerializeToString())
        with patch.dict(os.environ, MTC_ONNXRUNTIME_LIBRARY=str(self.root / "absent")):
            self.call("convert", self.model, self.output, IGNORE)
            self.assertTrue(self.report("check", "lint", self.output, "--static")["passed"])
            self.assertEqual(references(self.output), references(self.model))
            self.assertLess(self.output.stat().st_size, 1024)
            self.assertFalse((self.root / "absent.bin").exists())
            packed = self.root / "impossible.onnx"
            error = self.call("convert", self.model, packed, status=2)
            self.assertIn("byte limit", error)
            self.assertFalse(packed.exists())
            for item in model.graph.initializer[0].external_data:
                if item.key == "offset":
                    item.value = str((1 << 63) - (1 << 34))
            self.model.write_bytes(model.SerializeToString())
            self.assertIn(
                "overflow", self.call("convert", self.model, packed, IGNORE, status=2)
            )
            self.assertFalse(packed.exists())

    def test_do_shape_inference_alias(self):
        for flag, target in [
            ("--shape-inference", self.output),
            ("--do-shape-inference", self.root / "alias.onnx"),
        ]:
            self.call("surgeon", "sanitize", self.baseline, "-o", target, flag, "--verify")
        self.assertEqual(self.output.read_bytes(), target.read_bytes())
