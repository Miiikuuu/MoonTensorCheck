# SPDX-License-Identifier: Apache-2.0

"""Check conversion and real I/O of external ONNX initializer slices."""

import shutil

import numpy as np
import onnx
from graph_support import FP, GraphCase, execute, graph, node, polygraphy, port
from onnx import external_data_helper, helper, numpy_helper


def external(w, location, offset=None, length=None):
    external_data_helper.set_external_data(w, location=location, offset=offset, length=length)
    w.ClearField("raw_data")


def two_weights():
    a = np.arange(12, dtype="f").reshape(4, 3)
    b = np.arange(3, dtype="f")
    return graph(
        [node("MatMul", ["x", "w"], ["y"]), node("Add", ["y", "bias"], ["z"])],
        [port("x", FP, ["batch", 4])],
        [port("z", FP, ["batch", 3])],
        [numpy_helper.from_array(a, "w"), numpy_helper.from_array(b, "bias")],
    )


class ExternalWeights(GraphCase):
    def split(self, source, *, threshold="0", name="weights.bin", output=None):
        out = output or self.output
        self.call(
            "convert",
            source,
            "-o",
            out,
            "--save-external-data",
            name,
            "--external-data-size-threshold",
            threshold,
            "--verify",
        )
        onnx.checker.check_model(out, full_check=True)
        return onnx.load(out, load_external_data=False)

    def test_sizes_offsets_and_relocation_with_exact_execution(self):
        m = two_weights()
        self.save(m)
        split = self.split(self.model)
        self.assertEqual(
            [dict((p.key, p.value) for p in t.external_data) for t in split.graph.initializer],
            [
                {"location": "weights.bin", "offset": "0", "length": "48"},
                {"location": "weights.bin", "offset": "48", "length": "12"},
            ],
        )
        weights = self.root / "weights.bin"
        self.assertEqual(
            weights.read_bytes(), b"".join(t.raw_data for t in m.graph.initializer)
        )
        feed = {"x": np.arange(28, dtype="f").reshape(7, 4)}
        expected = execute(self.model, feed)[0]
        np.testing.assert_array_equal(execute(self.output, feed)[0], expected, strict=True)
        archive = self.root / "weights"
        archive.mkdir()
        shutil.move(weights, archive / weights.name)
        static = self.report("inspect", "model", self.output, "--graph")
        self.assertEqual(static["initializers"][0]["external_data"], "weights.bin")
        info = self.report(
            "inspect", "model", self.output, "--show", "weights", "--external-data-dir", archive
        )
        self.assertEqual(info["weights"][0]["data"], list(range(12)))
        embedded = self.root / "repacked.onnx"
        self.call("convert", self.output, embedded, "--external-data-dir", archive, "--verify")
        onnx.checker.check_model(embedded, full_check=True)
        self.assertTrue(
            all(
                t.raw_data and not t.external_data
                for t in onnx.load(embedded, load_external_data=False).graph.initializer
            )
        )
        np.testing.assert_array_equal(execute(embedded, feed)[0], expected, strict=True)
        self.call(
            "run",
            self.output,
            self.model,
            "--threads",
            "1",
            "--ext",
            archive,
            "--onnx-outputs",
            "mark",
            "all",
            "--iterations",
            "3",
            "--atol",
            "0",
            "--rtol",
            "0",
        )

    def test_threshold_boundaries_and_shape_control(self):
        self.save(two_weights())
        m = self.split(self.model, threshold="48")
        self.assertEqual([w.data_location for w in m.graph.initializer], [1, 0])
        tiny = self.root / "tiny.onnx"
        self.split(self.model, threshold="1K", name="empty.bin", output=tiny)
        self.assertFalse((self.root / "empty.bin").exists())
        self.assertEqual(tiny.read_bytes(), self.model.read_bytes())
        protected = self.root / "shape.onnx"
        m = self.split(self.baseline, name="parts.bin", output=protected)
        self.assertEqual([w.data_location for w in m.graph.initializer], [1, 0])
        self.call(
            "run", self.baseline, protected, "--threads", "1", "--rtol", "0", "--atol", "0"
        )
        self.call(
            "surgeon",
            "extract",
            self.output,
            "--outputs",
            "y",
            "--verify",
            "-o",
            self.root / "extracted.onnx",
            "--save-external-data",
            "--external-data-size-threshold",
            "0",
        )
        self.assertEqual((self.root / "extracted.onnx.data").stat().st_size, 48)

    def test_onnx_and_polygraphy_files_can_be_repacked(self):
        source = self.save(two_weights())
        ref = self.root / "oracle.onnx"
        proc = polygraphy(
            "convert",
            source,
            "--convert-to",
            "onnx",
            "-o",
            ref,
            "--save-external-data",
            "oracle.bin",
            "--external-data-size-threshold",
            "0",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertTrue((self.root / "oracle.bin").exists())
        self.call("convert", ref, "-o", self.output, "--convert-to", "onnx", "--verify")
        self.call(
            "run", ref, self.output, source, "--threads", "1", "--rtol", "0", "--atol", "0"
        )

    def test_external_attributes_and_nested_graphs_use_positional_identity(self):
        def branch(value, label):
            data = numpy_helper.from_array(np.array([value, value + 1], dtype="f"), "w")
            (self.root / f"{label}.bin").write_bytes(b"prefix" + data.raw_data)
            external(data, f"{label}.bin", 6)
            return helper.make_graph(
                [node("Constant", [], ["answer"], value=data)],
                label,
                [],
                [port("answer", FP, [2])],
            )

        m = graph(
            [
                node(
                    "If",
                    ["cond"],
                    ["out"],
                    then_branch=branch(4, "yes"),
                    else_branch=branch(7, "no"),
                )
            ],
            [port("cond", onnx.TensorProto.BOOL, [])],
            [port("out", FP, [2])],
        )
        self.model.write_bytes(m.SerializeToString())
        self.call("convert", self.model, "-o", self.output, "--verify")
        for label in ("no", "yes"):
            (self.root / f"{label}.bin").unlink()
        onnx.checker.check_model(self.output, full_check=True)
        for cond, value in [(True, 4), (False, 7)]:
            actual = execute(self.output, {"cond": np.array(cond)})[0]
            np.testing.assert_array_equal(actual, [value, value + 1])

    def test_64_bit_offset_does_not_read_the_whole_file(self):
        m = two_weights()
        w = m.graph.initializer[0]
        offset = (1 << 31) + 19
        with (self.root / "sparse.bin").open("wb") as fp:
            fp.seek(offset)
            fp.write(w.raw_data)
        original = w.raw_data
        external(w, "sparse.bin", offset, len(original))
        self.model.write_bytes(m.SerializeToString())
        self.call("convert", self.model, self.output)
        self.assertEqual(onnx.load(self.output).graph.initializer[0].raw_data, original)

    def test_missing_short_malformed_and_nonlocal_references_are_rejected(self):
        (self.root / "short.bin").write_bytes(b"x" * 47)
        (self.root / "ok.bin").write_bytes(b"x" * 64)
        (self.root / "alias.bin").symlink_to("ok.bin")
        for location, offset, length in [
            ("short.bin", 0, 48),
            ("ok.bin", 1, 47),
            ("ok.bin", 1, -1),
            ("ok.bin", -1, 48),
            ("ok.bin", 1 << 63, 48),
            ("ok.bin", (1 << 63) - 1, 48),
            ("absent.bin", 0, None),
            ("alias.bin", 0, 48),
            ("../ok.bin", 0, 48),
            ("sub/../ok.bin", 0, 48),
            (str(self.root / "ok.bin"), 0, 48),
            ("C:\\ok.bin", 0, 48),
        ]:
            with self.subTest(location=location, offset=offset, length=length):
                m = two_weights()
                w = m.graph.initializer[0]
                # Write corrupt metadata directly to exercise the native validation.
                external(w, "ok.bin", 0, 48)
                for item in w.external_data:
                    if item.key == "location":
                        item.value = location
                    if item.key == "offset":
                        item.value = str(offset)
                    if item.key == "length" and length is not None:
                        item.value = str(length)
                self.model.write_bytes(m.SerializeToString())
                self.call("convert", self.model, self.output, status=2)
                self.assertFalse(self.output.exists())

    def test_destinations_are_exclusive_and_partial_files_are_removed(self):
        self.save(two_weights())
        dest = self.root / "existing.bin"
        dest.write_bytes(b"unrelated")
        for name in ["existing.bin", "out.onnx", "../file.bin", "nested/data.bin"]:
            self.call(
                "convert",
                self.model,
                "-o",
                self.output,
                "--save-external-data",
                name,
                "--external-data-size-threshold",
                "0",
                status=2,
            )
            self.assertFalse(self.output.exists())
            self.assertEqual(dest.read_bytes(), b"unrelated")
        self.output.write_bytes(b"keep")
        self.call(
            "convert",
            self.model,
            "-o",
            self.output,
            "--save-external-data",
            "new.bin",
            "--external-data-size-threshold",
            "0",
            status=2,
        )
        self.assertFalse((self.root / "new.bin").exists())
        self.assertEqual(self.output.read_bytes(), b"keep")
