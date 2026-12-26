# SPDX-License-Identifier: Apache-2.0

"""Compare the synthetic feed generator with Polygraphy's NumPy backend."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from polygraphy.common import TensorMetadata
from polygraphy.comparator import DataLoader, StreamingDataLoader
from polygraphy.comparator.data_loader import DataLoaderCache
from polygraphy.json import load_json, save_json
from polygraphy.logger import G_LOGGER

from cli_support import EXAMPLES, invoke

SPEC = EXAMPLES / "inputs/metadata.json"


class InputGeneration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(G_LOGGER.verbosity(G_LOGGER.CRITICAL))
        self.work = Path(temp.name)
        self.path = self.work / "spec.json"
        self.inputs = self.work / "inputs.json"

    def spec(self, *tensors):
        self.path.write_text(json.dumps({"inputs": tensors}), encoding="utf8")
        return self.path

    def ok(self, *args):
        response = invoke("data", *args)
        self.assertEqual(response.returncode, 0, response.stderr + response.stdout)
        self.assertEqual(response.stderr, "")
        return response.stdout

    def assert_inputs(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual(list(a), list(b))
            for name in a:
                with self.subTest(name=name):
                    np.testing.assert_array_equal(a[name], b[name], strict=True)

    def test_exact_samples_and_draw_order(self):
        ranges = {
            "float32": (-1.5, 4.0),
            "float16": (0, 1),
            "float64": (-0.125, 0.125),
            "bool": (0, 1),
            "int8": (-124, 115),
            "uint8": (0, 255),
            "int16": (-32768, 32767),
            "uint16": (1, 49437),
            "int32": (-(2**31), 2**31 - 1),
            "uint32": (0, 2**32 - 1),
            "int64": (-(2**38), 2**36),
            "uint64": (3, 2**41),
        }
        metadata = TensorMetadata()
        specs = []
        args = []
        for name, (lo, hi) in ranges.items():
            metadata.add(name, np.dtype(name), (7, 193))
            specs.append({"name": name, "dtype": name, "shape": [7, 193]})
            args.extend(["--range-for", name, str(lo), str(hi)])
        metadata.add("empty", np.float32, (0, 3)).add("fixed", np.int64, (4,)).add(
            "tail", np.float64, ()
        )
        ranges["fixed"] = (77, 77)
        args.extend(["--range-for", "fixed", "77", "77"])
        self.spec(
            *specs,
            {"name": "empty", "dtype": "float32", "shape": [0, 3]},
            {"name": "fixed", "dtype": "int64", "shape": [4]},
            {"name": "tail", "dtype": "float64", "shape": []},
        )
        for seed in (0, 1, 2**32 - 3):
            with self.subTest(seed=seed):
                destination = self.work / f"{seed}.json"
                self.ok(
                    "generate",
                    self.path,
                    "-o",
                    destination,
                    "--iterations",
                    "3",
                    "--seed",
                    str(seed),
                    "--polygraphy",
                    *args,
                )
                loader = DataLoader(seed=seed, iterations=3, val_range=ranges)
                loader.input_metadata = metadata
                self.assert_inputs(load_json(str(destination)), loader)
                self.assertEqual(
                    self.ok("check", self.path, destination).strip(), "PASS inputs=3"
                )

    def test_dynamic_shapes_and_data_directories(self):
        directory = self.work / "stream"
        flags = [
            "--dim",
            "batch",
            "3",
            "--range-for",
            "tokens",
            "0",
            "30",
            "--iterations",
            "3",
            "--seed",
            "42",
        ]
        self.ok("generate", SPEC, "-o", directory, "--polygraphy", "--stream", *flags)
        self.ok("generate", SPEC, "-o", self.inputs, *flags)
        self.assertEqual(
            self.ok("check", SPEC, directory, self.inputs).strip(), "PASS inputs=6"
        )
        expected = DataLoader(seed=42, iterations=3, val_range={"tokens": (0, 30)})
        expected.input_metadata = (
            TensorMetadata()
            .add("tokens", np.int32, (3, 4))
            .add("mask", np.bool_, (3, 4))
            .add("scale", np.float32, ())
        )
        self.assert_inputs(StreamingDataLoader([str(directory)]), expected)
        self.ok("metadata", self.inputs, "--iteration", "2", "-o", self.path)
        self.ok("check", self.path, directory)
        inferred = json.loads(self.path.read_text(encoding="utf8"))
        self.assertEqual([item["shape"] for item in inferred["inputs"]], [[3, 4], [3, 4], []])
        other = self.work / "other.npz"
        self.ok(
            "generate", SPEC, "-o", other, "--shape", "mask", "2,4", "--values", "scale", "1.25"
        )
        self.ok("check", SPEC, other)
        with np.load(other) as feed:
            self.assertEqual(feed["tokens"].shape, (2, 4))
            self.assertEqual(float(feed["scale"]), 1.25)
        failure = invoke("data", "check", self.path, directory, other)
        self.assertEqual(failure.returncode, 1)
        self.assertIn("input=3", failure.stdout)
        self.assertIn("tokens", failure.stdout)

    def test_named_and_default_val_ranges_follow_numpy_with_port_names(self):
        specs = [
            ("x:0", "float32", [37]),
            ("ids:1", "int32", [7, 5]),
            ("weights", "float64", []),
            ("fixed", "uint8", [17]),
        ]
        self.spec(*(dict(name=name, dtype=dtype, shape=shape) for name, dtype, shape in specs))
        metadata = TensorMetadata()
        for name, dtype, shape in specs:
            metadata.add(name, np.dtype(dtype), tuple(shape))
        ranges = {"": (-0.125, 2.0), "ids:1": (-12, 3), "x:0": (1.25, 4.5), "fixed": (42, 42)}
        loader = DataLoader(seed=5, iterations=3, val_range=ranges)
        loader.input_metadata = metadata
        self.ok(
            "generate",
            self.path,
            "--iters",
            "3",
            "--seed",
            "5",
            "--val-range",
            "ids:1:[-12,3]",
            "[-0.125, 2e0]",
            "x:0:[1.25,4.5]",
            "--range-for",
            "fixed",
            "42",
            "42",
            "--data-loader-backend-module",
            "numpy",
            "--polygraphy",
            "-o",
            self.inputs,
        )
        self.assert_inputs(load_json(str(self.inputs)), loader)

    def test_fixed_shape_data_and_dynamic_fallback(self):
        self.spec(
            {"name": "x", "dtype": "float32", "shape": [None, -1], "max_shape": [2, 3]},
            {"name": "shape", "dtype": "int64", "shape": [2]},
            {"name": "aux", "dtype": "uint8", "shape": [-1]},
        )
        self.ok(
            "generate", self.path, "-o", self.inputs, "--values", "shape", "3,2", "--polygraphy"
        )
        row = load_json(str(self.inputs))[0]
        self.assertEqual(row["x"].shape, (2, 3))
        np.testing.assert_array_equal(row["shape"], [3, 2])
        self.assertEqual(row["aux"].shape, (1,))
        self.ok("check", self.path, self.inputs)

    def test_explicit_input_adaptation(self):
        original = [
            {"nchw": np.arange(24, dtype="float64").reshape(1, 2, 3, 4) + i} for i in range(3)
        ]
        save_json(original, str(self.inputs))
        spec = self.spec({"name": "pixels", "dtype": "float32", "shape": [-1, 2]})
        path = self.work / "pixels.json"
        flags = [
            "adapt",
            spec,
            self.inputs,
            "--map",
            "pixels",
            "nchw",
            "--transpose",
            "pixels",
            "0,2,3,1",
            "--cast",
            "--reshape",
            "--polygraphy",
            "-o",
            path,
        ]
        self.ok(*flags)
        rows = load_json(str(path))
        expected = [
            {"pixels": row["nchw"].transpose(0, 2, 3, 1).reshape(-1, 2).astype("float32")}
            for row in original
        ]
        self.assert_inputs(rows, expected)
        self.assert_inputs(load_json(str(self.inputs)), original)
        self.assertEqual(invoke("data", *flags).returncode, 2)
        cache = DataLoaderCache(original)
        cache.set_input_metadata(TensorMetadata().add("nchw", np.float32, (1, 2, 3, 4)))
        self.spec({"name": "nchw", "dtype": "float32", "shape": [1, 2, 3, 4]})
        output = self.work / "checked.json"
        self.ok("adapt", spec, self.inputs, "--cast", "--polygraphy", "-o", output)
        self.assert_inputs(load_json(str(output)), [cache[i] for i in range(len(cache))])

    def test_invalid_adaptations(self):
        source = self.work / "input.npz"
        np.savez(source, raw=np.array([0, 1.5, 2, 3], dtype="float64"))
        output = self.work / "out.json"
        self.spec({"name": "x", "dtype": "int32", "shape": [2, 2]})
        for flags in (
            [],
            ["--cast", "--reshape"],
            ["--map", "x", "raw", "--cast", "--reshape"],
            ["--map", "x", "raw", "--transpose", "x", "1,0"],
        ):
            with self.subTest(flags=flags):
                self.assertEqual(
                    invoke("data", "adapt", self.path, source, "-o", output, *flags).returncode,
                    2,
                )
                self.assertFalse(output.exists())
        np.savez(source, raw=np.array([1e10], dtype="float64"))
        for dtype in ("float16", "int32", "uint8", "bool"):
            self.spec({"name": "raw", "dtype": dtype, "shape": [1]})
            self.assertEqual(
                invoke("data", "adapt", self.path, source, "-o", output, "--cast").returncode, 2
            )
        self.spec(
            {"name": "raw", "dtype": "float64", "shape": [1]},
            {"name": "b", "dtype": "float64", "shape": [1]},
        )
        self.assertEqual(
            invoke(
                "data", "adapt", self.path, source, "-o", output, "--map", "b", "raw"
            ).returncode,
            2,
        )
        self.assertFalse(output.exists())

    def test_input_errors_never_create_the_output(self):
        for flags in (
            ("--iterations", "0"),
            ("--iterations", "2", "--iters", "1"),
            ("--data-loader-backend-module", "gpu"),
            ("--data-loader-backend-module", "torch", "--data-loader-backend-module", "numpy"),
            ("--val-range",),
            ("--val-range", "[-1]"),
            ("--val-range", "[0,1,2]"),
            ("--val-range", "tokens:[5,3]"),
            ("--val-range", "tokens:[0,inf]"),
            ("--val-range", ":[0,1]"),
            ("--val-range", "[0,1]", "[0,1]"),
            ("--range", "0", "1", "--val-range", "[1,2]"),
            ("--val-range", "tokens:[0,1]", "--range-for", "tokens", "1", "2"),
            ("--val-range", "tokens:[0,1]", "tokens:[1,2]"),
            ("--val-range", "missing:[0,1]"),
            ("--seed", "-1"),
            ("--seed", "4294967296"),
            ("--seed", "4294967295", "--iterations", "2"),
            ("--dim", "batch", "9"),
            ("--shape", "mask", "2,4", "--shape", "tokens", "3,4"),
            ("--range-for", "tokens", "5", "1"),
            ("--range-for", "tokens", "2.5", "3"),
            ("--range-for", "unknown", "0", "1"),
            ("--range-for", "mask", "-1", "0"),
            ("--range", "NaN", "1"),
            ("--dim", "missing", "2"),
            ("--values", "mask", "1,0"),
            ("--values", "scale", "1", "--range-for", "scale", "0", "1"),
            ("--shape", "tokens", "1,-1"),
            ("--values", "scale", "1,2"),
        ):
            with self.subTest(flags=flags):
                result = invoke("data", "generate", SPEC, "-o", self.inputs, *flags)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.inputs.exists())
        for change in (
            {"shape": [2.5]},
            {"shape": [-2]},
            {"shape": [" "]},
            {"shape": [True]},
            {"shape": [2147483647, 3]},
            {"dtype": "object"},
            {"name": ""},
            {"min_shape": [2]},
            {"shape": [-1], "min_shape": [3], "max_shape": [2]},
            {"max_shape": []},
        ):
            with self.subTest(change=change):
                self.spec({"name": "x", "dtype": "float32", "shape": [1], **change})
                self.assertEqual(
                    invoke("data", "generate", self.path, "-o", self.inputs).returncode, 2
                )
                self.assertFalse(self.inputs.exists())


if __name__ == "__main__":
    unittest.main()
