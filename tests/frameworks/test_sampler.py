# SPDX-License-Identifier: Apache-2.0
"""Compare the native CPU draw order against independent framework implementations."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fw_support import CLI, invoke


class TorchSampling(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def generate(self, specs, seed, iterations):
        path = self.root / "input metadata.json"
        inputs = []
        flags = []
        for name, dtype, shape, low, high in specs:
            inputs.append(dict(name=name, dtype=dtype, shape=shape))
            flags.append(f"{name}:[{low},{high}]")
        path.write_text(json.dumps({"inputs": inputs}))
        dest = self.root / f"feeds-{seed}.json"
        invoke(
            CLI,
            "data",
            "generate",
            path,
            "--val-range",
            *flags,
            "--seed",
            str(seed),
            "--iters",
            str(iterations),
            "--data-loader-backend-module",
            "torch",
            "-o",
            dest,
        )
        rows = json.loads(dest.read_text())["inputs"]
        self.assertEqual(len(rows), iterations)
        for row in rows:
            for spec, tensor in zip(specs, row["tensors"], strict=True):
                for key, actual in zip(("name", "dtype", "shape"), spec[:3], strict=True):
                    self.assertEqual(tensor[key], actual)
        return rows

    def test_polygraphy_torch_loader_with_interleaved_precisions(self):
        from polygraphy.common import TensorMetadata
        from polygraphy.comparator import DataLoader
        from polygraphy.datatype import DataType

        # A singleton interval still advances the stream. The exact 2**28
        # interval switches to a pair of words per value in the CPU sampler.
        specs = [
            ("float:0", "float32", [623], -3.25, 4.5),
            ("split", "float64", [1], 5, 6),
            ("i8", "int8", [3, 5], -128, 127),
            ("u8", "uint8", [13], 5, 51),
            ("zero", "int16", [97], 33, 33),
            ("small", "int32", [47], 1, 2**28 - 1),
            ("boundary", "int32", [79], 1, 2**28),
            ("large", "int64", [9, 7], -(2**41), 2**45),
            ("half", "float16", [8193], 0, 1),
            ("bf", "bfloat16", [4097], 0, 1),
            ("empty", "float32", [0, 2], 0, 1),
            ("tail", "float64", [], 0, 1),
        ]
        metadata = TensorMetadata()
        ranges = {}
        for name, dtype, shape, low, high in specs:
            metadata.add(name, getattr(DataType, dtype.upper()), tuple(shape))
            ranges[name] = (low, high)
        for seed in (0, 1, 2**32 - 2):
            loader = DataLoader(
                seed=seed, iterations=2, val_range=ranges, data_loader_backend_module="torch"
            )
            loader.input_metadata = metadata
            for index, row in enumerate(self.generate(specs, seed, 2)):
                expected = loader[index]
                for tensor in row["tensors"]:
                    name = tensor["name"]
                    with self.subTest(seed=seed, iteration=index, name=name):
                        actual = np.asarray(tensor["data"]).reshape(tensor["shape"])
                        np.testing.assert_array_equal(actual, expected[name].double().numpy())

    def test_additional_unsigned_types_and_bool_match_torch_directly(self):
        import torch

        specs = [
            ("bit", "bool", [613], 0, 1),
            ("short", "uint16", [51], 0, 65535),
            ("word", "uint32", [53], 0, 2**32 - 1),
            ("wide", "uint64", [37], 2**42 - 5, 2**43),
            ("end", "int64", [4], -(2**53 - 1), 2**53 - 1),
        ]
        for index, row in enumerate(self.generate(specs, 72, 3)):
            generator = torch.Generator().manual_seed(72 + index)
            for spec, tensor in zip(specs, row["tensors"], strict=True):
                name, dtype, shape, low, high = spec
                values = torch.randint(
                    low, high + 1, shape, generator=generator, dtype=getattr(torch, dtype)
                )
                with self.subTest(iteration=index, name=name):
                    self.assertEqual(tensor["data"], values.tolist())
