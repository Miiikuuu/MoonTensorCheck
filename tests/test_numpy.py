# SPDX-License-Identifier: Apache-2.0

"""Binary interchange with real NumPy writers and readers."""

import io
import json
import struct
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

import numpy as np

from cli_support import EXAMPLES, invoke


def npy_bytes(x, version=None):
    stream = io.BytesIO()
    np.lib.format.write_array(stream, x, version=version, allow_pickle=False)
    return stream.getvalue()


def header(text, data=b""):
    content = text.encode("ascii") + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(content)) + content + data


class NumpyInterop(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dir = Path(work.name)

    def run_ok(self, *args):
        result = invoke(*args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        return result

    def test_versions_endianness_and_layouts(self):
        x = np.arange(120).reshape(2, 3, 4, 5) - 60
        for i, code in enumerate(
            ("?", "i1", "i2", "i4", "i8", "u1", "u2", "u4", "u8", "f2", "f4", "f8")
        ):
            for order in ("<", ">"):
                for column_major in (True, False):
                    dtype = np.dtype(order + code)
                    a = np.array(
                        np.abs(x) if dtype.kind == "u" else x,
                        dtype=dtype,
                        order="F" if column_major else "C",
                    )
                    version = ((i + int(column_major)) % 3 + 1, 0)
                    with self.subTest(
                        dtype=dtype, order=order, column_major=column_major, version=version
                    ):
                        source = self.dir / "input.npy"
                        source.write_bytes(npy_bytes(a, version))
                        path = self.dir / f"{i}-{ord(order)}-{column_major}.npy"
                        self.run_ok("convert", source, path)
                        restored = np.load(path, allow_pickle=False)
                        self.assertEqual(restored.dtype, a.dtype.newbyteorder("<"))
                        self.assertTrue(restored.flags.c_contiguous)
                        np.testing.assert_array_equal(a, restored)

    def test_stored_and_deflated_members(self):
        values = {
            "block/层": np.asfortranarray(np.arange(24).astype(">f4").reshape(2, 3, 4)),
            "flags": np.array([False, True]),
            "signed": np.array([-(2**53 - 1), 0, 2**53 - 1], dtype=np.int64),
            "empty": np.empty((2, 0, 5), dtype=np.uint16),
            "scalar": np.array(2.0, dtype=np.float16),
            "special": np.array([np.nan, -np.inf, np.inf, 0.0, -0.0]),
            "repeated": np.tile(np.array([1, 2, 3, 4], dtype=np.int8), 4096),
        }
        for compressed in (True, False):
            with self.subTest(compressed=compressed):
                source = self.dir / f"in-{compressed}.npz"
                dest = self.dir / f"out-{compressed}.npz"
                save = np.savez_compressed if compressed else np.savez
                save(source, **values)
                self.run_ok("convert", source, dest, *([] if compressed else ["--store"]))
                with np.load(dest, allow_pickle=False) as out:
                    self.assertEqual(out.files, list(values))
                    for key, a in values.items():
                        np.testing.assert_array_equal(out[key], a)
                        self.assertEqual(out[key].dtype, a.dtype.newbyteorder("<"))
                    np.testing.assert_array_equal(
                        np.signbit(out["special"][1:]), np.signbit(values["special"][1:])
                    )
                with zipfile.ZipFile(dest) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertEqual(
                        archive.getinfo("repeated.npy").compress_type,
                        zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED,
                    )
                report = invoke("--validate", source, "--json")
                self.assertEqual(report.returncode, 1, report.stderr)
                self.assertEqual(json.loads(report.stdout)["first_failure"], "special")

    def test_json_and_binary_cli(self):
        source = EXAMPLES / "ranking" / "reference.json"
        dest = self.dir / "scores.npz"
        self.run_ok("convert", source, dest)
        self.run_ok(source, dest, "--atol", "0", "--rtol", "0")
        single = self.dir / "scores.npy"
        self.run_ok("convert", dest, single, "--name", "logits")
        second = self.dir / "out.json"
        self.run_ok("convert", single, second, "--name", "logits")
        self.run_ok(source, second)
        first = invoke(single, single, "--json")
        self.assertEqual(json.loads(first.stdout)["checks"][0]["name"], "array")
        self.assertEqual(invoke("convert", single, second).returncode, 2)
        self.run_ok(source, second)
        for args in (
            (EXAMPLES / "layers" / "fp32.json", self.dir / "bad.npy"),
            (dest, self.dir / "bad.npy", "--name", "typo"),
            (source, self.dir / "bad.dat"),
            (source, self.dir / "bad.npy", "--store"),
            (source, self.dir / "bad.npy", "--name"),
        ):
            self.assertEqual(invoke("convert", *args).returncode, 2)

    def test_bad_npy_inputs(self):
        good = npy_bytes(np.array([1.0]))
        template = "{'descr': '<f8', 'shape': (1,), 'fortran_order': False, }"
        changes = [
            ("<f8", "|O8"),
            ("<f8", "<c8"),
            ("<f8", "<V8"),
            ("(1,)", "(-1,)"),
            ("(1,)", "(1)"),
            ("(1,)", "(50000,50000)"),
            ("(1,)", "(2147483648,)"),
            ("(1,)", "(0,-1)"),
            ("False", "1"),
            ("False", "TrueFalse"),
            ("False", "False,'shape':(1,)"),
            ("False", "False,'extra':0"),
            ("<f8", "<f4"),
            ("'shape'", "1"),
            ("(1,)", "(1," * 70 + ")" * 70),
            ("(1,)", "(1," + "1," * 64 + ")"),
        ]
        invalid = [
            b"",
            b"not a tensor",
            good[:-1],
            good + b"x",
            good[:6] + b"\x04" + good[7:],
            npy_bytes(np.array([2**53 + 1], dtype=np.int64)),
            npy_bytes(np.array([2**64 - 1], dtype=np.uint64)),
            npy_bytes(np.array(["test"])),
            npy_bytes(np.array([1j])),
            npy_bytes(np.array([(2,)], dtype=[("x", "i4")])),
            header(template + " garbage", b"\0" * 8),
            *[header(template.replace(a, b), b"\0" * 8) for a, b in changes],
        ]
        path = self.dir / "bad.npy"
        for index, payload in enumerate(invalid):
            with self.subTest(index=index):
                path.write_bytes(payload)
                result = invoke("--validate", path)
                self.assertEqual(result.returncode, 2, (index, result.stdout, result.stderr))
                self.assertIn(str(path), result.stderr)

    def test_bad_archives(self):
        good = npy_bytes(np.array(3))
        p = self.dir / "archive.npz"
        for entries in (
            [],
            [("member", good)],
            [(".npy", good)],
            [("x.npy", good), ("x.npy", good)],
            [("bad.npy", b"corrupt")],
        ):
            with self.subTest(entries=len(entries)), warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(p, "w") as archive:
                    for key, data in entries:
                        archive.writestr(key, data)
                self.assertEqual(invoke("--validate", p).returncode, 2)
        np.savez(p, x=np.ones(5))
        corrupted = bytearray(p.read_bytes())
        corrupted[corrupted.index(b"\x93NUMPY") + 16] ^= 1
        p.write_bytes(corrupted)
        self.assertEqual(invoke("--validate", p).returncode, 2)

    def test_direct_binary16_rounding(self):
        rng = np.random.default_rng(87)
        numbers = rng.uniform(-65000, 65000, 2048).tolist()
        numbers.extend(
            [1.00048828125, 1.0004882812500002, 1.00146484375, 65519, 65520, 2**-25, 2**-24]
        )
        path = self.dir / "floats.json"
        path.write_text(
            json.dumps(
                {
                    "tensors": [
                        {
                            "name": "x",
                            "shape": [len(numbers)],
                            "dtype": "float16",
                            "data": numbers,
                        }
                    ]
                }
            ),
            encoding="utf8",
        )
        out = self.dir / "values.npy"
        self.run_ok("convert", path, out)
        with np.errstate(over="ignore"):
            reference = np.array(numbers, dtype=np.float64).astype("f2")
        np.testing.assert_array_equal(
            np.load(out, allow_pickle=False).view("u2"), reference.view("u2")
        )


if __name__ == "__main__":
    unittest.main()
