# SPDX-License-Identifier: Apache-2.0
"""Exercise the MoonBit CUDA package via a CPU double, without a driver."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cli_support import CLI, ROOT, invoke


class CudaRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.library = temp / "libfake_cuda.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                ROOT / "tests/native/fake_cuda.c",
                "-o",
                cls.library,
            ],
            check=True,
            timeout=45,
        )

    def test_explicit_runtime_and_deferred_copies(self):
        with patch.dict(os.environ, MTC_CUDA_RUNTIME=str(self.library)):
            for options in [["--json", "--cuda"], ["--cuda", "--json"]]:
                proc = invoke("inspect", "runtime", *options)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(
                    json.loads(proc.stdout),
                    {"runtime_version": 12040, "driver_version": 13000, "device_count": 2},
                )
            output = invoke("inspect", "runtime", "--cuda")
            self.assertIn("CUDA runtime 12040", output.stdout)
            example = CLI.parents[2] / "examples/cuda/cuda.exe"
            sample = json.loads(subprocess.check_output([example], timeout=20))
            self.assertEqual(
                sample["device"], {"index": 0, "compute_major": 8, "compute_minor": 9}
            )
            self.assertTrue(sample["reused"])
            self.assertEqual(sample["capacity"], 32)
            self.assertEqual(sample["tail"], [0] * 7 + [128])
            self.assertEqual(sample["bytes"], [255] * 7 + [127] + sample["tail"])
            self.assertEqual(sample["empty"], 0)
            bench = CLI.parents[2] / "benchmarks/benchmarks.exe"
            times = json.loads(subprocess.check_output([bench, "257", "2", "cuda"], timeout=20))
            self.assertEqual({k: len(v) for k, v in times.items()}, {"sync": 2, "stream": 2})

    def test_runtime_validation_and_optional_loading(self):
        with patch.dict(os.environ, MTC_CUDA_RUNTIME=str(self.library.with_name("missing.so"))):
            self.assertEqual(invoke("--help").returncode, 0)
            failed = invoke("inspect", "runtime", "--cuda")
            self.assertEqual(failed.returncode, 2)
            self.assertIn("cannot load CUDA runtime", failed.stderr)
            for flag in ["--cuda", "--trt", "--rtx", "--device", "--json"]:
                result = invoke("inspect", "runtime", "--cuda", "--json", flag)
                self.assertEqual(result.returncode, 2, flag)
                self.assertNotIn("cannot load CUDA runtime", result.stderr)
            # A loadable shared object lacking CUDA symbols must fail cleanly.
            os.environ["MTC_CUDA_RUNTIME"] = "libm.so.6"
            failed = invoke("inspect", "runtime", "--cuda")
            self.assertEqual(failed.returncode, 2)
            self.assertIn("missing CUDA runtime symbol", failed.stderr)
