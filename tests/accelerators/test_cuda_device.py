# SPDX-License-Identifier: Apache-2.0
"""Check packed copies against Polygraphy and the installed CUDA bindings."""

import ctypes
import json
import os
import unittest
from unittest.mock import patch

import numpy as np
from cuda.bindings import runtime
from polygraphy import cuda
from polygraphy.datatype import DataType
from polygraphy.logger import G_LOGGER
from trt_support import invoke, report

from cli_support import CLI


class DeviceMemory(unittest.TestCase):
    def test_runtime(self):
        # Python CUDA bindings can include a different runtime version than
        # the shared library loaded by Polygraphy. Compare the same library.
        library = cuda.wrapper().handle
        value = ctypes.c_int()
        self.assertEqual(library.cudaRuntimeGetVersion(ctypes.byref(value)), 0)
        with patch.dict(os.environ, MTC_CUDA_RUNTIME=library._name):
            info = report("inspect", "runtime", "--cuda")
        self.assertEqual(info["runtime_version"], value.value)
        for field, function in [
            ("device_count", runtime.cudaGetDeviceCount),
            ("driver_version", runtime.cudaDriverGetVersion),
        ]:
            error, value = function()
            self.assertEqual(error, runtime.cudaError_t.cudaSuccess)
            self.assertEqual(info[field], value)
        self.assertGreater(info["device_count"], 0)

    def test_device_array_and_stream(self):
        example = CLI.parents[2] / "examples/cuda/cuda.exe"
        host = json.loads(invoke(example).stdout)
        self.assertEqual(host["pinned_bytes"], 32)
        direct = json.loads(invoke(example, "--pageable").stdout)
        self.assertEqual(direct, {**host, "pinned_bytes": 0})
        limits = np.iinfo(np.int64)
        source = np.array([limits.max, limits.min], dtype=np.int64)
        with (
            G_LOGGER.verbosity(G_LOGGER.CRITICAL),
            cuda.DeviceArray((4,), dtype=DataType.INT64) as buf,
            cuda.Stream() as stream,
        ):
            address = buf.ptr
            buf.resize((2,))
            self.assertEqual(host["reused"], address == buf.ptr)
            self.assertEqual(host["capacity"], buf.allocated_nbytes)
            buf.copy_from(source)
            view = buf.view(shape=(16,), dtype=DataType.UINT8)
            self.assertEqual(host["tail"], view.numpy()[8:].tolist())
            buf.copy_from(source, stream=stream)
            output = buf.copy_to(np.empty_like(source), stream=stream)
            stream.synchronize()
            self.assertEqual(host["bytes"], output.view(np.uint8).tolist())
            np.testing.assert_array_equal(source, output)
            buf.resize((0,))
            self.assertEqual(host["empty"], buf.nbytes)
