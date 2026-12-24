# SPDX-License-Identifier: Apache-2.0
"""Exercise the CUDA registration policy without allocating device memory."""

import unittest
from unittest.mock import Mock

from cuda.bindings.runtime import cudaError_t

from backend.tensorrt_rtx.runner import RegisteredRegion


class Registration(unittest.TestCase):
    def setUp(self):
        self.api = Mock(cudaError_t=cudaError_t)
        self.api.cudaHostRegister.return_value = (cudaError_t.cudaSuccess,)
        self.api.cudaHostUnregister.return_value = (cudaError_t.cudaSuccess,)
        self.region = RegisteredRegion(self.api)
        self.shared = memoryview(bytearray(8 << 20))

    def test_registration_stays_within_one_window(self):
        def prepare(size):
            self.region.prepare(self.shared, 4 << 20, size)

        prepare(32768)
        self.api.cudaHostRegister.assert_not_called()
        prepare(262145)
        self.assertEqual(self.region.size, 524288)
        prepare(524288)
        self.api.cudaHostRegister.assert_called_once()
        prepare(4 << 20)
        self.assertEqual(self.region.size, 4 << 20)
        self.api.cudaHostUnregister.assert_called_once()
        prepare((4 << 20) + 1)
        self.assertFalse(self.region.address)
        self.region.close()
        self.assertEqual(self.api.cudaHostUnregister.call_count, 2)
        self.assertEqual(self.api.cudaHostRegister.call_count, 2)

    def test_optional_registration_and_unexpected_cuda_errors(self):
        self.api.cudaHostRegister.return_value = (cudaError_t.cudaErrorNotSupported,)
        for _ in range(3):
            self.region.prepare(self.shared, 0, 1 << 20)
        self.api.cudaHostRegister.assert_called_once()
        self.assertFalse(self.region.address)
        self.api.cudaHostRegister.return_value = (cudaError_t.cudaErrorLaunchFailure,)
        with self.assertRaisesRegex(RuntimeError, "CUDA error"):
            RegisteredRegion(self.api).prepare(self.shared, 0, 1 << 20)
