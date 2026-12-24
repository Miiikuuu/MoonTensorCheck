# SPDX-License-Identifier: Apache-2.0
"""Check packed transport with no optional SDK or framework."""

import socket
import sys
import unittest
from unittest.mock import Mock

import numpy as np

from internal.worker.worker import (
    SHARED_FLAG,
    OutputWindow,
    frame_size,
    receive,
    write_outputs,
)


@unittest.skipUnless(sys.byteorder == "little", "in-place byte order")
class OutputFrames(unittest.TestCase):
    def setUp(self):
        self.shared = memoryview(bytearray(160 << 10))
        self.window = OutputWindow(self.shared, 0)

    def allocate(self, name, size):
        return self.window.allocate(name, (size,), np.dtype("uint8"), size, np)

    def test_odd_sizes_and_overflow(self):
        rows = {
            name: self.allocate(name, size)
            for name, size in [
                ("short", 3),
                ("left", 32769),
                ("right", 32768),
                ("overflow", 32768),
            ]
        }
        for index, arr in enumerate(rows.values(), start=1):
            arr.fill(index)
        self.assertEqual(list(self.window.arrays), ["left", "right"])
        tx, rx = socket.socketpair()
        with tx, rx:
            tx.settimeout(1)
            rx.settimeout(1)
            write_outputs(tx, rows, 0.1, np, self.shared, self.window)
            self.assertIn(b"outputs", receive(rx, 1024))
            self.assertEqual(receive(rx, 4), b"\x01" * 3)
            self.assertEqual(frame_size(rx), 32769 | SHARED_FLAG)
            self.assertEqual(frame_size(rx), 32768 | SHARED_FLAG)
            self.assertEqual(receive(rx, 32768), b"\x04" * 32768)
        start = len(self.shared) // 2
        self.assertEqual(self.shared[start : start + 32769], b"\x02" * 32769)
        start += 32832
        self.assertEqual(self.shared[start : start + 32768], b"\x03" * 32768)

    def test_reordered_or_replaced_borrowed_buffers_fail_before_writing(self):
        for replace in [True, False]:
            a = self.allocate("a", 32768)
            b = self.allocate("b", 32768)
            rows = {"a": a.copy(), "b": b} if replace else {"b": b, "a": a}
            tx = Mock()
            with self.assertRaisesRegex(RuntimeError, "shared output binding changed"):
                write_outputs(tx, rows, 0, np, self.shared, self.window)
            tx.sendall.assert_not_called()
            self.window = OutputWindow(self.shared, 0)
