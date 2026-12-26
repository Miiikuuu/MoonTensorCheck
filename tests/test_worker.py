# SPDX-License-Identifier: Apache-2.0
"""Check packed transport with no optional SDK or framework."""

import socket
import subprocess
import sys
import unittest
from unittest.mock import Mock

import numpy as np

from internal.worker.worker import (
    HEADER,
    SHARED_FLAG,
    OutputWindow,
    activate,
    document,
    frame_size,
    receive,
    send,
    write_outputs,
)


@unittest.skipUnless(sys.platform == "linux", "Linux parent-death signal")
class RunnerLifetime(unittest.TestCase):
    def test_only_isolated_workers_bind_their_lifetime_to_the_runner(self):
        # Run the signal check in a disposable interpreter, never in the
        # unittest process or a concurrent test.
        probe = """
import ctypes, os, signal, socket
from internal.worker.worker import bind_runner_lifetime
libc = ctypes.CDLL(None)
parent_signal = ctypes.c_int()
def current():
    assert libc.prctl(2, ctypes.byref(parent_signal), 0, 0, 0) == 0
    return parent_signal.value
os.environ.pop("_MTC_ISOLATED_RUNNER", None)
left, right = socket.socketpair()
with left, right:
    before = current()
    bind_runner_lifetime(left)
    assert current() == before
    os.environ["_MTC_ISOLATED_RUNNER"] = "1"
    bind_runner_lifetime(left)
    assert current() == signal.SIGKILL
    assert "_MTC_ISOLATED_RUNNER" not in os.environ
    right.close()
    os.environ["_MTC_ISOLATED_RUNNER"] = "1"
    try:
        bind_runner_lifetime(left)
    except EOFError:
        pass
    else:
        raise AssertionError("expected a closed runner")
"""
        subprocess.run([sys.executable, "-c", probe], check=True, timeout=10)


class Activation(unittest.TestCase):
    def test_binary_attachments_on_both_transports(self):
        tx, rx = socket.socketpair()
        with tx, rx:
            tx.settimeout(1)
            rx.settimeout(1)
            shared = memoryview(bytearray(128 << 10))
            shared[:32769] = b"x" * 32769
            config = {"path": "/example"}
            document(tx, {"config": config, "__mtc_blobs__": [0, 32769, 5]})
            send(tx, b"")
            tx.sendall(HEADER.pack(SHARED_FLAG | 32769))
            send(tx, b"small")
            info, blobs = activate(rx, shared, np, lambda info, blobs: (info, blobs))
            self.assertEqual(info, config)
            self.assertEqual([x.tobytes() for x in blobs], [b"", b"x" * 32769, b"small"])
            self.assertTrue(np.shares_memory(blobs[1], np.frombuffer(shared, np.uint8)))
            document(tx, config)
            self.assertEqual(activate(rx, None, np, lambda info: info), config)

    def test_attachment_length_is_checked_before_the_adapter_runs(self):
        tx, rx = socket.socketpair()
        callback = Mock()
        with tx, rx:
            document(tx, {"config": {}, "__mtc_blobs__": [6]})
            send(tx, b"short")
            with self.assertRaisesRegex(ValueError, "frame size mismatch"):
                activate(rx, None, np, callback)
            callback.assert_not_called()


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
