# SPDX-License-Identifier: Apache-2.0
"""Embedded POSIX worker common to optional framework backends."""

import json
import mmap
import os
import socket
import struct
import sys

HEADER = struct.Struct("<I")
CONTROL_LIMIT = 16 << 20
SHARED_FLAG = 1 << 31
SHARED_MIN = 32768


def read_into(channel, data):
    view = memoryview(data)
    while view:
        received = channel.recv_into(view)
        if not received:
            raise EOFError("parent closed the session")
        view = view[received:]
    return data


def frame_size(channel):
    return HEADER.unpack(read_into(channel, bytearray(HEADER.size)))[0]


def receive(channel, limit):
    size = frame_size(channel)
    if size > limit:
        raise ValueError(f"frame exceeds {limit} bytes")
    return read_into(channel, bytearray(size))


def send(channel, data):
    view = memoryview(data)
    prefix = HEADER.pack(view.nbytes)
    if view.nbytes < 4096:
        channel.sendall(prefix + view.tobytes())
    else:
        channel.sendall(prefix)
        channel.sendall(view)


def document(channel, values):
    encoded = json.dumps(values, allow_nan=False, separators=(",", ":")).encode()
    if len(encoded) > CONTROL_LIMIT:
        raise ValueError("control message is too large")
    send(channel, encoded)


def array_type(dtype):
    if dtype == "bfloat16":
        import ml_dtypes

        return ml_dtypes.bfloat16
    return dtype


def read_feed(channel, entries, np, shared, borrow):
    import math

    feed = {}
    offset = 0
    for item in entries:
        kind = np.dtype(array_type(item["dtype"])).newbyteorder("<")
        nbytes = math.prod(item["shape"]) * kind.itemsize
        word = frame_size(channel)
        if (word & ~SHARED_FLAG) != nbytes:
            raise ValueError("input frame size mismatch")
        if word & SHARED_FLAG:
            if shared is None or offset + nbytes > len(shared) // 2:
                raise ValueError("invalid shared input span")
            raw = shared[offset : offset + nbytes]
            # Persistent user-defined modules can retain inputs. Give them
            # an owned copy. GraphDef sessions finish reading before return.
            if not borrow:
                raw = bytearray(raw)
            offset += (nbytes + 63) & ~63
        else:
            raw = read_into(channel, np.empty(nbytes, dtype=np.uint8))
        array = np.frombuffer(raw, dtype=kind).reshape(item["shape"])
        feed[item["name"]] = array if kind.isnative else array.astype(kind.newbyteorder("="))
    return feed, offset


class OutputWindow:
    """Let synchronous adapters fill the next shared frames in port order."""

    def __init__(self, shared, input_size):
        self.input_size = input_size
        self.shared = shared
        self.arrays = {}
        self.offset = len(shared) // 2

    def allocate(self, name, shape, kind, size, np):
        if (
            SHARED_MIN <= size <= len(self.shared) - self.offset
            and kind.isnative
            and sys.byteorder == "little"
        ):
            view = np.ndarray(shape, dtype=kind, buffer=self.shared, offset=self.offset)
            self.arrays[name] = (view, self.offset)
            self.offset += (size + 63) & ~63
            return view
        return np.empty(shape, dtype=kind)


def write_outputs(channel, values, elapsed, np, shared, window=None):
    items = []
    buffers = []
    offset = len(shared) // 2 if shared is not None else 0
    for name, array in values.items():
        value = np.asarray(array)
        if value.dtype.kind not in "fiub" and value.dtype.name != "bfloat16":
            raise TypeError(f"{name}: unsupported output type {value.dtype}")
        if value.nbytes > 2**31 - 1:
            raise ValueError(f"{name}: output exceeds the frame limit")
        items.append({"name": name, "dtype": value.dtype.name, "shape": list(value.shape)})
        # ascontiguousarray converts scalars to vectors. Preserve the original
        # shape in metadata and expose only a flat byte view to the socket.
        direct = window is not None and name in window.arrays
        buf = (
            value
            if direct
            else np.ascontiguousarray(value, dtype=value.dtype.newbyteorder("<"))
        )
        target = None
        if shared is not None and SHARED_MIN <= buf.nbytes <= len(shared) - offset:
            target = offset
            offset += (buf.nbytes + 63) & ~63
        if direct:
            view, start = window.arrays.pop(name)
            # Validate all bindings before any copy can overwrite a later view.
            if start != target or value is not view:
                raise RuntimeError(f"{name}: shared output binding changed")
        buffers.append((buf.reshape(-1).view(np.uint8), target, direct))
    document(channel, {"outputs": items, "runtime": elapsed})
    for buf, target, direct in buffers:
        if target is not None:
            if not direct:
                shared[target : target + buf.nbytes] = memoryview(buf)
            channel.sendall(HEADER.pack(buf.nbytes | SHARED_FLAG))
        else:
            send(channel, buf)


def serve(create_session):
    os.set_inheritable(3, False)
    with socket.socket(fileno=3) as channel:
        session = None
        try:
            shared = None
            if sys.argv.pop() == "shared":
                try:
                    shared = memoryview(mmap.mmap(4, 0, access=mmap.ACCESS_WRITE))
                finally:
                    os.close(4)
            config = json.loads(receive(channel, CONTROL_LIMIT))
            import numpy as np

            session = create_session(config)
            document(channel, session.info)
            borrow = getattr(session, "borrow_inputs", False)
            direct = shared is not None and getattr(session, "borrow_outputs", False)
            while True:
                entries = json.loads(receive(channel, CONTROL_LIMIT))
                feed, size = read_feed(channel, entries, np, shared, borrow)
                window = None
                if direct:
                    window = session.output_window = OutputWindow(shared, size)
                outputs, elapsed = session.infer(feed)
                write_outputs(channel, outputs, elapsed, np, shared, window)
                del outputs, feed
        except (EOFError, BrokenPipeError, ConnectionResetError):
            pass
        except BaseException as error:
            try:
                document(channel, {"error": f"{type(error).__name__}: {str(error)[:8192]}"})
            except OSError:
                pass
        finally:
            if session is not None:
                session.close()
            sys.stderr.flush()
