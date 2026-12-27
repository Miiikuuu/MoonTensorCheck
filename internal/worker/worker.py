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


class RegisteredRegion:
    """Lazily pin up to four MiB of the existing, page-aligned host mapping."""

    def __init__(self, api):
        self.api = api
        self.size = self.address = 0
        self.disabled = False

    def prepare(self, shared, offset, size):
        if self.disabled or size <= self.size:
            return
        self.close()
        if size < 256 * 1024 or size > 4 * 1024 * 1024:
            return
        length = 1 << (size - 1).bit_length()
        if offset + length > len(shared):
            return
        import numpy as np

        address = int(np.frombuffer(shared, dtype=np.uint8).ctypes.data) + offset
        (status,) = self.api.cudaHostRegister(address, length, 0)
        if int(status):
            # Drivers may not support registering a shared mapping. Fall
            # back to ordinary transfers without retrying on every frame.
            failures = self.api.cudaError_t
            if status not in (
                failures.cudaErrorInvalidValue,
                failures.cudaErrorMemoryAllocation,
                failures.cudaErrorNotSupported,
                failures.cudaErrorNotPermitted,
                failures.cudaErrorHostMemoryAlreadyRegistered,
                failures.cudaErrorOperatingSystem,
            ):
                raise RuntimeError(f"CUDA error {status} while registering shared memory")
            self.api.cudaGetLastError()
            self.disabled = True
            return
        self.size, self.address = length, address

    def close(self):
        if self.address:
            (status,) = self.api.cudaHostUnregister(self.address)
            if int(status):
                raise RuntimeError(f"CUDA error {status} while unregistering shared memory")
            self.size = self.address = 0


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


def process_iterations(channel, request, session, np, shared):
    # The two sides can share every output name. Index frames by position
    # and consume both sides in one pass over the shared input window.
    groups = request["iterations"]
    items = (item for row in groups for item in row["outputs"])
    indexed = (dict(item, name=i) for i, item in enumerate(items))
    frames, _ = read_feed(channel, indexed, np, shared, False)
    values = iter(frames.values())
    rows = [
        session.iteration(
            {item["name"]: next(values) for item in row["outputs"]},
            row["runner_name"],
            row["runtime"],
        )
        for row in groups
    ]
    if request["operation"] == "postprocess":
        write_outputs(channel, session.postprocess(*rows), 0.0, np, shared)
    else:
        document(channel, {"scores": session.compare(*rows)})


def activate(channel, shared, np, create_session):
    config = json.loads(receive(channel, CONTROL_LIMIT))
    if "__mtc_blobs__" not in config:
        return create_session(config)
    entries = [
        {"name": index, "dtype": "uint8", "shape": [size]}
        for index, size in enumerate(config["__mtc_blobs__"])
    ]
    # Shared views are valid until the next request. Adapters complete
    # parsing and calibration synchronously before we reply to the parent.
    blobs, _ = read_feed(channel, entries, np, shared, True)
    return create_session(config["config"], list(blobs.values()))


def bind_runner_lifetime(channel):
    """Stop a busy Linux framework even when its isolated runner is killed."""
    if os.environ.pop("_MTC_ISOLATED_RUNNER", "") != "1" or sys.platform != "linux":
        return
    import ctypes
    import select
    import signal

    # PR_SET_PDEATHSIG applies to this interpreter. Check for an already
    # closed transport too, in case the runner exited before prctl().
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    poller = select.poll()
    poller.register(channel, select.POLLHUP)
    if poller.poll(0):
        raise EOFError("runner exited during startup")


def serve(create_session):
    os.set_inheritable(3, False)
    with socket.socket(fileno=3) as channel:
        session = None
        try:
            bind_runner_lifetime(channel)
            shared = None
            if sys.argv.pop() == "shared":
                try:
                    shared = memoryview(mmap.mmap(4, 0, access=mmap.ACCESS_WRITE))
                finally:
                    os.close(4)
            import numpy as np

            session = activate(channel, shared, np, create_session)
            document(channel, session.info)
            borrow = getattr(session, "borrow_inputs", False)
            direct = shared is not None and getattr(session, "borrow_outputs", False)
            while True:
                entries = json.loads(receive(channel, CONTROL_LIMIT))
                if entries == {"operation": "next_feed"}:
                    values = session.next_feed()
                    if values is None:
                        document(channel, None)
                    else:
                        write_outputs(channel, values, 0.0, np, shared)
                    del values
                    continue
                if isinstance(entries, dict) and entries == {"operation": "describe"}:
                    describe = getattr(session, "describe", None)
                    document(channel, describe() if describe else session.info)
                    continue
                if isinstance(entries, dict) and entries.get("operation") == "thresholds":
                    document(channel, session.thresholds(entries["names"]))
                    continue
                if isinstance(entries, dict) and entries.get("operation") in (
                    "postprocess",
                    "compare",
                ):
                    process_iterations(channel, entries, session, np, shared)
                    continue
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
