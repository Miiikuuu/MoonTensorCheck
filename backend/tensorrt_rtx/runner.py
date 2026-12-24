# SPDX-License-Identifier: Apache-2.0
"""TensorRT-RTX adapter. The embedded config module precedes this source."""

import contextlib
import json
import math
import mmap
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorrt_rtx as rtx

if TYPE_CHECKING:
    from .config import Compilation, Document, array_dtype, runtime_info


def require(value, what):
    if not value:
        raise RuntimeError(f"TensorRT-RTX failed to {what}")


def cuda(result):
    error, *values = result
    if int(error):
        raise RuntimeError(f"CUDA error {error}")
    return values[0] if values else None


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
            cuda(self.api.cudaHostUnregister(self.address))
            self.size = self.address = 0


class DeviceBuffer:
    def __init__(self, api):
        self.api = api
        self.base = self.size = 0

    def reserve(self, size, alignment=1):
        capacity = max(size, 1) + alignment - 1
        if capacity > self.size:
            self.close()
            self.base = int(cuda(self.api.cudaMalloc(capacity)))
            self.size = capacity
        return (self.base + alignment - 1) // alignment * alignment

    def close(self):
        if self.base:
            cuda(self.api.cudaFree(self.base))
            self.base = self.size = 0


class DynamicOutput(rtx.IOutputAllocator):
    def __init__(self, storage):
        super().__init__()
        self.storage = storage
        self.reset()

    def reset(self):
        self.address = self.shape = self.error = None
        self.allocated = 0

    def reallocate_output(self, tensor_name, memory, size, alignment):
        try:
            if size > 2**31 - 1:
                raise ValueError(f"{tensor_name}: output exceeds the frame limit")
            self.address = self.storage.reserve(size, max(1, alignment))
            self.allocated = size
            return self.address
        except Exception as exc:
            self.error = exc
            return 0

    def reallocate_output_async(self, tensor_name, memory, size, alignment, stream):
        return self.reallocate_output(tensor_name, memory, size, alignment)

    def notify_shape(self, tensor_name, shape):
        self.shape = tuple(shape)


def describe_engine(engine, profile, layers):
    count = engine.num_optimization_profiles
    if not 0 <= profile < count:
        raise ValueError(f"optimization profile {profile} outside [0, {count})")
    info = {
        **runtime_info(),
        "kind": "engine",
        "name": engine.name,
        "profile": profile,
        "num_profiles": count,
        "num_layers": engine.num_layers,
        "outputs": [],
        "profiles": [{} for _ in range(count)],
    }
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_format(name, profile) != rtx.TensorFormat.LINEAR:
            raise ValueError(f"{name}: only linear engine ports are supported")
        is_input = engine.get_tensor_mode(name) == rtx.TensorIOMode.INPUT
        tensor = {
            "name": name,
            "dtype": array_dtype(engine.get_tensor_dtype(name)).name,
            "shape": list(engine.get_tensor_shape(name)),
            "location": engine.get_tensor_location(name).name,
            "shape_io": engine.is_shape_inference_io(name),
        }
        if is_input:
            for j, ranges in enumerate(info["profiles"]):
                if tensor["shape_io"]:
                    # RTX 1.8 exposes the shape-value overload in index, name order.
                    shapes = engine.get_tensor_profile_values(j, name)
                else:
                    shapes = engine.get_tensor_profile_shape(name, j)
                if shapes:
                    ranges[name] = dict(
                        zip(("min", "opt", "max"), map(list, shapes), strict=True)
                    )
                    if j == profile and not tensor["shape_io"]:
                        tensor["min_shape"] = ranges[name]["min"]
                        tensor["max_shape"] = ranges[name]["max"]
        info["inputs" if is_input else "outputs"].append(tensor)
    if layers:
        inspector = engine.create_engine_inspector()
        doc = inspector.get_engine_information(rtx.LayerInformationFormat.JSON)
        try:
            info["layers"] = json.loads(doc)
        except ValueError:
            info["layers"] = doc
    return info


def output_array(port, shape, window=None):
    if shape is None or any(s < 0 for s in shape):
        raise ValueError(f"{port['name']}: unresolved output shape")
    dtype = np.dtype(port["dtype"])
    size = math.prod(shape) * dtype.itemsize
    if size > 2**31 - 1:
        raise ValueError(f"{port['name']}: output exceeds the frame limit")
    if window is not None:
        return window.allocate(port["name"], shape, dtype, size, np)
    return np.empty(shape, dtype=dtype)


class Inference:
    borrow_inputs = True
    borrow_outputs = True
    output_window = None

    def __init__(self, options, logger, payload, api):
        self.logger = logger
        self.api = api
        self.upload = RegisteredRegion(api)
        self.download = RegisteredRegion(api)
        self.buffers = {}
        self.dynamic = {}
        self.stream = self.context = self.cache_file = None
        self.cache = self.config = self.engine = self.runtime = None
        try:
            self.runtime = rtx.Runtime(logger)
            self.engine = self.runtime.deserialize_cuda_engine(payload)
            require(self.engine, "deserialize plan")
            self.info = describe_engine(self.engine, options["profile"], options["layers"])
            self.info["device"] = options["device"]
            if options["action"] == "run":
                self.activate(options)
        except BaseException:
            self.close()
            raise

    def activate(self, options):
        self.stream = int(cuda(self.api.cudaStreamCreate()))
        self.config = config = self.engine.create_runtime_config()
        strategy = options["specialization"]
        config.dynamic_shapes_kernel_specialization_strategy = (
            rtx.DynamicShapesKernelSpecializationStrategy.__members__[strategy.upper()]
        )
        self.cache_path = options["save_cache"]
        if self.cache_path and Path(self.cache_path).exists():
            raise FileExistsError(self.cache_path)
        if self.cache_path or options["load_cache"]:
            self.cache = config.create_runtime_cache()
            if options["load_cache"]:
                with mapped_file(options["load_cache"]) as blob:
                    if not self.cache.deserialize(blob):
                        raise ValueError("invalid TensorRT-RTX runtime cache")
            require(config.set_runtime_cache(self.cache), "set runtime cache")
        self.context = self.engine.create_execution_context(config)
        require(self.context, "create execution context")
        if options["profile"]:
            require(
                self.context.set_optimization_profile_async(options["profile"], self.stream),
                "select optimization profile",
            )
            cuda(self.api.cudaStreamSynchronize(self.stream))
        for port in self.info["inputs"] + self.info["outputs"]:
            if port["location"] == "DEVICE":
                self.buffers[port["name"]] = DeviceBuffer(self.api)

    def bind(self, port, array):
        name = port["name"]
        address = int(array.ctypes.data)
        if name in self.buffers:
            address = self.buffers[name].reserve(array.nbytes)
        require(self.context.set_tensor_address(name, address), f"bind {name}")
        return address

    def copy(self, array, address, upload):
        if not array.nbytes:
            return
        host = int(array.ctypes.data)
        kind = self.api.cudaMemcpyKind
        if upload:
            dst, src, direction = address, host, kind.cudaMemcpyHostToDevice
        else:
            dst, src, direction = host, address, kind.cudaMemcpyDeviceToHost
        cuda(self.api.cudaMemcpyAsync(dst, src, array.nbytes, direction, self.stream))

    def inputs(self, feed):
        limits = self.info["profiles"][self.info["profile"]]
        sync = False
        for port in self.info["inputs"]:
            name = port["name"]
            array = feed[name]
            if port["shape_io"] and name in limits:
                values = array.reshape(-1)
                if np.any(values < limits[name]["min"]) or np.any(values > limits[name]["max"]):
                    raise ValueError(f"{name}: shape value outside optimization profile")
            if -1 in port["shape"]:
                require(
                    self.context.set_input_shape(name, array.shape), f"set shape for {name}"
                )
            address = self.bind(port, array)
            if name in self.buffers:
                self.copy(array, address, True)
                sync |= port["shape_io"]
        if sync:
            cuda(self.api.cudaStreamSynchronize(self.stream))
        missing = self.context.infer_shapes()
        if missing:
            raise ValueError(f"insufficient shape information for {missing}")

    def prepare_outputs(self, outputs, addresses):
        window = self.output_window
        for port in self.info["outputs"]:
            name = port["name"]
            shape = tuple(self.context.get_tensor_shape(name))
            if -1 in shape or name in self.dynamic:
                # Later offsets depend on the size returned by this allocator.
                window = None
                if name not in self.buffers:
                    raise ValueError(f"{name}: dynamic host outputs are unsupported")
                if name not in self.dynamic:
                    alloc = self.dynamic[name] = DynamicOutput(self.buffers[name])
                    require(self.context.set_output_allocator(name, alloc), f"allocate {name}")
                self.dynamic[name].reset()
                require(self.context.set_tensor_address(name, 0), f"clear {name}")
            else:
                outputs[name] = output_array(port, shape, window)
                addresses[name] = self.bind(port, outputs[name])

    def collect(self, outputs, addresses):
        for port in self.info["outputs"]:
            name = port["name"]
            if name in self.dynamic:
                alloc = self.dynamic[name]
                if alloc.error:
                    raise alloc.error
                outputs[name] = output_array(port, alloc.shape)
                if outputs[name].nbytes > alloc.allocated:
                    raise RuntimeError(f"{name}: insufficient output allocation")
                addresses[name] = alloc.address
            if name in self.buffers:
                self.copy(outputs[name], addresses[name], False)

    def save_cache(self):
        if not self.cache_path:
            return
        if self.cache_file and not self.cache.has_unserialized_changes():
            return
        blob = self.cache.serialize()
        if blob is None or not blob.nbytes:
            raise RuntimeError("empty TensorRT-RTX runtime cache")
        if not self.cache_file:
            self.cache_file = Path(self.cache_path).open("xb")
        self.cache_file.seek(0)
        self.cache_file.write(blob)
        self.cache_file.truncate()
        self.cache_file.flush()

    def infer(self, feed):
        outputs, addresses = {}, {}
        start = time.perf_counter()
        try:
            window = self.output_window
            if window is not None:
                self.upload.prepare(window.shared, 0, window.input_size)
            self.inputs(feed)
            self.prepare_outputs(outputs, addresses)
            if window is not None:
                start_offset = len(window.shared) // 2
                self.download.prepare(window.shared, start_offset, window.offset - start_offset)
            require(self.context.execute_async_v3(self.stream), "enqueue inference")
            self.collect(outputs, addresses)
        finally:
            cuda(self.api.cudaStreamSynchronize(self.stream))
        elapsed = time.perf_counter() - start
        self.save_cache()
        return {port["name"]: outputs[port["name"]] for port in self.info["outputs"]}, elapsed

    def close(self):
        if self.cache_file:
            self.cache_file.close()
        if self.stream:
            with contextlib.suppress(RuntimeError):
                cuda(self.api.cudaStreamSynchronize(self.stream))
        self.context = None
        self.dynamic.clear()
        for region in (self.upload, self.download):
            with contextlib.suppress(RuntimeError):
                region.close()
        for buffer in self.buffers.values():
            with contextlib.suppress(RuntimeError):
                buffer.close()
        self.config = self.cache = self.engine = self.runtime = None
        if self.stream:
            cuda(self.api.cudaStreamDestroy(self.stream))
            self.stream = None


@contextlib.contextmanager
def mapped_file(path):
    """Expose the local file as a read-only buffer for the duration of one SDK call."""
    with Path(path).open("rb") as handle:
        if not handle.seek(0, 2):
            raise ValueError(f"empty TensorRT-RTX file: {path}")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            yield data


def create_session(options):
    action = options["action"]
    if action == "runtime":
        return Document(runtime_info())
    logger = rtx.Logger(rtx.Logger.ERROR)
    running = action == "run" or (action == "inspect" and options["engine"])
    if running or options["builder"]["use_gpu"]:
        from cuda.bindings import runtime as api

        cuda(api.cudaSetDevice(options["device"]))
    if options["engine"]:
        with mapped_file(options["path"]) as payload:
            session = Inference(options, logger, payload, api)
    else:
        compile_model = Compilation(options, logger)
        if action == "inspect":
            return Document(compile_model.info)
        payload = compile_model.build()
        if action == "build":
            info = {**compile_model.info, "size": payload.nbytes}
            return Document(info, payload)
        del compile_model
        session = Inference(options, logger, payload, api)
    if action == "inspect":
        info = session.info
        session.close()
        return Document(info)
    return session
