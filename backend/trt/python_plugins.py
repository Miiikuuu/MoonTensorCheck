# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy tools/plugin/subtool/autotune.py. Import explicitly
# trusted plugins in the same process as the existing native TensorRT module.
"""Python plugin registry and bindings for the versioned mtc_trt.h interface."""

import contextlib
import importlib.machinery
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from internal.worker.worker import RegisteredRegion, array_type


def plugin_host(library):
    # Resolve the extension relative to the explicitly configured module.
    # Don't import a same-named module from the model's directory.
    path = Path(library)
    if not path.is_file():
        raise ValueError("set MTC_TRT_BRIDGE to the path of libmtc_trt.so")
    directory = path.resolve().parent
    name = "_mtc_trt_plugins"
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        binary = directory / (name + suffix)
        if binary.is_file():
            spec = importlib.util.spec_from_file_location(name, binary)
            if spec and spec.loader:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module
    raise ImportError(
        f"missing TensorRT Python extension in {directory}, "
        "build with -DMTC_TRT_PYTHON_PLUGINS=ON for this interpreter"
    )


def register_plugins(paths):
    files = [Path(path).resolve(strict=True) for path in paths]
    if not files or len(files) != len(set(files)):
        raise ValueError("expected distinct TensorRT plugin paths")
    for path in files:
        if path.suffix != ".py" or not path.is_file():
            raise ValueError(f"expected a regular Python plugin file: {path}")
    for index, path in enumerate(files):
        name = f"_mtc_plugin_{index}"
        spec = importlib.util.spec_from_file_location(name, path)
        if not spec or not spec.loader:
            raise ImportError(f"cannot import TensorRT plugin {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException as exc:
            raise ImportError(f"TensorRT plugin {path}: {type(exc).__name__}: {exc}") from exc


class PluginSession:
    borrow_inputs = True
    borrow_outputs = True
    output_window = None

    def __init__(self, config, blobs):
        self.host = plugin_host(config["library"])
        request = config["request"]
        self.action = request["action"]
        self.upload = self.download = None
        if self.action == "load":
            request["direct_io"] = True
            try:
                from cuda.bindings import runtime as api
            except ImportError:
                # The SDK also accepts ordinary, unregistered NumPy arrays.
                pass
            else:
                (status,) = api.cudaSetDevice(request["device"])
                if int(status):
                    raise RuntimeError(f"CUDA error {status} while selecting a device")
                self.upload = RegisteredRegion(api)
                self.download = RegisteredRegion(api)
        register_plugins(config["plugins"])
        self.engine = self.host.Session(
            str(Path(config["library"]).resolve()),
            json.dumps(request, separators=(",", ":")),
            blobs,
        )
        info = json.loads(self.engine.metadata(False))
        if config["layers"]:
            info["inspector"] = json.loads(self.engine.metadata(True))
        self.info = info if self.action == "load" else {"inputs": [], "result": info}

    def describe(self):
        return json.loads(self.engine.memory_stats())

    def close(self):
        self.engine = None
        for region in (self.upload, self.download):
            if region:
                with contextlib.suppress(RuntimeError):
                    region.close()

    def result(self, port, index):
        name = port["name"]
        kind = np.dtype(array_type(port["dtype"]))
        shape = self.engine.shape(index)
        size = math.prod(shape) * kind.itemsize
        if min(shape, default=0) < 0 or size > 2**31 - 1:
            raise ValueError(f"{name}: invalid TensorRT shape or output size")
        if self.output_window is not None:
            dest = self.output_window.allocate(name, shape, kind, size, np)
        else:
            dest = np.empty(shape, dtype=kind)
        return dest

    def infer(self, feed):
        if self.action == "build":
            return {
                "engine": self.engine.artifact(self.host.ENGINE),
                "timing": self.engine.artifact(self.host.TIMING),
                "calibration": self.engine.artifact(self.host.CALIBRATION),
            }, 0.0
        if self.action != "load":
            raise ValueError("this TensorRT request has no active engine")
        start = time.perf_counter()
        window = self.output_window
        if window is not None and self.upload:
            self.upload.prepare(window.shared, 0, window.input_size)
        for i, port in enumerate(self.info["inputs"]):
            self.engine.bind(i, feed[port["name"]])
        self.engine.execute()
        ports = self.info["outputs"]
        if self.info.get("debug_tensor_limit"):
            extra = self.engine.debug_outputs()
            if extra:
                ports = ports + json.loads(extra)
        outputs = {port["name"]: self.result(port, i) for i, port in enumerate(ports)}
        if window is not None and self.download:
            offset = len(window.shared) // 2
            self.download.prepare(window.shared, offset, window.offset - offset)
        for i, dest in enumerate(outputs.values()):
            self.engine.copy(i, dest)
        return outputs, time.perf_counter() - start


def create_session(config, blobs):
    return PluginSession(config, blobs)
