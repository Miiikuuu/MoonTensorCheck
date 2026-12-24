# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy backend/tensorrt_rtx/config.py. Isolate this SDK
# from standard TensorRT and return the complete serialized plan to MoonBit.

import math

import numpy as np
import tensorrt_rtx as rtx


def runtime_info():
    return {
        "backend": "tensorrt_rtx",
        "version": rtx.__version__,
        "compute_capabilities": [
            name for name in rtx.ComputeCapability.__members__ if name.startswith("SM")
        ],
        "inputs": [],
    }


def select_targets(config, settings):
    targets = settings["capabilities"]
    if settings["use_gpu"]:
        if targets:
            raise ValueError("use_gpu and compute_capabilities are mutually exclusive")
        targets = ["CURRENT"]
    supported = rtx.ComputeCapability.__members__
    config.num_compute_capabilities = len(targets)
    for index, name in enumerate(targets):
        if name not in supported or not config.set_compute_capability(supported[name], index):
            raise ValueError(f"unsupported TensorRT-RTX compute capability: {name}")
    return targets


def array_dtype(dtype):
    if dtype == rtx.DataType.BF16:
        import ml_dtypes

        return np.dtype(ml_dtypes.bfloat16)
    try:
        kind = np.dtype(rtx.nptype(dtype))
    except (KeyError, ValueError, TypeError) as error:
        raise TypeError(f"unsupported TensorRT-RTX dtype: {dtype}") from error
    if kind.kind not in "biuf" or kind.name not in {
        "bool",
        "int8",
        "uint8",
        "int32",
        "int64",
        "float16",
        "float32",
    }:
        raise TypeError(f"unsupported TensorRT-RTX dtype: {dtype}")
    return kind


def network_port(tensor):
    shape = [
        size if size >= 0 else (tensor.get_dimension_name(i) or -1)
        for i, size in enumerate(tensor.shape)
    ]
    return {
        "name": tensor.name,
        "dtype": array_dtype(tensor.dtype).name,
        "shape": shape,
        "shape_tensor": tensor.is_shape_tensor,
    }


def add_profiles(builder, network, config, profiles):
    tensors = [network.get_input(i) for i in range(network.num_inputs)]
    names = {x.name for x in tensors}
    configured = []
    for index, bounds in enumerate(profiles or [{}]):
        extra = set(bounds) - names
        if extra:
            raise ValueError(f"profile {index}: unknown inputs {sorted(extra)}")
        profile = builder.create_optimization_profile()
        selected = {}
        symbols = {}
        for x in tensors:
            shape = list(x.shape)
            if x.name in bounds:
                limits = bounds[x.name]
            elif x.is_shape_tensor:
                raise ValueError(f"{x.name}: supply explicit profile values for a shape input")
            else:
                defaults = [s if s >= 0 else 1 for s in shape]
                limits = dict.fromkeys(("min", "opt", "max"), defaults)
            triple = [limits[k] for k in ("min", "opt", "max")]
            count = math.prod(shape) if x.is_shape_tensor else len(shape)
            if any(len(dims) != count for dims in triple):
                raise ValueError(f"{x.name}: invalid profile rank or shape value count")
            for axis, values in enumerate(zip(*triple, strict=True)):
                lo, opt, hi = values
                if not 0 <= lo <= opt <= hi:
                    raise ValueError(f"{x.name}: invalid shape range at index {axis}")
                if not x.is_shape_tensor:
                    if shape[axis] >= 0 and (lo != shape[axis] or hi != shape[axis]):
                        raise ValueError(f"{x.name}: profile changes static dimension {axis}")
                    symbol = x.get_dimension_name(axis)
                    if symbol and symbols.setdefault(symbol, values) != values:
                        raise ValueError(f"inconsistent profile for dimension {symbol}")
            if x.is_shape_tensor:
                profile.set_shape_input(x.name, *triple)
            else:
                profile.set_shape(x.name, *triple)
            selected[x.name] = limits
        if not profile or config.add_optimization_profile(profile) != index:
            raise ValueError(f"invalid TensorRT-RTX optimization profile {index}")
        configured.append(selected)
    return configured


class Compilation:
    def __init__(self, options, logger, model=None):
        settings = options["builder"]
        self.builder = rtx.Builder(logger)
        self.network = self.builder.create_network(0)
        self.config = self.builder.create_builder_config()
        self.parser = rtx.OnnxParser(self.network, logger)
        config = self.config
        targets = select_targets(config, settings)
        config.profiling_verbosity = rtx.ProfilingVerbosity.DETAILED
        if not settings["tf32"]:
            config.clear_flag(rtx.BuilderFlag.TF32)
        if settings["workspace"] is not None:
            config.set_memory_pool_limit(
                rtx.MemoryPoolType.WORKSPACE, int(settings["workspace"])
            )
            if config.get_memory_pool_limit(rtx.MemoryPoolType.WORKSPACE) != int(
                settings["workspace"]
            ):
                raise ValueError("unsupported workspace size")
        if not self.parser.set_builder_config(config):
            raise ValueError("cannot configure the TensorRT-RTX ONNX parser")
        parsed = (
            self.parser.parse_from_file(options["path"])
            if model is None
            else self.parser.parse(model)
        )
        if not parsed:
            errors = [str(self.parser.get_error(i)) for i in range(self.parser.num_errors)]
            raise ValueError("ONNX parser: " + "; ".join(errors))
        network = self.network
        self.info = {
            **runtime_info(),
            "kind": "network",
            "targets": targets,
            "cpu_only": config.get_flag(rtx.BuilderFlag.CPU_ONLY),
            "tf32": config.get_flag(rtx.BuilderFlag.TF32),
            "inputs": [network_port(network.get_input(i)) for i in range(network.num_inputs)],
            "outputs": [
                network_port(network.get_output(i)) for i in range(network.num_outputs)
            ],
            "num_layers": network.num_layers,
        }
        if options["layers"]:
            self.info["layers"] = [
                {"name": network.get_layer(i).name, "op": network.get_layer(i).type.name}
                for i in range(network.num_layers)
            ]
        if options["action"] != "inspect":
            self.info["profiles"] = add_profiles(
                self.builder, network, config, settings["profiles"]
            )

    def build(self):
        data = self.builder.build_serialized_network(self.network, self.config)
        if data is None or data.nbytes == 0:
            raise RuntimeError("TensorRT-RTX could not build an engine")
        return data


class Document:
    def __init__(self, info, data=None):
        self.info = {"inputs": [], "result": info}
        self.data = data

    def infer(self, feed):
        if feed or self.data is None:
            raise ValueError("no engine available")
        return {"engine": np.frombuffer(self.data, dtype=np.uint8)}, 0.0

    def close(self):
        self.data = None
