# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from Polygraphy's backend/pyt/runner.py for persistent CPU and
# CUDA sessions. Bind by name, account for async launches and check arity.

import importlib.util
import sys
import time
from collections.abc import Mapping
from pathlib import Path


def load_factory(path, name):
    spec = importlib.util.spec_from_file_location("mtc_user_model", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"expected a Python model factory: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    factory = getattr(module, name)
    if not callable(factory):
        raise TypeError(f"{name} must be a callable model factory")
    return module, factory()


class TorchSession:
    def __init__(self, config):
        import torch

        self.torch = torch
        self.borrow_inputs = config["kind"] == "export" or config["device"] != "cpu"
        self.device = torch.device(config["device"])
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("PyTorch device must be cpu, cuda or cuda:N")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("PyTorch CUDA requested but unavailable")
        path = Path(config["path"]).resolve(strict=True)
        spec = config.get("metadata")
        names = config.get("outputs")
        if config["kind"] == "python":
            module, self.model = load_factory(path, config["loader"])
            if spec is None:
                spec = getattr(module, "INPUT_METADATA", None)
            if names is None:
                names = getattr(module, "OUTPUT_NAMES", None)
        elif config["kind"] == "export":
            self.model = torch.export.load(path).module()
        else:
            try:
                from torch.jit import load
            except ImportError:
                # The pinned 2.16 wheel keeps the legacy reader here.
                from torch.jit._serialization import load
            self.model = load(str(path), map_location=self.device)
        if not isinstance(self.model, torch.nn.Module):
            raise TypeError("expected a torch.nn.Module from the PyTorch factory")
        if not isinstance(spec, dict) or not isinstance(spec.get("inputs"), list):
            raise ValueError("provide --pyt-input-metadata or INPUT_METADATA")
        if not isinstance(names, (list, tuple)) or not names:
            raise ValueError("provide --pyt-outputs or OUTPUT_NAMES")
        if any(not isinstance(n, str) or not n.strip() for n in names) or len(
            set(names)
        ) != len(names):
            raise ValueError("expected unique nonempty PyTorch output names")
        self.inputs = [port["name"] for port in spec["inputs"]]
        self.outputs = list(names)
        self.model.to(self.device)
        # Exported programs preserve the mode in which they were captured.
        if config["kind"] != "export":
            self.model.eval()
        self.info = {
            "backend": "pyt",
            "version": str(torch.__version__),
            "device": str(self.device),
            "inputs": spec["inputs"],
            "outputs": self.outputs,
        }

    def tensor(self, value):
        if value.dtype.name == "bfloat16":
            tensor = self.torch.from_numpy(value.view("uint16")).view(self.torch.bfloat16)
        else:
            tensor = self.torch.from_numpy(value)
        return tensor.to(self.device)

    def array(self, value, name):
        if not isinstance(value, self.torch.Tensor):
            raise TypeError(f"{name}: expected a PyTorch tensor")
        cpu = value.detach().resolve_conj().resolve_neg().cpu()
        if cpu.dtype == self.torch.bfloat16:
            import ml_dtypes

            return cpu.view(self.torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return cpu.numpy()

    def infer(self, feed):
        with self.torch.no_grad():
            inputs = [self.tensor(feed[name]) for name in self.inputs]
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            start = time.perf_counter()
            result = self.model(*inputs)
            if self.device.type == "cuda":
                self.torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - start

            if isinstance(result, Mapping):
                if set(result) != set(self.outputs):
                    raise ValueError(
                        "PyTorch output dictionary keys differ from declared names"
                    )
                result = [result[key] for key in self.outputs]
            elif isinstance(result, self.torch.Tensor):
                result = [result]
            if not isinstance(result, (list, tuple)) or len(result) != len(self.outputs):
                raise ValueError("PyTorch output count differs from declared names")
            values = {
                name: self.array(tensor, name)
                for name, tensor in zip(self.outputs, result, strict=True)
            }
            return values, elapsed

    def close(self):
        del self.model


def create_session(config):
    return TorchSession(config)
