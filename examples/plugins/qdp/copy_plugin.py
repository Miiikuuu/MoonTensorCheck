# SPDX-License-Identifier: Apache-2.0
"""Register a TensorRT device-to-device copy for an example custom ONNX node."""

import tensorrt as trt
import tensorrt.plugin as trtp
from cuda.bindings import runtime as cuda


@trtp.register("mtc::Copy")
def describe(x: trtp.TensorDesc, precision: str) -> trtp.TensorDesc:
    # The ONNX parser can include the terminating NUL in a CHAR field.
    if precision.rstrip("\x00") != "float32" or x.dtype != trt.float32:
        raise ValueError("mtc::Copy expects an FP32 tensor")
    return x.like()


@trtp.impl("mtc::Copy")
def copy(x: trtp.Tensor, precision: str, outputs: tuple[trtp.Tensor], stream: int) -> None:
    if precision.rstrip("\x00") != "float32":
        raise ValueError("mtc::Copy lost the expected precision during serialization")
    if not x.numel():
        return
    (status,) = cuda.cudaMemcpyAsync(
        outputs[0].data_ptr,
        x.data_ptr,
        x.numel() * 4,
        cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
        stream,
    )
    if int(status):
        raise RuntimeError(f"device copy failed: {status}")
