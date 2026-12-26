// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy SessionFromOnnx and util.find_str_in_iterable.
// Preserve runtime order for partial names and caller order for activation.

///|
fn is_cpu(name : String) -> Bool {
  name.to_lower() is ("cpu" | "cpuexecutionprovider")
}

///|
fn provider_requests(
  single : String?,
  priority : ArrayView[String]?,
) -> ReadOnlyArray[String] raise @mtc.InputError {
  if priority is Some(names) {
    guard single is None && !names.is_empty() else {
      raise @mtc.InvalidInput("choose one provider or a nonempty priority list")
    }
    let seen = Map([])
    for name in names {
      let key = name.to_lower()
      guard !key.is_blank() && !key.contains("\u0000") && !seen.contains(key) else {
        raise @mtc.InvalidInput(
          "invalid or duplicate ONNX Runtime provider: \{name}",
        )
      }
      seen[key] = true
    }
    return ReadOnlyArray::from_array(names.to_owned())
  }
  // The original single-provider API rejects unknown names before loading
  // any library. A priority list also accepts partial names and other EPs.
  let name = single.unwrap_or("cpu")
  let canonical = match name.to_lower() {
    "cpu" | "cpuexecutionprovider" => "CPUExecutionProvider"
    "cuda" | "cudaexecutionprovider" => "CUDAExecutionProvider"
    "tensorrt" | "tensorrtexecutionprovider" => "TensorrtExecutionProvider"
    "cann" | "cannexecutionprovider" => "CANNExecutionProvider"
    "azure" | "azureexecutionprovider" => "AzureExecutionProvider"
    _ => raise @mtc.InvalidInput("unsupported ONNX Runtime provider: \{name}")
  }
  [canonical]
}

///|
fn Handle::providers(
  self : Handle,
) -> ReadOnlyArray[String] raise @mtc.InputError {
  ReadOnlyArray::makei(self.provider_count(), i => identifier(self.provider(i)))
}

///|
fn match_provider(
  name : String,
  available : ArrayView[String],
  partial_names : Bool,
) -> Int32 raise @mtc.InputError {
  let query = name.to_lower()
  let mut partial = None
  for i, candidate in available {
    if name == candidate {
      return i
    }
    if partial_names && partial is None && candidate.to_lower().contains(query) {
      partial = Some(i)
    }
  }
  guard partial is Some(i) else {
    raise @mtc.InvalidInput(
      "\{name} is unavailable in this ONNX Runtime build (available: \{available.join(", ")})",
    )
  }
  i
}

///|
fn Options::provider_indices(
  self : Options,
  available : ArrayView[String],
) -> FixedArray[Int32] raise @mtc.InputError {
  let seen = Map([])
  let mut accepts_device = false
  let indices = FixedArray::make(self.providers.length(), 0)
  for i, name in self.providers {
    let index = match_provider(name, available, self.partial_names)
    let provider = available[index]
    guard !seen.contains(index) else {
      raise @mtc.InvalidInput("duplicate ONNX Runtime provider: \{provider}")
    }
    guard !self.disable_cpu || !is_cpu(provider) else {
      raise @mtc.InvalidInput(
        "explicit CPU provider conflicts with disabled CPU fallback",
      )
    }
    if provider
      is ("CUDAExecutionProvider"
      | "TensorrtExecutionProvider"
      | "CANNExecutionProvider") {
      accepts_device = true
    }
    seen[index] = true
    indices[i] = index
  }
  guard accepts_device || self.device == 0 else {
    raise @mtc.InvalidInput(
      "device ID requires a CUDA, TensorRT or CANN provider",
    )
  }
  indices
}

///|
/// Resolve the requested provider priority against an advertised list.
/// Prefer exact names, then the first case-insensitive substring match.
/// The result includes only explicitly requested providers.
pub fn Options::resolve_providers(
  self : Options,
  available : ArrayView[String],
) -> Array[String] raise @mtc.InputError {
  let indices = self.provider_indices(available)
  Array::makei(indices.length(), i => available[indices[i]])
}
