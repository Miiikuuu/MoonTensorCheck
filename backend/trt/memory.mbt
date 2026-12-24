// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/runner.py. Keep the activation
// allocation policy separate from the amount of GPU-resident weights.

///|
/// Select the GPU activation storage for one execution context.
pub(all) enum AllocationStrategy {
  Static
  Profile
  Runtime
}

///|
/// Budget for weights resident on the GPU. A percentage of zero streams
/// as much as possible. Disabled retains all streamable weights.
pub(all) enum WeightBudget {
  Disabled
  Automatic
  Limit(Int64)
  Percent(Double)
}

///|
fn AllocationStrategy::name(self : AllocationStrategy) -> String {
  match self {
    Static => "static"
    Profile => "profile"
    Runtime => "runtime"
  }
}

///|
fn WeightBudget::encode(self : WeightBudget) -> Json raise @mtc.InputError {
  match self {
    Disabled => { "kind": "disabled" }
    Automatic => { "kind": "auto" }
    Limit(bytes) => {
      guard bytes >= 0L && bytes <= 9007199254740991L else {
        raise @mtc.InvalidInput(
          "weight streaming budget must be 0..9007199254740991 bytes",
        )
      }
      { "kind": "bytes", "value": @json.to_json(bytes.to_double()) }
    }
    Percent(percent) => {
      guard percent >= 0.0 && percent <= 100.0 else {
        raise @mtc.InvalidInput("weight streaming percent must be 0..100")
      }
      { "kind": "percent", "value": @json.to_json(percent) }
    }
  }
}

///|
fn verify_memory_options(
  result : Json,
  settings : Options?,
) -> Unit raise @mtc.InputError {
  if settings is Some(opts) &&
    (!(opts.allocation_strategy is Static) || opts.weight_budget is Some(_)) {
    guard result is Object(fields) &&
      fields.get("activation_memory") is Some(Object(activation)) &&
      activation.get("strategy") is Some(String(name)) &&
      name == opts.allocation_strategy.name() &&
      (
        opts.weight_budget is None ||
        fields.get("weight_streaming") is Some(Object(_))
      ) else {
      raise @mtc.InvalidInput(
        "missing TensorRT memory options, rebuild the optional module",
      )
    }
  }
}

///|
/// Inspect activation memory after the latest successful inference. Runtime
/// allocations can reuse a larger buffer. Reserved bytes are independent
/// of input, output, weight and SDK-internal allocations.
pub fn PackedSession::memory_stats(
  self : PackedSession,
) -> Json raise @mtc.InputError {
  guard !self.closed else { raise @mtc.InvalidInput("closed TensorRT session") }
  let result = match self.handle {
    Native(raw) => raw.json(kind=7)
    Worker(session) => session.describe()
  }
  guard result is Object(fields) &&
    fields.contains("strategy") &&
    fields.contains("reserved_bytes") &&
    fields.contains("required_bytes") else {
    raise @mtc.InvalidInput("missing execution context memory statistics")
  }
  result
}
