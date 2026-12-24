// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy MarkDebug, SetDecomposableAttentions and
// TrtRunner. Keep a limited, independent snapshot of a single inference.

///|
/// Network options applied to the parsed layers before engine construction.
#derive(ToJson)
struct Diagnostics {
  mark_debug : ReadOnlyArray[String]
  unfused : Bool
  decomposable_attentions : Bool
}

///|
/// Mark exact tensor names or ask TensorRT to report available unfused
/// tensors. Unfused names and their order depend on the optimized plan.
/// Attention decomposition allows fallback kernels on the marked network.
pub fn diagnostics(
  mark_debug~ : ArrayView[String] = [],
  unfused~ : Bool = false,
  decomposable_attentions~ : Bool = false,
) -> Diagnostics raise @mtc.InputError {
  guard !mark_debug.is_empty() || unfused || decomposable_attentions else {
    raise @mtc.InvalidInput("empty TensorRT network diagnostics")
  }
  let seen = Map([])
  for name in mark_debug {
    valid_name(name)
    guard !seen.contains(name) else {
      raise @mtc.InvalidInput("duplicate TensorRT debug tensor: \{name}")
    }
    seen[name] = true
  }
  {
    mark_debug: ReadOnlyArray::from_array(mark_debug.to_owned()),
    unfused,
    decomposable_attentions,
  }
}

///|
fn verify_diagnostics(
  result : Json,
  requested : Diagnostics?,
) -> Unit raise @mtc.InputError {
  if requested is Some(wanted) {
    guard result is Object(fields) &&
      fields.get("diagnostics") is Some(Object(applied)) &&
      applied.get("mark_debug") == Some(@json.to_json(wanted.mark_debug)) &&
      applied.get("unfused") == Some(@json.to_json(wanted.unfused)) &&
      applied.get("decomposable_attentions") ==
      Some(@json.to_json(wanted.decomposable_attentions)) &&
      applied.get("attention_inputs") is Some(Array(_)) else {
      raise @mtc.InvalidInput(
        "missing TensorRT diagnostics, rebuild the optional module",
      )
    }
  }
}

///|
fn capture_limit(settings : Options?) -> Int32 {
  if settings is Some(opts) && opts.debug_tensor_limit is Some(bytes) {
    bytes
  } else {
    8 * 1024 * 1024
  }
}

///|
fn capture_enabled(
  info : Json,
  settings : Options?,
) -> Bool raise @mtc.InputError {
  if info is Object(fields) &&
    fields.get("debug_tensor_limit") ==
    Some(@json.to_json(capture_limit(settings))) {
    return capture_limit(settings) > 0
  }
  if settings is Some(opts) && opts.debug_tensor_limit is Some(_) {
    raise @mtc.InvalidInput(
      "missing TensorRT debug tensor limit, rebuild the optional module",
    )
  }
  // Older modules still execute ordinary engines.
  false
}

///|
// An optimized debug plan can emit different tensors across iterations.
// Never append callback metadata to the immutable engine I/O descriptor.
fn PackedSession::result_ports(
  self : PackedSession,
  handle : Handle,
) -> ReadOnlyArray[@mtc.TensorSpec] raise @mtc.InputError {
  if !self.capture {
    return self.outputs
  }
  let document = handle.bytes(8)
  if document.is_empty() {
    return self.outputs
  }
  let extras = @mtc.parse_metadata(
    "{\"inputs\":" + @utf8.decode_lossy(document) + "}",
  )
  let result = self.outputs[:].to_owned()
  for port in extras.inputs {
    result.push(port)
  }
  ReadOnlyArray::from_array(result)
}
