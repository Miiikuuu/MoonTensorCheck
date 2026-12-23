// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/trt/loader.py. Serialization and parser
// diagnostics are available separately from an active GPU execution context.

///|
/// An ONNX model for building or a trusted TensorRT plan for execution.
/// Prefer File for ONNX models with external data.
pub(all) enum Source {
  File(String)
  Memory(Bytes)
}

///|
/// Serialized engine and optional timing cache returned by a successful build.
pub struct BuildResult {
  engine : Bytes
  timing_cache : Bytes?
  calibration_cache : Bytes?
  tactics : @tactics.Replay?
  metadata : Json
}

///|
fn acquire(
  action : String,
  source : Source?,
  settings : Options?,
  build? : Config,
) -> Handle raise @mtc.InputError {
  let opts = if settings is Some(x) { x } else { options() }
  let (path, data) = match source {
    Some(File(path)) => {
      valid_name(path)
      (path, b"")
    }
    Some(Memory(bytes)) if !bytes.is_empty() => ("", bytes)
    Some(Memory(_)) => raise @mtc.InvalidInput("empty TensorRT source")
    None => ("", b"")
  }
  let request : Json = {
    "path": @json.to_json(path),
    "action": @json.to_json(action),
    "device": @json.to_json(opts.device),
    "profile": @json.to_json(opts.profile),
    "plugins": @json.to_json(opts.plugins),
    "host_code": @json.to_json(opts.host_code),
    "build": if build is Some(spec) {
      @json.to_json(spec)
    } else {
      Json::null()
    },
  }
  let handle = open_native(
    @utf8.encode(opts.library + "\u0000"),
    @utf8.encode(request.stringify() + "\u0000"),
    data,
    if build is Some(spec) && spec.calibration is Some(calibrator) {
      calibrator.buffers
    } else {
      []
    },
  )
  errdefer handle.close()
  handle.check()
  handle
}

///|
/// Query the SDK and CUDA versions and enumerate local devices.
pub fn runtime(settings? : Options) -> Json raise @mtc.InputError {
  let handle = acquire("runtime", None, settings)
  defer handle.close()
  handle.json()
}

///|
/// Parse an ONNX network and return its TensorRT layers before optimization.
pub fn network(
  source : Source,
  settings? : Options,
) -> Json raise @mtc.InputError {
  let handle = acquire("network", Some(source), settings, build=config())
  defer handle.close()
  handle.json()
}

///|
/// Ask the TensorRT ONNX parser for supported subgraphs and diagnostics.
/// Parser support alone cannot guarantee that the builder will succeed.
pub fn capability(
  source : Source,
  settings? : Options,
) -> Json raise @mtc.InputError {
  let handle = acquire("capability", Some(source), settings, build=config())
  defer handle.close()
  handle.json()
}

///|
/// Build an engine from ONNX and return owned serialized buffers.
pub fn build(
  source : Source,
  settings? : Options,
  builder? : Config,
) -> BuildResult raise @mtc.InputError {
  let spec = if builder is Some(x) { x } else { config() }
  let handle = acquire("build", Some(source), settings, build=spec)
  defer handle.close()
  let timing_cache = if spec.collect_timing {
    Some(handle.bytes(2))
  } else {
    None
  }
  let metadata = handle.json()
  guard metadata is Object(fields) else {
    raise @mtc.InvalidInput("invalid TensorRT build metadata")
  }
  let record = fields.remove_and_get("tactics")
  let tactics = if spec.collect_tactics {
    guard record is Some(data) else {
      raise @mtc.InvalidInput("missing tactic replay")
    }
    Some(@tactics.parse(data.stringify()))
  } else {
    None
  }
  let calibration_cache = if spec.calibration is Some(_) {
    let bytes = handle.bytes(6)
    if bytes.is_empty() {
      None
    } else {
      Some(bytes)
    }
  } else {
    None
  }
  {
    engine: handle.bytes(1),
    timing_cache,
    calibration_cache,
    metadata,
    tactics,
  }
}

///|
/// Inspect a trusted engine, including all optimization profiles. Optional
/// layer details depend on the profiling verbosity used when building it.
pub fn inspect(
  source : Source,
  settings? : Options,
  layers~ : Bool = false,
) -> Json raise @mtc.InputError {
  let handle = acquire("inspect", Some(source), settings)
  defer handle.close()
  let result = handle.json()
  if layers && result is Object(map) {
    map["inspector"] = handle.json(kind=5)
  }
  result
}
