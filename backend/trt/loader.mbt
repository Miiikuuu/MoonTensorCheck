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
// The plugin registry is process-local. A registered Python creator and
// its TensorRT session must share one interpreter for their full lifetime.
priv enum Connection {
  Native(Handle)
  Worker(@worker.Session)
}

///|
fn Connection::close(self : Connection) -> Unit {
  match self {
    Native(handle) => handle.close()
    Worker(session) => session.close()
  }
}

///|
fn Connection::json(self : Connection) -> Json raise @mtc.InputError {
  match self {
    Native(handle) => handle.json()
    Worker(session) => {
      let info = session.info()
      if info is Object(fields) && fields.get("result") is Some(doc) {
        doc
      } else {
        info
      }
    }
  }
}

///|
fn acquire(
  action : String,
  source : Source?,
  settings : Options?,
  build? : Config,
  layers~ : Bool = false,
  attributes~ : Bool = false,
) -> Connection raise @mtc.InputError {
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
    "allocation_strategy": @json.to_json(opts.allocation_strategy.name()),
    "debug_tensor_limit": @json.to_json(capture_limit(settings)),
    "weight_streaming_budget": opts.weight_budget.unwrap_or(Json::null()),
    "network_attributes": @json.to_json(attributes),
    "build": if build is Some(spec) {
      @json.to_json(spec)
    } else {
      Json::null()
    },
  }
  let samples : FixedArray[Bytes] = if build is Some(spec) &&
    spec.calibration is Some(calibrator) {
    calibrator.buffers
  } else {
    []
  }
  if !opts.python_plugins.is_empty() {
    let config : Json = {
      "request": request,
      "library": @json.to_json(opts.library),
      "plugins": @json.to_json(opts.python_plugins),
      "layers": @json.to_json(layers),
    }
    let attachments = [data]
    for sample in samples {
      attachments.push(sample)
    }
    let session = @worker.start(
      python_plugins_code,
      config,
      attachments~,
      interpreter?=@env.get_env_var("MTC_TRT_PYTHON"),
      timeout_ms=opts.timeout_ms,
    )
    return Worker(session)
  }
  let handle = open_native(
    @utf8.encode(opts.library + "\u0000"),
    @utf8.encode(request.stringify() + "\u0000"),
    data,
    samples,
  )
  errdefer handle.close()
  handle.check()
  Native(handle)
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
/// Include selected scalar and vector parameters with attributes=true.
/// Constant weights are never embedded in the report.
pub fn network(
  source : Source,
  settings? : Options,
  outputs? : OutputSelection,
  io? : IOConstraints,
  diagnostics? : Diagnostics,
  strongly_typed~ : Bool = false,
  parser? : OnnxParserOptions,
  attributes~ : Bool = false,
) -> Json raise @mtc.InputError {
  let handle = acquire(
    "network",
    Some(source),
    settings,
    build=config(outputs?, io?, diagnostics?, strongly_typed~, parser?),
    attributes~,
  )
  defer handle.close()
  let result = handle.json()
  verify_parser(result, parser)
  verify_selection(result, outputs)
  verify_io(result, io)
  verify_diagnostics(result, diagnostics)
  result
}

///|
/// Ask the TensorRT ONNX parser for supported subgraphs and diagnostics.
/// Parser support alone cannot guarantee that the builder will succeed.
pub fn capability(
  source : Source,
  settings? : Options,
  parser? : OnnxParserOptions,
) -> Json raise @mtc.InputError {
  let handle = acquire(
    "capability",
    Some(source),
    settings,
    build=config(parser?),
  )
  defer handle.close()
  let result = handle.json()
  verify_parser(result, parser)
  result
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
  let metadata = handle.json()
  verify_selection(metadata, spec.outputs)
  verify_io(metadata, spec.io)
  verify_diagnostics(metadata, spec.diagnostics)
  guard metadata is Object(fields) else {
    raise @mtc.InvalidInput("invalid TensorRT build metadata")
  }
  verify_controls(fields, spec.controls)
  verify_parser(metadata, spec.parser)
  guard !spec.weight_streaming || fields.get("weight_streaming") is Some(True) else {
    raise @mtc.InvalidInput(
      "missing TensorRT weight streaming, rebuild the optional module",
    )
  }
  if spec.preview_features is Some(preview) {
    guard fields.get("preview_features") == Some(@json.to_json(preview)) else {
      raise @mtc.InvalidInput(
        "missing TensorRT preview features, rebuild the optional module",
      )
    }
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
  let (engine, timing, calibration) = match handle {
    Native(raw) =>
      (
        raw.bytes(1),
        if spec.collect_timing {
          raw.bytes(2)
        } else {
          b""
        },
        if spec.calibration is Some(_) {
          raw.bytes(6)
        } else {
          b""
        },
      )
    Worker(session) => {
      let (outputs, _) = session.packed().infer([])
      guard outputs[:] is [plan, timing, calibration] &&
        plan.name == "engine" &&
        plan.dtype == U8 &&
        timing.name == "timing" &&
        timing.dtype == U8 &&
        calibration.name == "calibration" &&
        calibration.dtype == U8 else {
        raise @mtc.InvalidInput("malformed TensorRT build response")
      }
      (plan.data, timing.data, calibration.data)
    }
  }
  guard !engine.is_empty() else {
    raise @mtc.InvalidInput("empty TensorRT engine")
  }
  {
    engine,
    timing_cache: if spec.collect_timing {
      Some(timing)
    } else {
      None
    },
    calibration_cache: if calibration.is_empty() {
      None
    } else {
      Some(calibration)
    },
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
  let handle = acquire("inspect", Some(source), settings, layers~)
  defer handle.close()
  let result = handle.json()
  verify_memory_options(result, settings)
  if layers && handle is Native(raw) && result is Object(map) {
    map["inspector"] = raw.json(kind=5)
  }
  result
}
