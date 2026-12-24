// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/tensorrt_rtx/config.py. Check target
// selection locally before asking the isolated SDK for supported values.

///|
/// Validated configuration for an ONNX to TensorRT-RTX build.
struct Config {
  json : Json
}

///|
/// Use explicit (major, minor) compute capabilities or target the current
/// GPU. With neither option, keep the SDK's default targets. Dynamic input
/// dimensions default to 1 unless profiles are supplied. Workspace is bytes.
pub fn config(
  use_gpu~ : Bool = false,
  compute_capabilities~ : ArrayView[(Int32, Int32)] = [],
  profiles~ : ArrayView[Map[String, @trt.ShapeRange]] = [],
  workspace? : Int64,
  tf32~ : Bool = false,
) -> Config raise @mtc.InputError {
  guard !use_gpu || compute_capabilities.is_empty() else {
    raise @mtc.InvalidInput(
      "--use-gpu and --compute-capabilities are mutually exclusive",
    )
  }
  let targets = []
  for (major, minor) in compute_capabilities {
    guard major > 0 && major <= 99 && minor >= 0 && minor <= 9 else {
      raise @mtc.InvalidInput("invalid compute capability: \{major}.\{minor}")
    }
    let name = "SM\{major}\{minor}"
    guard !targets.contains(name) else {
      raise @mtc.InvalidInput("duplicate compute capability: \{name}")
    }
    targets.push(name)
  }
  if workspace is Some(size) && size <= 0L {
    raise @mtc.InvalidInput("workspace must be positive")
  }
  for profile in profiles {
    guard !profile.is_empty() else {
      raise @mtc.InvalidInput("empty TensorRT-RTX profile")
    }
    for name, _ in profile {
      valid_text(name)
    }
  }
  let json : Json = {
    "use_gpu": @json.to_json(use_gpu),
    "capabilities": @json.to_json(targets),
    "profiles": @json.to_json(profiles),
    "tf32": @json.to_json(tf32),
    "workspace": @worker.optional(workspace.map(n => n.to_string())),
  }
  { json, }
}

///|
/// One trusted ONNX model (a file or self-contained ModelProto) or a
/// serialized TensorRT-RTX engine file. Use a path for external weights.
pub(all) enum Source {
  Onnx(String)
  Memory(Bytes)
  Engine(String)
}

///|
fn Source::attachments(self : Source) -> Array[Bytes] {
  match self {
    Memory(data) => [data]
    _ => []
  }
}

///|
fn valid_text(value : String) -> Unit raise @mtc.InputError {
  guard !value.is_blank() && !value.contains("\u0000") else {
    raise @mtc.InvalidInput("expected a TensorRT-RTX name or path")
  }
}

///|
/// Per-session device, optimization profile and JIT runtime cache settings.
struct Options {
  device : Int32
  profile : Int32
  load_cache : String?
  save_cache : String?
  specialization : String
  timeout_ms : Int32
}

///|
/// Choose lazy, eager or no dynamic-shape specialization. A new runtime cache
/// is saved after successful inference. Existing output files are rejected.
pub fn options(
  device~ : Int32 = 0,
  profile~ : Int32 = 0,
  load_cache? : String,
  save_cache? : String,
  specialization~ : String = "lazy",
  timeout_ms~ : Int32 = 120000,
) -> Options raise @mtc.InputError {
  guard device >= 0 && profile >= 0 && timeout_ms > 0 else {
    raise @mtc.InvalidInput(
      "expected nonnegative device and profile and a positive timeout",
    )
  }
  guard specialization is ("lazy" | "eager" | "none") else {
    raise @mtc.InvalidInput(
      "expected TensorRT-RTX specialization lazy, eager or none",
    )
  }
  for path in [load_cache, save_cache] {
    if path is Some(value) {
      valid_text(value)
    }
  }
  if load_cache is Some(_) && load_cache == save_cache {
    raise @mtc.InvalidInput("use different input and output runtime caches")
  }
  { device, profile, load_cache, save_cache, specialization, timeout_ms, }
}

///|
fn Options::request(
  self : Options,
  action : String,
  source : Source,
  builder : Config?,
  layers~ : Bool = false,
) -> Json raise @mtc.InputError {
  if action != "run" &&
    (
      self.load_cache is Some(_) ||
      self.save_cache is Some(_) ||
      self.specialization != "lazy"
    ) {
    raise @mtc.InvalidInput(
      "runtime caches and specialization require inference",
    )
  }
  let path = match source {
    Onnx(path) => Some(path)
    Memory(data) => {
      guard !data.is_empty() else {
        raise @mtc.InvalidInput("empty ONNX model")
      }
      None
    }
    Engine(path) => {
      guard builder is None else {
        raise @mtc.InvalidInput("builder settings require an ONNX source")
      }
      Some(path)
    }
  }
  if path is Some(file) {
    valid_text(file)
  }
  if action != "run" && !(source is Engine(_)) && self.profile != 0 {
    raise @mtc.InvalidInput("profile selection requires an engine")
  }
  let config = match builder {
    Some(settings) => settings
    None => config()
  }
  {
    "action": @json.to_json(action),
    "path": @worker.optional(path),
    "engine": @json.to_json(source is Engine(_)),
    "builder": config.json,
    "layers": @json.to_json(layers),
    "device": @json.to_json(self.device),
    "profile": @json.to_json(self.profile),
    "load_cache": @worker.optional(self.load_cache),
    "save_cache": @worker.optional(self.save_cache),
    "specialization": @json.to_json(self.specialization),
  }
}
