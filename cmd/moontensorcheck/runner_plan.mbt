// SPDX-License-Identifier: Apache-2.0

///|
priv enum RunnerKind {
  Ort
  Ascend
  Trt
  Rtx
  PluginRef
  Pyt
  Tf
}

///|
fn RunnerKind::prefix(self : RunnerKind) -> String {
  match self {
    Ort => "onnxrt"
    Ascend => "ascend"
    Trt => "trt"
    Rtx => "rtx"
    PluginRef => "pluginref"
    Pyt => "pyt"
    Tf => "tf"
  }
}

///|
priv struct RunnerSpec {
  path : String
  kind : RunnerKind
}

///|
// Variable-length provider and device lists can precede the model paths.
fn is_backend_model_path(value : String) -> Bool {
  value.to_lower().has_suffix(".onnx") ||
  engine_path(value) ||
  om_path(value) ||
  rtx_path(value)
}

///|
fn BackendOptions::read_devices(
  self : BackendOptions,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  guard self.devices.is_empty() else {
    raise @mtc.InvalidInput("duplicate --devices")
  }
  let limit = list_end(args, i + 1)
  let mut end = i + 1
  while end < limit && !is_backend_model_path(args[end]) {
    let device = integer_option(args, i, None, offset=end - i)
    guard device >= 0 else {
      raise @mtc.InvalidInput("--devices requires non-negative device IDs")
    }
    self.devices.push(device)
    end += 1
  }
  guard end > i + 1 else {
    raise @mtc.InvalidInput(
      "--devices requires a device ID for each live runner",
    )
  }
  end
}

///|
// Resolve IDs after one model has expanded into its final set of runners.
// An isolated worker must use the original runner index, even for a subset.
fn BackendOptions::device_for(self : BackendOptions, index : Int32) -> Int32? {
  if self.devices.is_empty() {
    self.device
  } else {
    Some(self.devices[index])
  }
}

///|
fn BackendOptions::validate_devices(
  self : BackendOptions,
  selected : ArrayView[RunnerSpec],
) -> Unit raise @mtc.InputError {
  if self.devices.is_empty() {
    return
  }
  guard self.device is None else {
    raise @mtc.InvalidInput("choose --device or --devices")
  }
  guard self.devices.length() == selected.length() else {
    raise @mtc.InvalidInput("--devices expects one ID for each live runner")
  }
  for i, spec in selected {
    match spec.kind {
      Ort => ignore(self.options(index=i))
      Ascend => ignore(self.ascend_options(index=i))
      Trt | Rtx => ()
      PluginRef | Pyt | Tf =>
        raise @mtc.InvalidInput(
          "--devices supports ONNX Runtime, AscendCL, TensorRT and TensorRT-RTX",
        )
    }
  }
}

///|
// Expand one model into multiple backend requests before allocating any
// engines. Use stable ORT, TensorRT, RTX, reference ordering for runner names.
fn BackendOptions::plan(
  self : BackendOptions,
  paths : Array[String],
  trt : TrtArgs,
  rtx : RtxArgs,
  onnxrt~ : Bool,
  pluginref~ : Bool,
) -> Array[RunnerSpec] raise @mtc.InputError {
  let has_om = paths.any(om_path)
  guard has_om || !self.raw_om_names else {
    raise @mtc.InvalidInput("--ascend-raw-names requires a .om model")
  }
  if has_om && self.devices.is_empty() {
    ignore(self.ascend_options())
  }
  let direct = trt.flags.contains("--trt")
  let ort = onnxrt || self.has_providers()
  guard self.priority.is_empty() ||
    paths.any(path => !om_path(path) && !engine_path(path) && !rtx_path(path)) else {
    raise @mtc.InvalidInput("--providers requires an ONNX Runtime model")
  }
  let multi = (direct && ort) ||
    (rtx.enabled && (ort || direct)) ||
    (pluginref && (ort || direct || rtx.enabled))
  guard !multi || (paths.length() == 1 && !engine_path(paths[0]) && !has_om) else {
    raise @mtc.InvalidInput(
      "use one ONNX model when comparing different backends",
    )
  }
  guard !pluginref || (!paths.any(engine_path) && !has_om) else {
    raise @mtc.InvalidInput("--pluginref requires an ONNX model")
  }
  guard self.providers.length() <= 1 ||
    (
      !paths.any(engine_path) &&
      !has_om &&
      (paths.length() == 1 || self.providers.length() == paths.length())
    ) else {
    raise @mtc.InvalidInput(
      "provide one --provider for all ONNX models, one per model, or several for one model",
    )
  }
  let selected = []
  if paths.length() == 1 && self.providers.length() > 1 {
    for _ in self.providers {
      selected.push(RunnerSpec::{ path: paths[0], kind: Ort, })
    }
  } else {
    for path in paths {
      let kind : RunnerKind = if om_path(path) {
        Ascend
      } else if rtx_path(path) || (engine_path(path) && rtx.enabled) {
        Rtx
      } else if engine_path(path) {
        Trt
      } else if ort {
        Ort
      } else if direct {
        Trt
      } else if rtx.enabled {
        Rtx
      } else if pluginref {
        PluginRef
      } else {
        Ort
      }
      selected.push(RunnerSpec::{ path, kind, })
    }
  }
  if direct && ort {
    selected.push({ path: paths[0], kind: Trt, })
  }
  if rtx.enabled && (direct || ort) {
    selected.push({ path: paths[0], kind: Rtx, })
  }
  if pluginref && (direct || ort || rtx.enabled) {
    selected.push({ path: paths[0], kind: PluginRef, })
  }
  let builds = selected
    .iter()
    .filter(s => s.kind is Trt && !engine_path(s.path))
    .count()
  let has_trt = selected.any(s => s.kind is Trt)
  guard builds == 0 ||
    !trt.values.contains("--weight-streaming-budget") ||
    trt.flags.contains("--weight-streaming") else {
    raise @mtc.InvalidInput(
      "new engines need --weight-streaming to set a weight streaming budget",
    )
  }
  let has_ort = selected.any(s => s.kind is Ort)
  let rtx_count = selected.iter().filter(s => s.kind is Rtx).count()
  let rtx_builds = selected
    .iter()
    .filter(s => s.kind is Rtx && !engine_path(s.path))
    .count()
  guard rtx_count > 0 || rtx.is_empty() else {
    raise @mtc.InvalidInput(
      "TensorRT-RTX options require --rtx or a .rtx engine",
    )
  }
  guard rtx_builds > 0 || !rtx.building() else {
    raise @mtc.InvalidInput("TensorRT-RTX targets require an ONNX model")
  }
  guard rtx_count == 1 || !rtx.values.contains("--save-runtime-cache") else {
    raise @mtc.InvalidInput(
      "saving a runtime cache requires one TensorRT-RTX runner",
    )
  }
  if rtx_count > 0 && !has_trt {
    check_rtx_args(trt)
  }
  guard !trt.values.contains("--save-engine") || builds + rtx_builds == 1 else {
    raise @mtc.InvalidInput("saving an engine requires a single builder")
  }
  guard trt.is_empty() || has_trt || rtx_count > 0 else {
    raise @mtc.InvalidInput(
      "TensorRT options require --trt or a serialized engine",
    )
  }
  guard !trt.has_builder_args() || builds > 0 || rtx_builds > 0 else {
    raise @mtc.InvalidInput("builder options require an ONNX model and --trt")
  }
  guard has_ort ||
    (
      !ort &&
      self.threads is None &&
      self.optimization is None &&
      !self.no_cpu_fallback
    ) else {
    raise @mtc.InvalidInput("ONNX Runtime options need an ONNX runner")
  }
  guard has_ort || has_trt || has_om || rtx_count > 0 || self.device is None else {
    raise @mtc.InvalidInput(
      "--device requires ONNX Runtime, TensorRT or AscendCL",
    )
  }
  guard !(trt.values.contains("--save-timing-cache") ||
    trt.values.contains("--calibration-cache") ||
    trt.values.contains("--save-tactics")) ||
    builds == 1 else {
    raise @mtc.InvalidInput(
      "saving TensorRT artifacts requires a single builder",
    )
  }
  selected
}
