// SPDX-License-Identifier: Apache-2.0

///|
priv enum RunnerKind {
  Ort
  Trt
  PluginRef
  Pyt
  Tf
}

///|
fn RunnerKind::prefix(self : RunnerKind) -> String {
  match self {
    Ort => "onnxrt"
    Trt => "trt"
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
// Expand one model into multiple backend requests before allocating any
// engines. Use stable ORT, TensorRT, reference ordering for runner names.
fn BackendOptions::plan(
  self : BackendOptions,
  paths : Array[String],
  trt : TrtArgs,
  onnxrt~ : Bool,
  pluginref~ : Bool,
) -> Array[RunnerSpec] raise @mtc.InputError {
  let direct = trt.flags.contains("--trt")
  let ort = onnxrt || !self.providers.is_empty()
  let multi = (direct && ort) || (pluginref && (ort || direct))
  guard !multi || (paths.length() == 1 && !engine_path(paths[0])) else {
    raise @mtc.InvalidInput(
      "use one ONNX model when comparing different backends",
    )
  }
  guard !pluginref || !paths.any(engine_path) else {
    raise @mtc.InvalidInput("--pluginref requires an ONNX model")
  }
  guard self.providers.length() <= 1 ||
    (
      !paths.any(engine_path) &&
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
      let kind : RunnerKind = if engine_path(path) {
        Trt
      } else if ort {
        Ort
      } else if direct {
        Trt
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
  if pluginref && (direct || ort) {
    selected.push({ path: paths[0], kind: PluginRef, })
  }
  let builds = selected
    .iter()
    .filter(s => s.kind is Trt && !engine_path(s.path))
    .count()
  let has_trt = selected.any(s => s.kind is Trt)
  let has_ort = selected.any(s => s.kind is Ort)
  guard trt.is_empty() || has_trt else {
    raise @mtc.InvalidInput(
      "TensorRT options require --trt or a serialized engine",
    )
  }
  guard !trt.has_builder_args() || builds > 0 else {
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
  guard has_ort || has_trt || self.device is None else {
    raise @mtc.InvalidInput("--device requires ONNX Runtime or TensorRT")
  }
  guard !(trt.values.contains("--save-engine") ||
    trt.values.contains("--save-timing-cache") ||
    trt.values.contains("--calibration-cache") ||
    trt.values.contains("--save-tactics")) ||
    builds == 1 else {
    raise @mtc.InvalidInput(
      "saving TensorRT artifacts requires a single builder",
    )
  }
  selected
}
