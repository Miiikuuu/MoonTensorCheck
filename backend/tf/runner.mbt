// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/tf/runner.py and loader.py. TensorFlow
// stays in a separate interpreter for the lifetime of an active session.

///|
/// A trusted TensorFlow graph, Keras file, checkpoint directory or SavedModel.
pub(all) enum Model {
  Frozen(String)
  Keras(String)
  Checkpoint(String, String?)
  SavedModel(String, String)
}

///|
/// TensorFlow session settings validated before interpreter startup.
struct Options {
  config : Json
  timeout_ms : Int32
}

///|
fn valid_ports(ports : Array[String]?) -> Bool {
  if ports is Some(names) {
    let seen = Map([])
    if names.is_empty() {
      return false
    }
    for key in names {
      let label = if key.split_once("=") is Some((label, port)) {
        if port.is_blank() {
          return false
        }
        label.to_owned()
      } else {
        key
      }
      if label.is_blank() || seen.contains(label) {
        return false
      }
      seen[label] = true
    }
  }
  true
}

///|
/// Configure input and output bindings using PORT or ALIAS=PORT.
/// A lone "*" selects port zero of each numeric graph operation.
/// Optional output paths create new artifacts on session activation.
pub fn options(
  model : Model,
  inputs? : Array[String],
  outputs? : Array[String],
  device~ : String = "cpu",
  threads~ : Int32 = 1,
  gpu_memory_fraction~ : Double = 0.9,
  allow_growth~ : Bool = false,
  use_xla~ : Bool = false,
  optimize~ : Bool = false,
  timeline_dir? : String,
  save_pb? : String,
  tensorboard_dir? : String,
  timeout_ms~ : Int32 = 120000,
) -> Options raise @mtc.InputError {
  let (kind, path) = match model {
    Frozen(p) => ("frozen", p)
    Keras(p) => ("keras", p)
    Checkpoint(p, _) => ("checkpoint", p)
    SavedModel(p, _) => ("saved-model", p)
  }
  guard !path.is_blank() &&
    !path.contains("\u0000") &&
    timeout_ms > 0 &&
    threads > 0 &&
    gpu_memory_fraction > 0 &&
    gpu_memory_fraction <= 1 &&
    valid_ports(inputs) &&
    valid_ports(outputs) else {
    raise @mtc.InvalidInput(
      "invalid TensorFlow model, port bindings, thread count, memory fraction or timeout",
    )
  }
  guard device == "cpu" ||
    device == "cuda" ||
    (
      device.has_prefix("cuda:") &&
      device.length() > 5 &&
      device[5:].iter().all(c => c >= '0' && c <= '9')
    ) else {
    raise @mtc.InvalidInput("expected cpu, cuda or cuda:N for TensorFlow")
  }
  let ckpt = if model is Checkpoint(_, name) { name } else { None }
  if ckpt is Some(name) &&
    (
      name.is_blank() ||
      name.contains_any(chars="/\\") ||
      name == "." ||
      name == ".."
    ) {
    raise @mtc.InvalidInput("expected checkpoint base name")
  }
  let signature = if model is SavedModel(_, name) { Some(name) } else { None }
  let config : Json = {
    "format": @json.to_json(kind),
    "path": @json.to_json(path),
    "inputs": @worker.optional(inputs),
    "outputs": @worker.optional(outputs),
    "device": @json.to_json(device),
    "threads": @json.to_json(threads),
    "fraction": @json.to_json(gpu_memory_fraction),
    "growth": @json.to_json(allow_growth),
    "xla": @json.to_json(use_xla),
    "optimize": @json.to_json(optimize),
    "timeline": @worker.optional(timeline_dir),
    "save_pb": @worker.optional(save_pb),
    "tensorboard": @worker.optional(tensorboard_dir),
    "ckpt": @worker.optional(ckpt),
    "signature": @worker.optional(signature),
  }
  { config, timeout_ms, }
}

///|
let tensorflow_adapter : String = graph_code + "\n" + adapter_code

///|
/// Activate a TensorFlow graph and inspect port aliases, shapes and runtime.
pub fn inspect(settings : Options) -> Json raise @mtc.InputError {
  let session = @worker.start(
    tensorflow_adapter,
    settings.config,
    interpreter?=@env.get_env_var("MTC_TF_PYTHON"),
    timeout_ms=settings.timeout_ms,
  )
  defer session.close()
  session.info()
}

///|
/// Create a lazy graph runner. Timings measure Session.run and exclude
/// worker communication, output serialization and timeline generation.
pub fn runner(
  settings : Options,
  name~ : String = "tf",
) -> @base.Runner raise @mtc.InputError {
  @worker.runner(
    name,
    tensorflow_adapter,
    settings.config,
    interpreter?=@env.get_env_var("MTC_TF_PYTHON"),
    timeout_ms=settings.timeout_ms,
  )
}

///|
/// Persistent worker with a packed tensor interface.
pub using @worker {type PackedSession}

///|
/// Open a worker for pre-packed inputs. Call close when finished.
pub fn open_packed(settings : Options) -> PackedSession raise @mtc.InputError {
  @worker.start(
    tensorflow_adapter,
    settings.config,
    interpreter?=@env.get_env_var("MTC_TF_PYTHON"),
    timeout_ms=settings.timeout_ms,
  ).packed()
}
