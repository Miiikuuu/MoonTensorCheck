// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's backend/pyt/runner.py. Explicit trusted sources
// can load a module factory, torch.export program or legacy TorchScript file.

///|
/// Trusted PyTorch model. Python takes the source path and a no-argument
/// factory function name. Serialized programs require explicit signatures.
pub(all) enum Model {
  Python(String, String)
  Exported(String)
  TorchScript(String)
}

///|
/// Validated model configuration. The Python factory can declare INPUT_METADATA
/// and OUTPUT_NAMES, overridden by explicit arguments to this constructor.
struct Options {
  config : Json
  timeout_ms : Int32
}

///|
/// Configure PyTorch without importing it. Each runner uses an independent
/// process selected by MTC_PYT_PYTHON, MTC_PYTHON or the python on PATH.
pub fn options(
  model : Model,
  inputs? : @mtc.TensorMetadata,
  outputs? : Array[String],
  device~ : String = "cpu",
  timeout_ms~ : Int32 = 120000,
) -> Options raise @mtc.InputError {
  let (kind, path, loader) = match model {
    Python(path, loader) => ("python", path, loader)
    Exported(path) => ("export", path, "")
    TorchScript(path) => ("torchscript", path, "")
  }
  guard !path.is_blank() &&
    !path.contains("\u0000") &&
    timeout_ms > 0 &&
    (if kind == "python" {
      !loader.is_blank()
    } else {
      inputs is Some(_) && outputs is Some(_)
    }) else {
    raise @mtc.InvalidInput(
      "provide a model, a positive timeout and explicit input metadata and outputs for torch.export or TorchScript",
    )
  }
  guard device == "cpu" ||
    device == "cuda" ||
    (
      device.has_prefix("cuda:") &&
      device.length() > 5 &&
      device[5:].iter().all(c => c >= '0' && c <= '9')
    ) else {
    raise @mtc.InvalidInput("expected cpu, cuda or cuda:N for PyTorch")
  }
  if outputs is Some(names) {
    let seen = Map([])
    guard !names.is_empty() else {
      raise @mtc.InvalidInput("missing PyTorch outputs")
    }
    for name in names {
      guard !name.is_blank() && !seen.contains(name) else {
        raise @mtc.InvalidInput("blank or repeated PyTorch output: \{name}")
      }
      seen[name] = true
    }
  }
  let config : Json = {
    "kind": @json.to_json(kind),
    "path": @json.to_json(path),
    "loader": @json.to_json(loader),
    "metadata": @worker.optional(inputs),
    "outputs": @worker.optional(outputs),
    "device": @json.to_json(device),
  }
  { config, timeout_ms, }
}

///|
/// Load a trusted model and export its input contract, output names and device.
pub fn inspect(settings : Options) -> Json raise @mtc.InputError {
  let session = @worker.start(
    adapter_code,
    settings.config,
    interpreter?=@env.get_env_var("MTC_PYT_PYTHON"),
    timeout_ms=settings.timeout_ms,
  )
  defer session.close()
  session.info()
}

///|
/// Create a lazy PyTorch runner. Inputs are bound in metadata order.
/// Report synchronized forward time excluding host transfers.
pub fn runner(
  settings : Options,
  name~ : String = "pyt",
) -> @base.Runner raise @mtc.InputError {
  @worker.runner(
    name,
    adapter_code,
    settings.config,
    interpreter?=@env.get_env_var("MTC_PYT_PYTHON"),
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
    adapter_code,
    settings.config,
    interpreter?=@env.get_env_var("MTC_PYT_PYTHON"),
    timeout_ms=settings.timeout_ms,
  ).packed()
}
