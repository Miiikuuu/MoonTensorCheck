// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/onnxrt/loader.py. Load the runtime on
// activation through its versioned C API, without importing Python.

///|
/// ONNX graph from a file or a self-contained serialized model. Use File
/// for graphs with external weight files so the runtime can resolve them.
pub(all) enum Model {
  File(String)
  Memory(Bytes)
}

///|
/// Validated session settings. The runtime is selected when the loader
/// creates a session, so merely constructing these options loads no code.
struct Options {
  library : String
  providers : ReadOnlyArray[String]
  partial_names : Bool
  device : Int32
  threads : Int32
  optimization : Int32
  disable_cpu : Bool
}

///|
/// Configure one provider or an ordered list for a single ONNX Runtime
/// session. List entries resolve against the selected runtime on activation.
/// Use MTC_ONNXRUNTIME_LIBRARY or library to select a runtime build.
pub fn options(
  provider? : String,
  providers? : ArrayView[String],
  device~ : Int32 = 0,
  threads~ : Int32 = 0,
  optimization~ : String = "all",
  library? : String,
  allow_cpu_fallback~ : Bool = true,
) -> Options raise @mtc.InputError {
  let requested = provider_requests(provider, providers)
  let level = match optimization {
    "disabled" | "ORT_DISABLE_ALL" => 0
    "basic" | "ORT_ENABLE_BASIC" => 1
    "extended" | "ORT_ENABLE_EXTENDED" => 2
    "all" | "ORT_ENABLE_ALL" => 99
    _ =>
      raise @mtc.InvalidInput(
        "invalid graph optimization level: \{optimization}",
      )
  }
  let cpu = requested.length() == 1 && is_cpu(requested[0])
  guard device >= 0 && threads >= 0 && (!cpu || device == 0) else {
    raise @mtc.InvalidInput("invalid device or CPU thread count")
  }
  guard providers is None || allow_cpu_fallback || !requested.any(is_cpu) else {
    raise @mtc.InvalidInput(
      "explicit CPU provider conflicts with disabled CPU fallback",
    )
  }
  let library = library.unwrap_or(
    @env.get_env_var("MTC_ONNXRUNTIME_LIBRARY").unwrap_or(""),
  )
  {
    library,
    providers: requested,
    partial_names: providers is Some(_),
    device,
    threads,
    optimization: level,
    disable_cpu: !allow_cpu_fallback && !(providers is None && cpu),
  }
}

///|
fn c_string(text : String) -> Bytes raise @mtc.InputError {
  guard !text.contains("\u{0000}") else {
    raise @mtc.InvalidInput("NUL in path")
  }
  @utf8.encode(text + "\u{0000}")
}

///|
fn open_model(
  model : Model,
  settings : Options,
) -> Handle raise @mtc.InputError {
  let (path, data) = match model {
    File(path) if !path.is_blank() => (path, b"")
    Memory(bytes) if !bytes.is_empty() => ("", bytes)
    _ => raise @mtc.InvalidInput("empty model path or model buffer")
  }
  let filename = c_string(path)
  let handle = probe_native(c_string(settings.library))
  errdefer handle.close()
  handle.check()
  let available = handle.providers()
  let indices = settings.provider_indices(available[:])
  handle.create_session(
    filename,
    data,
    settings.optimization,
    settings.threads,
    indices,
    settings.device,
    if settings.disable_cpu {
      1
    } else {
      0
    },
  )
  handle.check()
  handle
}

///|
/// Ordered model input and output names, types and symbolic shapes.
#derive(ToJson)
pub struct ModelInfo {
  inputs : ReadOnlyArray[@mtc.TensorSpec]
  outputs : ReadOnlyArray[@mtc.TensorSpec]
}

///|
fn identifier(bytes : Bytes) -> String raise @mtc.InputError {
  @utf8.decode(bytes, ignore_bom=false) catch {
    _ => raise @mtc.InvalidInput("model name is not UTF-8")
  }
}

///|
fn Handle::describe_port(
  self : Handle,
  kind : Int32,
  i : Int32,
) -> @mtc.TensorSpec raise @mtc.InputError {
  let name = identifier(self.name(kind, i))
  let code = self.describe(kind, i)
  self.check()
  guard @mtc.DataType::from_onnx(code) is Some(dtype) else {
    raise @mtc.InvalidInput("\{name}: unsupported ONNX element type \{code}")
  }
  let shape : Array[@mtc.Dimension] = Array::makei(self.rank(), j => {
    let dim = self.dim(j)
    if dim >= 0 {
      Fixed(dim)
    } else {
      let symbol = identifier(self.symbol(j))
      if symbol.is_empty() {
        Dynamic
      } else {
        Symbol(symbol)
      }
    }
  })
  @mtc.spec(name, dtype.name(), shape)
}

///|
fn Handle::info(self : Handle) -> ModelInfo raise @mtc.InputError {
  let inputs = ReadOnlyArray::makei(self.count(0), i => self.describe_port(0, i))
  let outputs = ReadOnlyArray::makei(self.count(1), i => {
    self.describe_port(1, i)
  })
  { inputs, outputs, }
}

///|
/// Open a model, read its runtime metadata and release the session.
pub fn inspect(
  model : Model,
  settings? : Options,
) -> ModelInfo raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let handle = open_model(model, config)
  defer handle.close()
  handle.info()
}

///|
/// Runtime version and execution providers advertised by this build. The
/// provider libraries, drivers and actual graph are checked during activation.
#derive(ToJson)
pub struct RuntimeInfo {
  version : String
  providers : ReadOnlyArray[String]
}

///|
/// Inspect the selected library without loading a model. By default, resolve
/// names only. Set verify=true to also register providers on temporary
/// session options. A successful registration does not prove node placement.
pub fn runtime(
  settings? : Options,
  verify~ : Bool = false,
) -> RuntimeInfo raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let handle = probe_native(c_string(config.library))
  defer handle.close()
  handle.check()
  let providers = handle.providers()
  let indices = config.provider_indices(providers[:])
  if verify {
    handle.verify_providers(indices, config.device)
    handle.check()
  }
  { version: identifier(handle.version()), providers, }
}
