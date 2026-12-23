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
  provider : Int32
  device : Int32
  threads : Int32
  optimization : Int32
  disable_cpu : Bool
}

///|
/// Configure the CPU, CUDA or TensorRT provider. Set MTC_ONNXRUNTIME_LIBRARY
/// or pass library to specify the shared library instead of system lookup.
/// Disable CPU fallback to reject graphs with unassigned GPU nodes.
pub fn options(
  provider~ : String = "cpu",
  device~ : Int32 = 0,
  threads~ : Int32 = 0,
  optimization~ : String = "all",
  library? : String,
  allow_cpu_fallback~ : Bool = true,
) -> Options raise @mtc.InputError {
  let backend = match provider.to_lower() {
    "cpu" | "cpuexecutionprovider" => 0
    "cuda" | "cudaexecutionprovider" => 1
    "tensorrt" | "tensorrtexecutionprovider" => 2
    _ =>
      raise @mtc.InvalidInput("unsupported ONNX Runtime provider: \{provider}")
  }
  let level = match optimization {
    "disabled" => 0
    "basic" => 1
    "extended" => 2
    "all" => 99
    _ =>
      raise @mtc.InvalidInput(
        "invalid graph optimization level: \{optimization}",
      )
  }
  guard device >= 0 && threads >= 0 && (backend != 0 || device == 0) else {
    raise @mtc.InvalidInput("invalid device or CPU thread count")
  }
  let library = library.unwrap_or(
    @env.get_env_var("MTC_ONNXRUNTIME_LIBRARY").unwrap_or(""),
  )
  {
    library,
    provider: backend,
    device,
    threads,
    optimization: level,
    disable_cpu: backend != 0 && !allow_cpu_fallback,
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
  let handle = open_native(
    c_string(path),
    data,
    c_string(settings.library),
    settings.optimization,
    settings.threads,
    settings.provider,
    settings.device,
    if settings.disable_cpu {
      1
    } else {
      0
    },
  )
  let err = handle.error()
  if !err.is_empty() {
    handle.close()
    raise @mtc.InvalidInput(@utf8.decode_lossy(err))
  }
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
/// Inspect the selected library without creating an environment or loading
/// a model. Fail if the selected provider is absent from this runtime build.
pub fn runtime(settings? : Options) -> RuntimeInfo raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let handle = probe_native(c_string(config.library))
  defer handle.close()
  handle.check()
  let providers = ReadOnlyArray::makei(handle.provider_count(), i => {
    identifier(handle.provider(i))
  })
  let expected = match config.provider {
    1 => "CUDAExecutionProvider"
    2 => "TensorrtExecutionProvider"
    _ => "CPUExecutionProvider"
  }
  guard providers.contains(expected) else {
    raise @mtc.InvalidInput(
      "\{expected} is unavailable in this ONNX Runtime build",
    )
  }
  { version: identifier(handle.version()), providers, }
}
