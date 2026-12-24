// SPDX-License-Identifier: Apache-2.0

///|
/// The plan bytes remain valid after the SDK worker exits.
pub struct BuildResult {
  engine : Bytes
  metadata : Json
}

///|
fn adapter() -> String {
  config_code + "\n" + runner_code
}

///|
fn start(
  request : Json,
  timeout : Int32,
  attachments~ : ArrayView[Bytes] = [],
) -> @worker.Session raise @mtc.InputError {
  @worker.start(
    adapter(),
    request,
    interpreter?=@env.get_env_var("MTC_RTX_PYTHON"),
    timeout_ms=timeout,
    attachments~,
  )
}

///|
fn result(info : Json) -> Json raise @mtc.InputError {
  guard info is Object(fields) && fields.get("result") is Some(doc) else {
    raise @mtc.InvalidInput("missing TensorRT-RTX worker result")
  }
  doc
}

///|
/// Query the SDK version and supported target names without opening a device.
pub fn runtime(timeout_ms~ : Int32 = 120000) -> Json raise @mtc.InputError {
  let session = start({ "action": "runtime" }, timeout_ms)
  defer session.close()
  result(session.info())
}

///|
/// Parse ONNX metadata offline or inspect a trusted, serialized engine on a GPU.
pub fn inspect(
  source : Source,
  builder? : Config,
  settings? : Options,
  layers~ : Bool = false,
) -> Json raise @mtc.InputError {
  let opts = if settings is Some(value) { value } else { options() }
  let session = start(
    opts.request("inspect", source, builder, layers~),
    opts.timeout_ms,
    attachments=source.attachments()[:],
  )
  defer session.close()
  result(session.info())
}

///|
/// Compile an ONNX file, resolving external weights relative to the file.
pub fn build(
  path : String,
  builder? : Config,
  settings? : Options,
) -> BuildResult raise @mtc.InputError {
  compile_source(Onnx(path), builder, settings)
}

///|
/// Compile a trusted self-contained ONNX ModelProto in the SDK worker.
/// Pass a file to build instead if initializers refer to external data.
pub fn build_bytes(
  model : Bytes,
  builder? : Config,
  settings? : Options,
) -> BuildResult raise @mtc.InputError {
  compile_source(Memory(model), builder, settings)
}

///|
fn compile_source(
  source : Source,
  builder : Config?,
  settings : Options?,
) -> BuildResult raise @mtc.InputError {
  let opts = if settings is Some(value) { value } else { options() }
  let session = start(
    opts.request("build", source, builder),
    opts.timeout_ms,
    attachments=source.attachments()[:],
  ).packed()
  defer session.close()
  let metadata = result(session.info())
  let (outputs, _) = session.infer([])
  guard outputs[:] is [plan] &&
    plan.name == "engine" &&
    plan.dtype == U8 &&
    !plan.data.is_empty() else {
    raise @mtc.InvalidInput("missing TensorRT-RTX plan bytes")
  }
  { engine: plan.data, metadata, }
}

///|
/// Run a plan or compile once on activation. Only trusted local files should
/// be used. Each worker owns a separate SDK instance and CUDA stream.
pub fn runner(
  source : Source,
  builder? : Config,
  settings? : Options,
  name~ : String = "rtx",
) -> @base.Runner raise @mtc.InputError {
  let opts = if settings is Some(value) { value } else { options() }
  @worker.runner(
    name,
    adapter(),
    opts.request("run", source, builder),
    interpreter?=@env.get_env_var("MTC_RTX_PYTHON"),
    timeout_ms=opts.timeout_ms,
    attachments=source.attachments()[:],
  )
}

///|
/// Persistent worker with packed host tensor inputs and owned outputs.
pub using @worker {type PackedSession}

///|
/// Open a packed session. Release it promptly with defer session.close().
pub fn open_packed(
  source : Source,
  builder? : Config,
  settings? : Options,
) -> PackedSession raise @mtc.InputError {
  let opts = if settings is Some(value) { value } else { options() }
  start(
    opts.request("run", source, builder),
    opts.timeout_ms,
    attachments=source.attachments()[:],
  ).packed()
}
