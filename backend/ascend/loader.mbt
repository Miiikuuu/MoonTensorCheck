// SPDX-License-Identifier: Apache-2.0

///|
/// The visible CANN device index, AscendCL library and output name policy.
struct Options {
  device : Int32
  library : Bytes
  raw_names : Bool
}

///|
fn path_bytes(value : String) -> Bytes raise @mtc.InputError {
  guard !value.contains("\u{0000}") else {
    raise @mtc.InvalidInput("NUL in Ascend path")
  }
  @utf8.encode(value + "\u{0000}")
}

///|
/// Configure an OM runner without touching CANN. The loader defaults to
/// MTC_ASCENDCL_LIBRARY or the system libascendcl.so. Use raw_names to keep
/// ATC node and slot prefixes on outputs.
pub fn options(
  device~ : Int32 = 0,
  library? : String,
  raw_names~ : Bool = false,
) -> Options raise @mtc.InputError {
  guard device >= 0 else {
    raise @mtc.InvalidInput("Ascend device must be non-negative")
  }
  let path = library.unwrap_or(
    @env.get_env_var("MTC_ASCENDCL_LIBRARY").unwrap_or(""),
  )
  { device, library: path_bytes(path), raw_names, }
}

///|
/// Runtime discovery uses CANN's logical device count, not physical card IDs.
#derive(ToJson)
pub struct RuntimeInfo {
  soc : String
  device_count : Int32
}

///|
/// Probe AscendCL without loading a model or creating a device context.
pub fn runtime(library? : String) -> RuntimeInfo raise @mtc.InputError {
  let config = options(library?)
  let handle = open_native(config.library, b"\x00", 0)
  defer handle.close()
  handle.check()
  let soc = @utf8.decode_lossy(handle.soc())
  handle.check()
  { soc, device_count: handle.count(2), }
}

///|
fn model_path(path : String) -> Bytes raise @mtc.InputError {
  guard !path.is_blank() else { raise @mtc.InvalidInput("empty OM model path") }
  path_bytes(path)
}

///|
fn load(
  path : Bytes,
  settings : Options,
) -> (Handle, ModelInfo) raise @mtc.InputError {
  let handle = open_native(settings.library, path, settings.device)
  errdefer handle.close()
  handle.check()
  let sizes = handle.batch_sizes()
  let sorted = Array::makei(sizes.length(), i => sizes[i])
  sorted.sort()
  let batches = ReadOnlyArray::from_array(sorted)
  let max_batch = if batches.is_empty() {
    0
  } else {
    batches[batches.length() - 1]
  }
  let inputs = handle.bindings(0, normalize=false, max_batch~)
  guard batches.is_empty() || inputs.any(port => port.batched()) else {
    raise @mtc.InvalidInput("OM batch control without a dynamic input")
  }
  let outputs = handle.bindings(1, normalize=!settings.raw_names)
  (handle, { inputs, outputs, batches, })
}

///|
/// Validate and describe a trusted OM model on the selected device.
pub fn inspect(
  path : String,
  settings? : Options,
) -> ModelInfo raise @mtc.InputError {
  let config = if settings is Some(x) { x } else { options() }
  let (handle, info) = load(model_path(path), config)
  defer handle.close()
  info
}
