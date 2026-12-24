// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy cuda/cuda.py. MoonBit handles retain their
// native allocation and use explicit completion for asynchronous copies.

///|
/// CUDA's integer versions are major * 1000 + minor * 10. The driver field
/// is the newest CUDA API supported by the driver, not its package version.
#derive(ToJson)
pub struct RuntimeInfo {
  runtime_version : Int32
  driver_version : Int32
  device_count : Int32
}

///|
/// Visible ordinal and compute capability of one device.
#derive(ToJson)
pub struct DeviceInfo {
  index : Int32
  compute_major : Int32
  compute_minor : Int32
}

///|
/// An open runtime on a visible device. Arrays and streams can outlive
/// this handle. Close each resource when its caller is done.
struct Device {
  handle : Handle
  details : DeviceInfo
}

///|
fn connect(index : Int32, library : String?) -> Handle raise @mtc.InputError {
  let path = match library {
    Some(path) => Some(path)
    None => @env.get_env_var("MTC_CUDA_RUNTIME")
  }
  guard !(path is Some(s) && s.is_blank()) else {
    raise @mtc.InvalidInput("expected a nonempty CUDA runtime path")
  }
  let h = load(@utf8.encode(path.unwrap_or("") + "\u0000"), index)
  h.check()
  h
}

///|
/// Query the runtime without allocating buffers. An explicit trusted
/// library path overrides MTC_CUDA_RUNTIME and the platform search path.
pub fn runtime(library? : String) -> RuntimeInfo raise @mtc.InputError {
  let h = connect(-1, library)
  defer h.release()
  {
    runtime_version: h.query(0),
    driver_version: h.query(1),
    device_count: h.query(2),
  }
}

///|
/// Select a device by its ordinal after CUDA_VISIBLE_DEVICES filtering.
/// Each operation restores the previously selected device on return.
pub fn open(
  device~ : Int32 = 0,
  library? : String,
) -> Device raise @mtc.InputError {
  guard device >= 0 else {
    raise @mtc.InvalidInput("expected a nonnegative CUDA device index")
  }
  let handle = connect(device, library)
  let details = {
    index: device,
    compute_major: handle.query(3),
    compute_minor: handle.query(4),
  }
  { handle, details, }
}

///|
/// Metadata captured at open time, available after close.
pub fn Device::info(self : Device) -> DeviceInfo {
  self.details
}

///|
/// Release the device handle without resetting the shared CUDA context.
pub fn Device::close(self : Device) -> Unit {
  self.handle.release()
}
