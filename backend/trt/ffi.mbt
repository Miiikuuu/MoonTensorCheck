// SPDX-License-Identifier: Apache-2.0

///|
// An idempotent external-object finalizer releases the session and module.
priv type Handle

///|
#borrow(library, options, data, calibration)
extern "C" fn open_native(
  library : Bytes,
  options : Bytes,
  data : Bytes,
  calibration : FixedArray[Bytes],
) -> Handle = "mtc_trt_open"

///|
#borrow(self)
extern "C" fn Handle::close(self : Handle) -> Unit = "mtc_trt_close"

///|
#borrow(self)
extern "C" fn Handle::error(self : Handle) -> Bytes = "mtc_trt_error"

///|
#borrow(self, shape, data)
extern "C" fn Handle::bind(
  self : Handle,
  index : Int32,
  shape : FixedArray[Int32],
  data : Bytes,
) -> Unit = "mtc_trt_bind"

///|
#borrow(self)
extern "C" fn Handle::run(self : Handle) -> Unit = "mtc_trt_run"

///|
#borrow(self)
extern "C" fn Handle::dims(self : Handle, index : Int32) -> FixedArray[Int32] = "mtc_trt_dims"

///|
#borrow(self)
extern "C" fn Handle::fetch(
  self : Handle,
  kind : Int32,
  index : Int32,
) -> Bytes = "mtc_trt_fetch"

///|
fn Handle::check(self : Handle) -> Unit raise @mtc.InputError {
  let error = self.error()
  if !error.is_empty() {
    raise @mtc.InvalidInput(@utf8.decode_lossy(error))
  }
}

///|
fn Handle::bytes(
  self : Handle,
  kind : Int32,
  index~ : Int32 = 0,
) -> Bytes raise @mtc.InputError {
  let result = self.fetch(kind, index)
  self.check()
  result
}

///|
fn Handle::json(self : Handle, kind~ : Int32 = 0) -> Json raise @mtc.InputError {
  let bytes = self.bytes(kind)
  @json.parse(@utf8.decode_lossy(bytes), preserve_number_repr=true) catch {
    e => raise @mtc.InvalidInput("invalid TensorRT response: \{e}")
  }
}

///|
#borrow(self, shape, data)
extern "C" fn Handle::bind_f32(
  self : Handle,
  index : Int32,
  shape : FixedArray[Int32],
  data : ReadOnlyArray[Double],
) -> Unit = "mtc_trt_bind_f32"

///|
#borrow(self)
extern "C" fn Handle::output_f32(
  self : Handle,
  index : Int32,
) -> ReadOnlyArray[Double] = "mtc_trt_output_f32"

///|
fn Handle::shape(
  self : Handle,
  i : Int32,
) -> ReadOnlyArray[Int32] raise @mtc.InputError {
  let dims = self.dims(i)
  self.check()
  ReadOnlyArray::makei(dims.length(), j => dims[j])
}
