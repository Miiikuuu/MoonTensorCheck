// SPDX-License-Identifier: Apache-2.0

///|
// An abstract MoonBit object carries the native finalizer in ort.c.
priv type Handle

///|
#borrow(self, path, model, providers)
extern "C" fn Handle::create_session(
  self : Handle,
  path : Bytes,
  model : Bytes,
  optimization : Int32,
  threads : Int32,
  providers : FixedArray[Int32],
  device : Int32,
  disable_cpu : Int32,
) -> Unit = "mtc_ort_create_session"

///|
#borrow(self, providers)
extern "C" fn Handle::verify_providers(
  self : Handle,
  providers : FixedArray[Int32],
  device : Int32,
) -> Unit = "mtc_ort_verify_providers"

///|
#borrow(self)
extern "C" fn Handle::error(self : Handle) -> Bytes = "mtc_ort_error"

///|
#borrow(self)
extern "C" fn Handle::close(self : Handle) -> Unit = "mtc_ort_close"

///|
#borrow(self)
extern "C" fn Handle::reset(self : Handle) -> Unit = "mtc_ort_reset"

///|
#borrow(self)
extern "C" fn Handle::count(self : Handle, output : Int32) -> Int32 = "mtc_ort_count"

///|
#borrow(self)
extern "C" fn Handle::name(
  self : Handle,
  output : Int32,
  index : Int32,
) -> Bytes = "mtc_ort_name"

///|
#borrow(self)
extern "C" fn Handle::describe(
  self : Handle,
  kind : Int32,
  index : Int32,
) -> Int32 = "mtc_ort_describe"

///|
#borrow(self)
extern "C" fn Handle::rank(self : Handle) -> Int32 = "mtc_ort_rank"

///|
#borrow(self)
extern "C" fn Handle::dim(self : Handle, axis : Int32) -> Int32 = "mtc_ort_dim"

///|
#borrow(self)
extern "C" fn Handle::symbol(self : Handle, axis : Int32) -> Bytes = "mtc_ort_symbol"

///|
#borrow(self, shape, data)
extern "C" fn Handle::bind(
  self : Handle,
  index : Int32,
  dtype : Int32,
  shape : FixedArray[Int64],
  data : Bytes,
) -> Int32 = "mtc_ort_bind"

///|
#borrow(self, shape, data)
extern "C" fn Handle::bind_floats(
  self : Handle,
  index : Int32,
  dtype : Int32,
  shape : FixedArray[Int64],
  data : ReadOnlyArray[Double],
) -> Int32 = "mtc_ort_bind_floats"

///|
#borrow(self)
extern "C" fn Handle::output_floats(
  self : Handle,
  index : Int32,
  dtype : Int32,
) -> ReadOnlyArray[Double] = "mtc_ort_output_floats"

///|
#borrow(self)
extern "C" fn Handle::run(self : Handle) -> Int32 = "mtc_ort_run"

///|
#borrow(self)
extern "C" fn Handle::output(self : Handle, index : Int32) -> Bytes = "mtc_ort_output"

///|
fn Handle::check(self : Handle) -> Unit raise @mtc.InputError {
  let err = self.error()
  if !err.is_empty() {
    raise @mtc.InvalidInput(@utf8.decode_lossy(err))
  }
}

///|
#borrow(library)
extern "C" fn probe_native(library : Bytes) -> Handle = "mtc_ort_probe"

///|
#borrow(self)
extern "C" fn Handle::version(self : Handle) -> Bytes = "mtc_ort_version"

///|
#borrow(self)
extern "C" fn Handle::provider_count(self : Handle) -> Int32 = "mtc_ort_provider_count"

///|
#borrow(self)
extern "C" fn Handle::provider(self : Handle, i : Int32) -> Bytes = "mtc_ort_provider"
