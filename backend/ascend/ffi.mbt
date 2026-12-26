// SPDX-License-Identifier: Apache-2.0

///|
priv type Handle

///|
#borrow(library, path)
extern "C" fn open_native(
  library : Bytes,
  path : Bytes,
  device : Int32,
) -> Handle = "mtc_acl_open"

///|
#borrow(self)
extern "C" fn Handle::close(self : Handle) -> Unit = "mtc_acl_close"

///|
#borrow(self)
extern "C" fn Handle::error(self : Handle) -> Bytes = "mtc_acl_error"

///|
#borrow(self)
extern "C" fn Handle::soc(self : Handle) -> Bytes = "mtc_acl_soc"

///|
#borrow(self)
extern "C" fn Handle::count(self : Handle, kind : Int32) -> Int32 = "mtc_acl_count"

///|
#borrow(self)
extern "C" fn Handle::name(self : Handle, kind : Int32, index : Int32) -> Bytes = "mtc_acl_name"

///|
#borrow(self)
extern "C" fn Handle::spec(
  self : Handle,
  kind : Int32,
  index : Int32,
) -> FixedArray[Int32] = "mtc_acl_spec"

///|
#borrow(self)
extern "C" fn Handle::batch_sizes(self : Handle) -> FixedArray[Int32] = "mtc_acl_batches"

///|
#borrow(self)
extern "C" fn Handle::current_shape(
  self : Handle,
  index : Int32,
) -> FixedArray[Int32] = "mtc_acl_shape"

///|
#borrow(self, feed)
extern "C" fn Handle::infer(
  self : Handle,
  feed : FixedArray[Bytes],
  batch : Int32,
) -> FixedArray[Bytes] = "mtc_acl_infer"

///|
#borrow(self)
extern "C" fn Handle::seconds(self : Handle) -> Double = "mtc_acl_seconds"

///|
fn Handle::check(self : Handle) -> Unit raise @mtc.InputError {
  let message = self.error()
  if !message.is_empty() {
    raise @mtc.InvalidInput(@utf8.decode_lossy(message))
  }
}
