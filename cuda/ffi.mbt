// SPDX-License-Identifier: Apache-2.0

///|
// Every native handle owns a reference to the runtime function table.
priv type Handle

///|
#borrow(library)
extern "C" fn load(library : Bytes, device : Int32) -> Handle = "mtc_cuda_open"

///|
#borrow(self)
extern "C" fn Handle::release(self : Handle) -> Unit = "mtc_cuda_release"

///|
#borrow(self)
extern "C" fn Handle::message(self : Handle) -> Bytes = "mtc_cuda_message"

///|
#borrow(self)
extern "C" fn Handle::query(self : Handle, kind : Int32) -> Int32 = "mtc_cuda_query"

///|
#borrow(self)
extern "C" fn Handle::allocate(self : Handle, size : Int32) -> Handle = "mtc_cuda_allocate"

///|
#borrow(self)
extern "C" fn Handle::stream(self : Handle, pinned_limit : Int32) -> Handle = "mtc_cuda_stream"

///|
#borrow(self)
extern "C" fn Handle::pinned(self : Handle) -> UInt64 = "mtc_cuda_pinned"

///|
#borrow(self)
extern "C" fn Handle::synchronize(self : Handle) -> Unit = "mtc_cuda_sync"

///|
#borrow(self)
extern "C" fn Handle::pointer(self : Handle) -> UInt64 = "mtc_cuda_pointer"

///|
#borrow(self, data)
extern "C" fn Handle::upload(self : Handle, data : Bytes) -> Unit = "mtc_cuda_upload"

///|
#borrow(self)
extern "C" fn Handle::download(
  self : Handle,
  offset : Int32,
  size : Int32,
) -> Bytes = "mtc_cuda_download"

///|
#borrow(self, buffer, data)
extern "C" fn Handle::enqueue(
  self : Handle,
  buffer : Handle,
  offset : Int32,
  size : Int32,
  data : Bytes,
  upload : Bool,
) -> Handle = "mtc_cuda_enqueue"

///|
#borrow(self)
extern "C" fn Handle::finish(self : Handle, download : Bool) -> Bytes = "mtc_cuda_finish"

///|
fn Handle::check(self : Handle) -> Unit raise @mtc.InputError {
  let message = self.message()
  if !message.is_empty() {
    raise @mtc.InvalidInput(@utf8.decode_lossy(message))
  }
}
