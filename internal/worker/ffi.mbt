// SPDX-License-Identifier: Apache-2.0

///|
priv type Handle

///|
#borrow(python, code)
extern "C" fn launch(
  python : Bytes,
  code : Bytes,
  timeout_ms : Int32,
) -> Handle = "mtc_worker_open"

///|
#borrow(self)
extern "C" fn Handle::error(self : Handle) -> Bytes = "mtc_worker_error"

///|
#borrow(self)
extern "C" fn Handle::release(self : Handle) -> Unit = "mtc_worker_close"

///|
#borrow(self)
extern "C" fn Handle::begin(self : Handle) -> Unit = "mtc_worker_begin"

///|
#borrow(self, data)
extern "C" fn Handle::send(self : Handle, data : Bytes) -> Int32 = "mtc_worker_write"

///|
#borrow(self)
extern "C" fn Handle::receive(self : Handle, expected : Int32) -> Bytes = "mtc_worker_read"

///|
fn Handle::check(self : Handle) -> Unit raise @mtc.InputError {
  let message = self.error()
  if !message.is_empty() {
    raise @mtc.InvalidInput(@utf8.decode_lossy(message))
  }
}

///|
fn Handle::write(self : Handle, bytes : Bytes) -> Unit raise @mtc.InputError {
  if self.send(bytes) == 0 {
    self.check()
    raise @mtc.InvalidInput("failed to send frame to Python")
  }
}

///|
fn Handle::request(self : Handle, header : Json) -> Unit raise @mtc.InputError {
  let text = @utf8.encode(header.stringify())
  guard text.length() <= 16777216 else {
    raise @mtc.InvalidInput("framework metadata too large")
  }
  self.begin()
  self.write(text)
}

///|
fn Handle::response(
  self : Handle,
  preserve_number_repr~ : Bool = false,
) -> Json raise @mtc.InputError {
  let data = self.receive(-1)
  self.check()
  decode_response(data, preserve_number_repr~)
}

///|
fn decode_response(
  data : Bytes,
  preserve_number_repr~ : Bool,
) -> Json raise @mtc.InputError {
  let doc = @json.parse(
    @utf8.decode_lossy(data),
    preserve_number_repr~,
    reject_duplicate_keys=true,
  ) catch {
    e => raise @mtc.InvalidInput("invalid Python response: \{e}")
  }
  if doc is Object(fields) && fields.get("error") is Some(String(reason)) {
    raise @mtc.InvalidInput("Python worker failed: \{reason}")
  }
  doc
}

///|
extern "C" fn native_le() -> Int32 = "mtc_worker_native_le"

///|
#borrow(self, data)
extern "C" fn Handle::put_bytes(self : Handle, data : Bytes) -> Int32 = "mtc_worker_put_bytes"

///|
#borrow(self)
extern "C" fn Handle::get_bytes(self : Handle, n : Int32) -> Bytes = "mtc_worker_get_bytes"

///|
#borrow(self, data)
extern "C" fn Handle::put_floats(
  self : Handle,
  data : ReadOnlyArray[Double],
  wide : Int32,
) -> Int32 = "mtc_worker_put_floats"

///|
#borrow(self)
extern "C" fn Handle::get_floats(
  self : Handle,
  n : Int32,
  wide : Int32,
) -> ReadOnlyArray[Double] = "mtc_worker_get_floats"
