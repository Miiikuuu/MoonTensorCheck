// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy cuda/cuda.py. MoonBit handles retain their
// native allocation and use explicit completion for asynchronous copies.

///|
/// One ordered CUDA stream. Enqueue operations on arrays created by the
/// same Device. Synchronize explicitly before other streams use the data.
struct Stream {
  handle : Handle
}

///|
/// An in-flight upload retains its source or staging until wait or close.
struct Upload {
  ticket : Handle
}

///|
/// A download retains the requested layout, even if the original array is
/// resized or closed before the result is collected.
struct Download {
  ticket : Handle
  name : String
  kind : @mtc.DataType
  dimensions : ReadOnlyArray[Int32]
}

///|
/// Create an ordered CUDA stream. Cache at most pinned_limit bytes of page-
/// locked host memory per direction (default 512 KiB). Set it to zero to
/// disable pinning. Larger or overlapping transfers retain ordinary host
/// storage and can block the caller while CUDA stages a copy.
pub fn Device::stream(
  self : Device,
  pinned_limit~ : Int32 = 512 * 1024,
) -> Stream raise @mtc.InputError {
  guard pinned_limit >= 0 else {
    raise @mtc.InvalidInput("expected a nonnegative CUDA pinned limit")
  }
  let handle = self.handle.stream(pinned_limit)
  handle.check()
  { handle, }
}

///|
/// Page-locked host bytes owned by this stream, including pending tickets.
/// Closing releases unused slots immediately and busy slots after completion.
pub fn Stream::pinned_bytes(self : Stream) -> UInt64 {
  self.handle.pinned()
}

///|
/// Borrow the native stream for same-process use until close.
pub fn Stream::pointer(self : Stream) -> UInt64 raise @mtc.InputError {
  let address = self.handle.pointer()
  self.handle.check()
  address
}

///|
/// Block the caller until earlier operations on this stream have completed.
pub fn Stream::synchronize(self : Stream) -> Unit raise @mtc.InputError {
  self.handle.synchronize()
  self.handle.check()
}

///|
/// Schedule an upload. Retain the ticket until its result is needed.
/// Waiting makes any borrowed staging available for reuse.
pub fn Stream::upload(
  self : Stream,
  array : DeviceArray,
  input : @mtc.PackedTensor,
) -> Upload raise @mtc.InputError {
  array.validate_upload(input)
  let ticket = self.handle.enqueue(
    array.storage,
    0,
    array.size,
    input.data,
    true,
  )
  ticket.check()
  { ticket, }
}

///|
/// Schedule a read after earlier operations on this stream. The result
/// becomes a normal, independent CPU tensor when wait returns.
pub fn Stream::download(
  self : Stream,
  view : DeviceView,
  name~ : String = "output",
) -> Download raise @mtc.InputError {
  view.check()
  guard !name.is_blank() else { raise @mtc.InvalidInput("blank tensor name") }
  let ticket = self.handle.enqueue(
    view.owner.storage,
    view.offset,
    view.size,
    b"",
    false,
  )
  ticket.check()
  { ticket, name, kind: view.kind, dimensions: view.dimensions, }
}

///|
/// Wait once. Other transfers on this stream may still be pending.
pub fn Upload::wait(self : Upload) -> Unit raise @mtc.InputError {
  ignore(self.ticket.finish(false))
  self.ticket.check()
}

///|
/// Retrieve the host tensor once and release this transfer's resources.
pub fn Download::wait(
  self : Download,
) -> @mtc.PackedTensor raise @mtc.InputError {
  let data = self.ticket.finish(true)
  self.ticket.check()
  @mtc.PackedTensor::new(
    data,
    name=self.name,
    dtype=self.kind,
    shape=self.dimensions,
  )
}

///|
/// Wait if needed and release the staging. Safe to call after wait.
pub fn Upload::close(self : Upload) -> Unit {
  self.ticket.release()
}

///|
/// Discard the result, waiting if needed. Safe to call after wait.
pub fn Download::close(self : Download) -> Unit {
  self.ticket.release()
}

///|
/// Destroy the stream. Tickets already issued can still be collected.
pub fn Stream::close(self : Stream) -> Unit {
  self.handle.release()
}
