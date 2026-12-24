// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy cuda/cuda.py. MoonBit handles retain their
// native allocation and use explicit completion for asynchronous copies.

///|
/// Reusable dense device storage. Fill it before reading, including after a
/// resize that increases capacity. Closing an array invalidates its views.
struct DeviceArray {
  mut storage : Handle
  kind : @mtc.DataType
  mut dimensions : ReadOnlyArray[Int32]
  mut size : Int32
  mut allocated : Int32
  mut generation : Int64
  mut closed : Bool
}

///|
/// Borrow a read-only range of an array. Resizing or closing the owner
/// invalidates the view, even if a previous address is later reused.
struct DeviceView {
  owner : DeviceArray
  generation : Int64
  kind : @mtc.DataType
  dimensions : ReadOnlyArray[Int32]
  offset : Int32
  size : Int32
}

///|
fn checked_size(
  shape : ReadOnlyArray[Int32],
  dtype : @mtc.DataType,
) -> Int32 raise @mtc.InputError {
  let count = @mtc.element_count("CUDA", shape)
  let width = dtype.itemsize()
  guard count <= @int.MAX_VALUE / width else {
    raise @mtc.InvalidInput("CUDA tensor exceeds packed byte limit")
  }
  count * width
}

///|
/// Use an empty shape for a scalar. A dimension of zero needs no device storage.
pub fn Device::array(
  self : Device,
  shape : ReadOnlyArray[Int32],
  dtype~ : @mtc.DataType = F32,
) -> DeviceArray raise @mtc.InputError {
  let size = checked_size(shape, dtype)
  let storage = self.handle.allocate(size)
  storage.check()
  {
    storage,
    kind: dtype,
    dimensions: shape,
    size,
    allocated: size,
    generation: 0L,
    closed: false,
  }
}

///|
/// Allocate a flat byte buffer for use with typed views.
pub fn Device::raw(
  self : Device,
  size : Int32,
) -> DeviceArray raise @mtc.InputError {
  self.array([size], dtype=U8)
}

///|
fn DeviceArray::check(self : DeviceArray) -> Unit raise @mtc.InputError {
  guard !self.closed else { raise @mtc.InvalidInput("CUDA array is closed") }
}

///|
fn DeviceView::check(self : DeviceView) -> Unit raise @mtc.InputError {
  self.owner.check()
  guard self.generation == self.owner.generation else {
    raise @mtc.InvalidInput("CUDA view invalidated by resize")
  }
}

///|
/// The storage element type is fixed for the lifetime of this array.
pub fn DeviceArray::dtype(self : DeviceArray) -> @mtc.DataType {
  self.kind
}

///|
/// Current logical dimensions. Closed arrays report a zero-length vector.
pub fn DeviceArray::shape(self : DeviceArray) -> ReadOnlyArray[Int32] {
  self.dimensions
}

///|
/// Bytes occupied by the logical shape, excluding spare capacity.
pub fn DeviceArray::nbytes(self : DeviceArray) -> Int32 {
  self.size
}

///|
/// Number of allocated bytes, including capacity retained after shrinking.
pub fn DeviceArray::capacity(self : DeviceArray) -> Int32 {
  self.allocated
}

///|
/// Change the logical extent. Shrinking reuses storage. If growing requires
/// a new allocation, its contents are unspecified. A failed resize keeps
/// the current shape, storage and views.
pub fn DeviceArray::resize(
  self : DeviceArray,
  shape : ReadOnlyArray[Int32],
) -> Unit raise @mtc.InputError {
  self.check()
  let size = checked_size(shape, self.kind)
  if shape == self.dimensions {
    return
  }
  if size > self.allocated {
    let replacement = self.storage.allocate(size)
    replacement.check()
    self.storage.release()
    self.storage = replacement
    self.allocated = size
  }
  self.dimensions = shape
  self.size = size
  self.generation = self.generation + 1L
}

///|
/// Reinterpret all or part of the current logical range. The offset is
/// measured in bytes and must be aligned to the requested element size.
pub fn DeviceArray::view(
  self : DeviceArray,
  shape? : ReadOnlyArray[Int32],
  dtype? : @mtc.DataType,
  offset~ : Int32 = 0,
) -> DeviceView raise @mtc.InputError {
  self.check()
  let dimensions = shape.unwrap_or(self.dimensions)
  let kind = dtype.unwrap_or(self.kind)
  let size = checked_size(dimensions, kind)
  guard offset >= 0 &&
    offset <= self.size &&
    size <= self.size - offset &&
    offset % kind.itemsize() == 0 else {
    raise @mtc.InvalidInput(
      "unaligned CUDA view or range exceeds logical array size",
    )
  }
  { owner: self, generation: self.generation, kind, dimensions, offset, size, }
}

///|
/// The element type selected when this view was created.
pub fn DeviceView::dtype(self : DeviceView) -> @mtc.DataType {
  self.kind
}

///|
/// The dimensions captured by this view.
pub fn DeviceView::shape(self : DeviceView) -> ReadOnlyArray[Int32] {
  self.dimensions
}

///|
/// Logical byte length captured by this view.
pub fn DeviceView::nbytes(self : DeviceView) -> Int32 {
  self.size
}

///|
/// Borrow the same-process address until resize or close. Keep the owner
/// alive and synchronize any native users before changing storage.
pub fn DeviceArray::pointer(self : DeviceArray) -> UInt64 raise @mtc.InputError {
  self.check()
  self.storage.pointer()
}

///|
/// Same lifetime as the array pointer. An empty allocation has address 0.
pub fn DeviceView::pointer(self : DeviceView) -> UInt64 raise @mtc.InputError {
  self.check()
  self.owner.pointer() + self.offset.to_uint64()
}

///|
fn DeviceArray::validate_upload(
  self : DeviceArray,
  tensor : @mtc.PackedTensor,
) -> Unit raise @mtc.InputError {
  self.check()
  guard self.kind == tensor.dtype &&
    self.dimensions == tensor.shape &&
    self.size == tensor.data.length() else {
    raise @mtc.InvalidInput(
      "\{tensor.name}: CUDA upload dtype or shape mismatch",
    )
  }
}

///|
/// Copy a packed tensor to the device, preserving every bit.
pub fn DeviceArray::copy_from(
  self : DeviceArray,
  tensor : @mtc.PackedTensor,
) -> Unit raise @mtc.InputError {
  self.validate_upload(tensor)
  self.storage.upload(tensor.data)
  self.storage.check()
}

///|
/// Return a newly owned packed tensor. No numeric conversion is performed.
pub fn DeviceView::copy_to(
  self : DeviceView,
  name~ : String = "output",
) -> @mtc.PackedTensor raise @mtc.InputError {
  self.check()
  guard !name.is_blank() else { raise @mtc.InvalidInput("blank tensor name") }
  let h = self.owner.storage
  let data = h.download(self.offset, self.size)
  h.check()
  @mtc.PackedTensor::new(data, name~, dtype=self.kind, shape=self.dimensions)
}

///|
/// Return an owned host copy of the whole logical array.
pub fn DeviceArray::copy_to(
  self : DeviceArray,
  name~ : String = "output",
) -> @mtc.PackedTensor raise @mtc.InputError {
  self.view().copy_to(name~)
}

///|
/// Release the allocation after the last pending transfer and invalidate all views.
pub fn DeviceArray::close(self : DeviceArray) -> Unit {
  if !self.closed {
    self.closed = true
    self.size = 0
    self.allocated = 0
    self.dimensions = [0]
    self.storage.release()
  }
}
