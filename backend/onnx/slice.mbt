// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/multi_device/subtool/shard.py. Keep the
// wire representation, including sub-byte and floating-point bit patterns.

///|
fn storage_bits(dtype : String) -> Int32? {
  if @mtc.DataType::parse(dtype) is Some(kind) {
    return Some(kind.itemsize() * 8)
  }
  match dtype {
    "uint2" | "int2" => Some(2)
    "int4" | "uint4" | "float4e2m1" => Some(4)
    "float8e4m3fn"
    | "float8e4m3fnuz"
    | "float8e5m2"
    | "float8e5m2fnuz"
    | "float8e8m0" => Some(8)
    _ => None
  }
}

///|
// A file range can be larger than a MoonBit buffer. Check the element
// product first, then scale by bytes without overflowing a bit count.
fn Weight::storage_length(self : Weight) -> Int64 raise @mtc.InputError {
  guard storage_bits(self.dtype) is Some(width) else {
    raise @mtc.InvalidInput(
      "\{self.name}: expected a fixed-width numeric initializer",
    )
  }
  if self.shape.contains(0) {
    return 0L
  }
  let mut count = 1L
  for dim in self.shape {
    guard dim > 0 && count <= 0x7fff_ffff_ffff_ffffL / dim.to_int64() else {
      raise @mtc.InvalidInput(
        "\{self.name}: initializer element count overflows",
      )
    }
    count *= dim.to_int64()
  }
  if width < 8 {
    let per_byte = (8 / width).to_int64()
    return (count - 1L) / per_byte + 1L
  }
  let bytes = (width / 8).to_int64()
  guard count <= 0x7fff_ffff_ffff_ffffL / bytes else {
    raise @mtc.InvalidInput("\{self.name}: initializer byte length overflows")
  }
  count * bytes
}

///|
fn Weight::byte_count(self : Weight) -> Int32 raise @mtc.InputError {
  let size = self.storage_length()
  guard size <= @int.MAX_VALUE.to_int64() else {
    raise @mtc.InvalidInput("\{self.name}: initializer exceeds byte limit")
  }
  size.to_int()
}

///|
// Extended low-precision formats are read as opaque packed bytes. Avoid
// rounding them through the comparator's floating-point representation.
fn Message::packed_payload(
  self : Message,
  info : Weight,
) -> BytesView raise @mtc.InputError {
  if @mtc.DataType::parse(info.dtype) is Some(_) {
    return self.payload(info)
  }
  let length = info.byte_count()
  guard self.one(3) is None &&
    info.external_data is None &&
    self.number(14) == 0L &&
    !self.fields.any(f => f.tag is (4 | 6 | 7 | 10 | 11)) else {
    raise @mtc.InvalidInput(
      "\{info.name}: incompatible packed initializer fields",
    )
  }
  if self.one(9) is Some(raw) {
    let data = raw.blob()
    guard data.length() == length && self.all(5).is_empty() else {
      raise @mtc.InvalidInput("\{info.name}: invalid packed initializer size")
    }
    return data
  }
  let bytes = self.integers(5)
  guard bytes.length() == length && bytes.all(x => x >= 0L && x <= 255L) else {
    raise @mtc.InvalidInput("\{info.name}: expected packed byte values")
  }
  Bytes::makei(length, i => bytes[i].to_int().to_byte())[:]
}

///|
fn partition_bytes(
  data : BytesView,
  width : Int32,
  rows : Int32,
  row_size : Int32,
  ranks : Int32,
  rank : Int32,
) -> BytesView {
  let block = row_size / ranks
  if width >= 8 || block % (8 / width) == 0 {
    let stride = (block.to_int64() * width.to_int64() / 8L).to_int()
    if rows == 1 {
      return data[rank * stride:(rank + 1) * stride]
    }
    let out = @buffer.Buffer(capacity=rows * stride)
    for i in 0..<rows {
      let offset = (i * ranks + rank) * stride
      out.write_bytesview(data[offset:offset + stride])
    }
    return out.to_bytes()[:]
  }
  // Odd-width rows can start or end in the middle of a packed byte.
  let per_byte = 8 / width
  let mask = (1 << width) - 1
  let count = rows * block
  let size = count / per_byte + (if count % per_byte == 0 { 0 } else { 1 })
  Bytes::makei(size, i => {
    let mut byte = 0
    for lane in 0..<per_byte {
      let index = i * per_byte + lane
      if index >= count {
        break
      }
      let source = index / block * row_size + rank * block + index % block
      let part = (
          data[source / per_byte].to_int() >> (source % per_byte * width)
        ) &
        mask
      byte = byte | (part << (lane * width))
    }
    byte.to_byte()
  })[:]
}

///|
/// Produce one rank's contiguous slices along the specified initializer
/// axes. All requested dimensions must divide evenly. Unrelated weights
/// are borrowed unchanged. No weight values are converted to floating point.
pub fn Model::partition_weights(
  self : Model,
  axes : Map[String, Int32],
  ranks~ : Int32,
  rank~ : Int32,
) -> Model raise @mtc.InputError {
  guard ranks > 0 && rank >= 0 && rank < ranks else {
    raise @mtc.InvalidInput("invalid tensor parallel rank \{rank} of \{ranks}")
  }
  let weights = self.graph.all(5)
  let pending = axes.copy()
  for i, info in self.info.initializers {
    guard axes.get(info.name) is Some(axis) else { continue }
    guard pending.contains(info.name) && axis >= 0 && axis < info.shape.length() else {
      raise @mtc.InvalidInput(
        "\{info.name}: duplicate weight or invalid axis \{axis}",
      )
    }
    pending.remove(info.name)
    guard !info.shape.contains(0) && info.shape[axis] % ranks == 0 else {
      raise @mtc.InvalidInput(
        "\{info.name}: dimension at axis \{axis} must be positive and divisible by \{ranks}",
      )
    }
    guard storage_bits(info.dtype) is Some(width) else {
      raise @mtc.InvalidInput("\{info.name}: cannot partition \{info.dtype}")
    }
    let t = weights[i].message()
    let data = t.packed_payload(info)
    let count = @mtc.element_count(info.name, info.shape)
    let mut rows = 1
    let dims = []
    for j, d in info.shape {
      if j < axis {
        rows *= d
      }
      let dim = if j == axis { d / ranks } else { d }
      dims.push(Value::Number(dim.to_uint64()))
    }
    let part = partition_bytes(data, width, rows, count / rows, ranks, rank)
    weights[i] = t.replacing(1, dims).with_data(part)
  }
  guard pending.is_empty() else {
    raise @mtc.InvalidInput(
      "unknown partition weight: \{pending.keys().next().unwrap()}",
    )
  }
  self.edit_graph(self.graph.replacing(5, weights))
}
