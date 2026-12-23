// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/sparse.py. Keep the two largest magnitudes
// per group, comparing the unsigned magnitude bits directly. The same rule
// covers float32, float16 and bfloat16, including packed protobuf fields.

///|
/// A 2:4 sparsity check on one eligible initializer. Each group consists
/// of four consecutive coordinates on the indicated reduction axis.
#derive(ToJson)
pub struct SparseWeight {
  name : String
  axis : Int32
  groups : Int32
  violations : Int32
  sparse : Bool
}

///|
/// Check results in graph order. Skipped candidates have an explicit reason.
#derive(ToJson)
pub struct SparsityReport {
  weights : ReadOnlyArray[SparseWeight]
  skipped : Map[String, String]
  eligible : Int32
  sparse : Int32
}

///|
fn Weight::skip_sparse(self : Weight, axis : Int32) -> String? {
  if axis == -2 {
    return Some("conflicting reduction axes")
  }
  if axis < 0 || axis >= self.shape.length() {
    return Some("no valid reduction axis")
  }
  if !(self.dtype is ("float32" | "float16" | "bfloat16")) {
    return Some("unsupported dtype \{self.dtype}")
  }
  if self.shape.contains(0) || self.shape[axis] % 4 != 0 {
    return Some("expected nonempty groups of four")
  }
  if self.external_data is Some(_) {
    return Some("external initializer")
  }
  None
}

///|
#inline
fn magnitude(bytes : BytesView, pos : Int32, width : Int32) -> Int32 {
  if width == 4 {
    guard bytes[pos:] is [u32le(x), ..] else {
      abort("validated float32 payload")
    }
    x.reinterpret_as_int() & 0x7fffffff
  } else {
    guard bytes[pos:] is [u16le(x), ..] else {
      abort("validated 16-bit payload")
    }
    x.reinterpret_as_int() & 0x7fff
  }
}

///|
fn scan_weight(
  w : Weight,
  axis : Int32,
  bytes : BytesView,
  prune~ : Bool,
) -> (SparseWeight, Bytes?) raise @mtc.InputError {
  let width = if w.dtype == "float32" { 4 } else { 2 }
  let infinity = match w.dtype {
    "float32" => 0x7f800000
    "float16" => 0x7c00
    _ => 0x7f80
  }
  let mut stride = width
  for i in (axis + 1)..<w.shape.length() {
    stride *= w.shape[i]
  }
  let offset = 4 * stride
  let mut failed = 0
  let mut copy : FixedArray[Byte]? = None
  // Traverse contiguous slices to keep all four reads in cache, even
  // when the reduction axis is the leading axis of a large matrix.
  for block = 0; block < bytes.length(); block = block + offset {
    for i = block; i < block + stride; i = i + width {
      let mut first = @int.MAX_VALUE
      let mut second = @int.MAX_VALUE
      let mut a = i
      let mut b = i
      for j in 0..<4 {
        let pos = i + j * stride
        let mag = magnitude(bytes, pos, width)
        guard !prune || mag < infinity else {
          raise @mtc.InvalidInput("\{w.name}: cannot prune nonfinite weights")
        }
        if mag < first {
          second = first
          b = a
          first = mag
          a = pos
        } else if mag < second {
          second = mag
          b = pos
        }
      }
      if second != 0 {
        failed += 1
        if prune {
          let data = match copy {
            Some(old) => old
            None => {
              let buf = FixedArray::make(bytes.length(), b'\x00')
              buf.blit_from_bytesview(0, bytes)
              copy = Some(buf)
              buf
            }
          }
          for k in 0..<width {
            data[a + k] = b'\x00'
            data[b + k] = b'\x00'
          }
        }
      }
    }
  }
  let report : SparseWeight = {
    name: w.name,
    axis,
    groups: bytes.length() / width / 4,
    violations: failed,
    sparse: failed == 0,
  }
  (report, copy.map(buf => Bytes::from_array(buf[:])))
}

///|
fn Model::sparse_pass(
  self : Model,
  prune~ : Bool,
  excluded : ArrayView[String],
) -> (SparsityReport, Model) raise @mtc.InputError {
  let axes = self.weight_paths().axes
  let omit = Map([])
  for name in excluded {
    omit[name] = true
  }
  let skipped = Map([])
  let weights = []
  let raw = self.graph.all(5)
  let mut sparse = 0
  let mut changed = false
  for i, item in self.info.initializers {
    if omit.contains(item.name) {
      continue
    }
    guard axes.get(item.name) is Some(axis) else { continue }
    if item.skip_sparse(axis) is Some(reason) {
      skipped[item.name] = reason
      continue
    }
    let proto = raw[i].message()
    let (report, copy) = scan_weight(item, axis, proto.payload(item), prune~)
    if report.sparse {
      sparse += 1
    }
    weights.push(report)
    if copy is Some(data) {
      raw[i] = proto.with_data(data)
      changed = true
    }
  }
  let graph = if changed {
    self.edit_graph(self.graph.replacing(5, raw))
  } else {
    self
  }
  let result : SparsityReport = {
    eligible: weights.length(),
    sparse,
    weights: ReadOnlyArray::from_array(weights),
    skipped,
  }
  (result, graph)
}

///|
/// Inspect structured sparsity of Conv, Gemm and MatMul weight operands.
pub fn Model::sparsity(self : Model) -> SparsityReport raise @mtc.InputError {
  self.sparse_pass(prune=false, []).0
}

///|
/// Create a model for functional sparsity tests. Zero the two smallest
/// magnitudes of each group, breaking ties in coordinate order. This can
/// change accuracy. Explicitly excluded weights remain byte-for-byte intact.
pub fn Model::prune(
  self : Model,
  exclude~ : ArrayView[String] = [],
) -> Model raise @mtc.InputError {
  self.sparse_pass(prune=true, exclude).1
}
