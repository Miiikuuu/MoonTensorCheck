// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy, comparator/postprocess.py and util/array.py.
// Use a bounded heap in MoonBit and preserve the original tensor set.

///|
/// Return the indices of the k highest scores along an axis. Ties keep
/// their input order. NaNs sort last. Negative axes count from the end.
/// Set k to zero to leave an output unchanged. For selective processing
/// use k=0 with positive entries in k_by_name.
pub fn top_k(
  outputs : Tensors,
  k~ : Int32 = 10,
  axis~ : Int32 = -1,
  k_by_name~ : Map[String, Int32] = Map([]),
  axis_by_name~ : Map[String, Int32] = Map([]),
) -> Tensors raise InputError {
  guard k >= 0 else { raise InvalidInput("k must be non-negative") }
  for name, count in k_by_name {
    outputs.require_name(name, "k")
    guard count >= 0 else {
      raise InvalidInput("\{name}: k must be non-negative")
    }
  }
  for name, _ in axis_by_name {
    outputs.require_name(name, "axis")
    guard k_by_name.get(name).unwrap_or(k) > 0 else {
      raise InvalidInput("\{name}: axis requires positive k")
    }
  }
  let entries = Map([])
  for name, t in outputs.entries {
    let count = k_by_name.get(name).unwrap_or(k)
    entries[name] = if count == 0 {
      t
    } else {
      t.top_indices(count, axis_by_name.get(name).unwrap_or(axis))
    }
  }
  { entries, }
}

///|
fn Tensor::top_indices(
  self : Tensor,
  k : Int32,
  axis : Int32,
) -> Tensor raise InputError {
  let rank = self.shape.length()
  let dim = if axis < 0 { axis + rank } else { axis }
  guard dim >= 0 && dim < rank else {
    raise InvalidInput(
      "\{self.name}: axis \{axis} out of range for rank \{rank}",
    )
  }
  let width = self.shape[dim]
  let keep = if k > width { width } else { k }
  let shape = self.shape.mapi((i, x) => if i == dim { keep } else { x })
  if self.data.is_empty() {
    return { name: self.name, dtype: "int32", shape, data: [], }
  }
  // Nonempty, validated input bounds every product by the payload length.
  let mut stride = 1
  for i = dim + 1; i < rank; i = i + 1 {
    stride *= self.shape[i]
  }
  let groups = self.data.length() / width / stride
  let result = FixedArray::make(self.data.length() / width * keep, 0.0)
  let heap = FixedArray::make(keep, 0)
  for group in 0..<groups {
    for inner in 0..<stride {
      let row : ScoreRow = {
        data: self.data,
        start: group * width * stride + inner,
        stride,
      }
      for i in 0..<keep {
        heap[i] = i
      }
      for i = keep / 2 - 1; i >= 0; i = i - 1 {
        row.sift(heap, i, keep)
      }
      // Candidates arrive in increasing index order, so an equal score
      // never displaces the current cut-off. Reload it only on replacement.
      let mut cutoff = self.data[row.start + heap[0] * stride]
      for i in keep..<width {
        let score = self.data[row.start + i * stride]
        if score > cutoff || (cutoff.is_nan() && !score.is_nan()) {
          heap[0] = i
          row.sift(heap, 0, keep)
          cutoff = self.data[row.start + heap[0] * stride]
        }
      }
      // The root is the lowest-ranked retained element. Extract back to front.
      for i = keep - 1; i >= 0; i = i - 1 {
        result[(group * keep + i) * stride + inner] = heap[0].to_double()
        heap[0] = heap[i]
        row.sift(heap, 0, i)
      }
    }
  }
  {
    name: self.name,
    dtype: "int32",
    shape,
    data: ReadOnlyArray::from_array(result[:]),
  }
}

///|
priv struct ScoreRow {
  data : ReadOnlyArray[Double]
  start : Int32
  stride : Int32
}

///|
#inline
fn ScoreRow::better(self : ScoreRow, i : Int32, j : Int32) -> Bool {
  let a = self.data[self.start + i * self.stride]
  let b = self.data[self.start + j * self.stride]
  if a == b {
    return i < j
  }
  if b.is_nan() {
    return !a.is_nan() || i < j
  }
  a > b
}

///|
fn ScoreRow::sift(
  self : ScoreRow,
  heap : FixedArray[Int32],
  root : Int32,
  size : Int32,
) -> Unit {
  for pos = root; pos < size / 2; {
    let left = pos * 2 + 1
    let child = if left + 1 < size && self.better(heap[left], heap[left + 1]) {
      left + 1
    } else {
      left
    }
    if !self.better(heap[pos], heap[child]) {
      break
    }
    let saved = heap[pos]
    heap[pos] = heap[child]
    heap[child] = saved
    continue child
  }
}
