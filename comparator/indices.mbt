// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy IndicesCompareFunc in comparator/compare.py.
// MoonTensorCheck records the first ten failures and indexes candidate
// positions on demand to avoid repeatedly searching the same row.

///|
/// An index at the wrong position or absent from the candidate row.
/// observed_rank is the first location of the expected value, if present.
#derive(ToJson, FromJson)
pub struct IndexSample {
  index : Array[Int32]
  reference : Double
  actual : Double
  observed_rank : Int32?
}

///|
/// Positions checked along the final dimension, after any Top-K transform.
#derive(ToJson)
pub struct IndexDecision {
  shape : ReadOnlyArray[Int32]
  index_tolerance : Int32
  checked : Int32
  mismatches : Int32
  samples : Array[IndexSample]
}

///|
#derive(FromJson)
priv struct DecodedIndices {
  shape : Array[Int32]
  index_tolerance : Int32
  checked : Int32
  mismatches : Int32
  samples : Array[IndexSample]
}

///|
pub impl @json.FromJson for IndexDecision with fn from_json(value, path) {
  let data : DecodedIndices = @json.from_json(value, path~)
  {
    shape: ReadOnlyArray::from_array(data.shape),
    index_tolerance: data.index_tolerance,
    checked: data.checked,
    mismatches: data.mismatches,
    samples: data.samples,
  }
}

///|
/// Compare already ranked outputs, or first compute the top_k indices.
/// Compare each final-axis row independently. The last index_tolerance
/// reference entries are ignored but remain searchable on the candidate side.
pub fn compare_indices(
  reference : Tensors,
  actual : Tensors,
  top_k? : Int32,
  axis? : Int32,
  index_tolerance~ : Int32 = 0,
  index_tolerance_by_name~ : Map[String, Int32] = Map([]),
  matching? : Matching,
) -> Comparison raise InputError {
  guard index_tolerance >= 0 else {
    raise InvalidInput("index_tolerance must be non-negative")
  }
  if top_k is Some(k) && k <= 0 {
    raise InvalidInput("top_k must be positive")
  }
  if top_k is None && axis is Some(_) {
    raise InvalidInput("axis requires top_k")
  }
  for name, tol in index_tolerance_by_name {
    reference.require_name(name, "index_tolerance")
    guard tol >= 0 else {
      raise InvalidInput("\{name}: index_tolerance must be non-negative")
    }
  }
  run_comparison(reference, actual, matching, (a, observed, check) => {
    guard observed is Some(raw) else { return check }
    let b = check.materialize(raw)
    let tol = index_tolerance_by_name.get(a.name).unwrap_or(index_tolerance)
    let (left, right) = match top_k {
      Some(k) => {
        let dim = axis.unwrap_or(-1)
        (a.top_indices(k, dim), b.top_indices(k, dim))
      }
      None => (a, b)
    }
    let result = index_differences(left, right, tol)
    { ..check, status: verdict(result.mismatches == 0), indices: Some(result), }
  })
}

///|
/// Use one key for both signs of zero. NaNs are never looked up.
fn rank_key(x : Double) -> UInt64 {
  if x == 0.0 {
    0UL
  } else {
    x.reinterpret_as_uint64()
  }
}

///|
fn index_differences(
  a : Tensor,
  b : Tensor,
  tol : Int32,
) -> IndexDecision raise InputError {
  guard a.shape.last() is Some(width) else {
    raise InvalidInput(
      "\{a.name}: index comparison requires a non-scalar tensor",
    )
  }
  let mut mismatches = 0
  let mut checked = 0
  let samples = []
  if width > tol {
    for base = 0; base < a.data.length(); base = base + width {
      let mut positions : Map[UInt64, Int32]? = None
      checked += width - tol
      for i in 0..<(width - tol) {
        let expected = a.data[base + i]
        let found = b.data[base + i]
        if expected == found {
          continue
        }
        let mut rank = None
        if tol == 0 && samples.length() < SAMPLE_LIMIT {
          // Strict mismatches need a rank only for diagnostics. At most ten
          // linear searches avoid indexing a potentially huge row.
          for j in 0..<width {
            if b.data[base + j] == expected {
              rank = Some(j)
              break
            }
          }
        } else if tol > 0 && !expected.is_nan() {
          if positions is None {
            let by_value = Map([])
            // Reverse traversal keeps the first occurrence for duplicates.
            for j = width - 1; j >= 0; j = j - 1 {
              by_value[rank_key(b.data[base + j])] = j
            }
            positions = Some(by_value)
          }
          rank = positions.unwrap().get(rank_key(expected))
          if rank is Some(j) && (j - i).abs() <= tol {
            continue
          }
        }
        mismatches += 1
        if samples.length() < SAMPLE_LIMIT {
          samples.push(IndexSample::{
            index: coordinates(base + i, a.shape),
            reference: expected,
            actual: found,
            observed_rank: rank,
          })
        }
      }
    }
  }
  { shape: a.shape, index_tolerance: tol, checked, mismatches, samples, }
}
