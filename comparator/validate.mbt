// SPDX-License-Identifier: Apache-2.0

///|
/// An invalid element at a zero-based row-major coordinate.
#derive(ToJson)
pub struct InvalidValue {
  index : Array[Int32]
  value : Double
}

///|
/// Counts include all nonfinite values. Only enabled checks affect invalid
/// and the first ten samples.
#derive(ToJson)
pub struct ValidationCheck {
  name : String
  count : Int32
  nan_count : Int32
  inf_count : Int32
  invalid : Int32
  samples : Array[InvalidValue]
}

///|
/// Single-set validation in input order, without a reference tensor.
#derive(ToJson)
pub struct ValidationReport {
  passed : Bool
  first_failure : String?
  check_nan : Bool
  check_inf : Bool
  checks : Array[ValidationCheck]
}

///|
/// Follow Polygraphy Comparator.validate defaults for materialized outputs.
/// check_inf requires all values to be finite, even with check_nan disabled.
pub fn validate(
  tensors : Tensors,
  check_nan~ : Bool = true,
  check_inf~ : Bool = false,
) -> ValidationReport {
  let checks = []
  let mut first_failure = None
  for name, tensor in tensors.entries {
    let mut nan_count = 0
    let mut inf_count = 0
    let mut invalid = 0
    let samples = []
    for i, value in tensor.data {
      // One ordered comparison rejects NaN and both infinities. Classify
      // only those exceptions, keeping finite values on a short path.
      if value.abs() <= @double.max_value {
        continue
      }
      if value.is_nan() {
        nan_count += 1
        if !check_nan && !check_inf {
          continue
        }
      } else {
        inf_count += 1
        if !check_inf {
          continue
        }
      }
      invalid += 1
      if samples.length() < SAMPLE_LIMIT {
        samples.push(InvalidValue::{
          index: coordinates(i, tensor.shape),
          value,
        })
      }
    }
    if invalid > 0 && first_failure is None {
      first_failure = Some(name)
    }
    checks.push(ValidationCheck::{
      name,
      count: tensor.data.length(),
      nan_count,
      inf_count,
      invalid,
      samples,
    })
  }
  {
    passed: first_failure is None && !tensors.is_empty(),
    first_failure,
    check_nan,
    check_inf,
    checks,
  }
}
