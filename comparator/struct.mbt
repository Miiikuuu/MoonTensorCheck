// SPDX-License-Identifier: Apache-2.0

///|
/// One failing pair and its zero-based row-major coordinates.
#derive(ToJson, FromJson)
pub struct Sample {
  index : Array[Int32]
  reference : Double
  actual : Double
  abs_diff : Double
  rel_diff : Double
}

///|
/// NaN differences are excluded from maxima. Counts cover the entire tensor,
/// while samples are limited to the first ten mismatches in row-major order.
#derive(ToJson, FromJson)
pub struct Stats {
  count : Int32
  mismatches : Int32
  mismatch_ratio : Double
  nan_pairs : Int32
  inf_pairs : Int32
  max_abs_diff : Double?
  max_rel_diff : Double?
  max_abs_index : Array[Int32]?
  samples : Array[Sample]
  decision : Decision?
}

///|
/// A detached copy of tensor metadata for the report.
#derive(ToJson, FromJson)
pub struct TensorInfo {
  dtype : String
  shape : Array[Int32]
}

///|
/// The outcome for one reference name. Actual metadata retains the
/// original input shape even when a measurement used an aligned view.
#derive(ToJson, FromJson)
pub struct Check {
  name : String
  status : String
  reference : TensorInfo?
  actual : TensorInfo?
  alignment : Alignment?
  stats : Stats?
  // Re-evaluations have scalar errors without element counts or samples.
  summary : ErrorSummary?
  metric : MetricDecision?
  indices : IndexDecision?
  // Effective values for explicitly configured outputs only.
  atol : Double?
  rtol : Double?
}

///|
/// Verdict and ordered checks shared by the supported comparison strategies.
#derive(ToJson, FromJson)
pub struct Comparison {
  passed : Bool
  first_failure : String?
  checks : Array[Check]
  atol : Double?
  rtol : Double?
  equal_inf : Bool?
}

///|
/// Access the common verdict and checks without copying tensor diagnostics.
pub fn Report::comparison(self : Report) -> Comparison {
  {
    passed: self.passed,
    first_failure: self.first_failure,
    checks: self.checks,
    atol: Some(self.atol),
    rtol: Some(self.rtol),
    equal_inf: Some(self.equal_inf),
  }
}

///|
/// All outcomes in reference order followed by unexpected outputs.
#derive(ToJson)
pub struct Report {
  passed : Bool
  first_failure : String?
  atol : Double
  rtol : Double
  equal_inf : Bool
  checks : Array[Check]
}

///|
fn Tensor::info(self : Tensor) -> TensorInfo {
  { shape: Array::from_iter(self.shape.iter()), dtype: self.dtype, }
}
