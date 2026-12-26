// SPDX-License-Identifier: Apache-2.0

///|
/// One element in reference order. The elementwise verdict can differ
/// from the verdict of a tensor checked with an aggregate statistic.
#valtype
pub struct ElementError {
  index : Int32
  reference : Double
  actual : Double
  abs_diff : Double
  rel_diff : Double
  passed : Bool
}

///|
/// A replayable view of a matched output. Retains both source tensors,
/// never a dense copy of their differences. Drop it after processing the
/// current batch to keep streaming comparisons bounded.
pub struct ErrorView {
  name : String
  actual_name : String
  shape : ReadOnlyArray[Int32]
  count : Int32
  mismatches : Int32
  passed : Bool
  statistic : String
  atol : Double
  rtol : Double
  priv expected : Tensor
  priv observed : Tensor
  priv axes : Array[Int32]?
  priv equal_inf : Bool
}

///|
fn ErrorView::new(
  expected : Tensor,
  observed : Tensor,
  check : Check,
  tolerance : Tolerance,
  stats : Stats,
  passed : Bool,
) -> ErrorView {
  let axes = match check.alignment {
    Some({ permutation: Some(order), .. }) => Some(order.copy())
    _ => None
  }
  {
    name: expected.name,
    actual_name: observed.name,
    shape: expected.shape,
    count: stats.count,
    mismatches: stats.mismatches,
    passed,
    statistic: match stats.decision {
      None => "elemwise"
      Some(value) => value.check_error_stat
    },
    atol: tolerance.atol,
    rtol: tolerance.rtol,
    expected,
    observed,
    axes,
    equal_inf: tolerance.equal_inf,
  }
}

///|
/// Visit the aligned errors in row-major reference order, even when
/// the candidate was renamed or transposed. Each call starts at index 0.
pub fn ErrorView::each(
  self : ErrorView,
  visit : (ElementError) -> Unit,
) -> Unit {
  if self.axes is Some(order) &&
    StridedReader::new(self.observed, order) is Some(cursor) {
    self.visit(cursor, visit)
  } else {
    self.visit(self.observed, visit)
  }
}

///|
fn[R : SampleSource] ErrorView::visit(
  self : ErrorView,
  source : R,
  visit : (ElementError) -> Unit,
) -> Unit {
  let tolerance : Tolerance = {
    atol: self.atol,
    rtol: self.rtol,
    equal_inf: self.equal_inf,
  }
  for index, reference in self.expected.data {
    let actual = source.read_next(index)
    let diff = tolerance.evaluate(reference, actual)
    visit({
      index,
      reference,
      actual,
      abs_diff: diff.absolute,
      rel_diff: diff.relative,
      passed: diff.passed,
    })
  }
}
