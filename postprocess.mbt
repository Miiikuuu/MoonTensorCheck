// SPDX-License-Identifier: Apache-2.0

///|
/// Return stable indices along an axis. Use k=0 with k_by_name to process
/// only selected tensors. The original outputs remain available.
pub fn top_k(
  outputs : Tensors,
  k? : Int32,
  axis? : Int32,
  k_by_name? : Map[String, Int32],
  axis_by_name? : Map[String, Int32],
) -> Tensors raise InputError {
  @comparator.top_k(outputs, k?, axis?, k_by_name?, axis_by_name?) catch {
    e => raise input_error(e)
  }
}

///|
/// Compare index positions across final-axis rows. Optionally compute
/// top_k on both inputs after checking the original names and shapes.
pub fn compare_indices(
  reference : Tensors,
  actual : Tensors,
  top_k? : Int32,
  axis? : Int32,
  index_tolerance? : Int32,
  index_tolerance_by_name? : Map[String, Int32],
  matching? : Matching,
) -> Comparison raise InputError {
  @comparator.compare_indices(
    reference,
    actual,
    top_k?,
    axis?,
    index_tolerance?,
    index_tolerance_by_name?,
    matching?,
  ) catch {
    e => raise input_error(e)
  }
}
