// SPDX-License-Identifier: Apache-2.0

///|
/// Types shared by the JSON and in-memory entry points.
pub using @comparator {
  type Tensor,
  type Tensors,
  empty_feed,
  type TensorInfo,
  type Matching,
  type NameMatching,
  type Alignment,
  matching,
  type Sample,
  type ErrorView,
  type ElementError,
  type Stats,
  type Decision,
  type Check,
  type Comparison,
  type MetricDecision,
  type IndexDecision,
  type IndexSample,
  type Report,
  type ValidationReport,
  type ValidationCheck,
  type InvalidValue,
  validate,
}

///|
/// Compare named outputs using l2, cosine, psnr or snr. The reference
/// determines the PSNR peak and SNR signal. Named thresholds take priority.
pub fn compare_metric(
  reference : Tensors,
  actual : Tensors,
  metric~ : String,
  threshold? : Double,
  threshold_by_name? : Map[String, Double],
  matching? : Matching,
) -> Comparison raise InputError {
  @comparator.compare_metric(
    reference,
    actual,
    metric~,
    threshold?,
    threshold_by_name?,
    matching?,
  ) catch {
    e => raise input_error(e)
  }
}

///|
/// Match outputs by name and shape, then compare a caller-provided LPIPS
/// score against an inclusive upper bound. The optional metrics/lpips
/// package supplies a reusable native scorer.
pub fn compare_lpips(
  reference : Tensors,
  actual : Tensors,
  score~ : (Tensor, Tensor) -> Double raise InputError,
  threshold? : Double,
  threshold_by_name? : Map[String, Double],
  matching? : Matching,
) -> Comparison raise InputError {
  @comparator.compare_lpips(
    reference,
    actual,
    threshold?,
    threshold_by_name?,
    matching?,
    score=(a, b) => {
      score(a, b) catch {
        InvalidInput(message) => raise @comparator.InvalidInput(message)
      }
    },
  ) catch {
    e => raise input_error(e)
  }
}

///|
/// Invalid inputs and options raise this error. A completed comparison
/// returns a report, including when one or more outputs fail.
pub(all) suberror InputError {
  InvalidInput(String)
}

///|
// Re-exporting only the type would break existing @mtc.InvalidInput patterns.
fn input_error(error : @comparator.InputError) -> InputError {
  let @comparator.InvalidInput(message) = error
  InvalidInput(message)
}

///|
/// Decode one UTF-8 JSON document with a nonempty array of named tensors.
pub fn parse(text : String) -> Tensors raise InputError {
  @tensor_json.parse(text) catch {
    e => raise input_error(e)
  }
}

///|
/// Validate in-memory tensors in execution order. This accepts the same
/// names, dimensions and dtypes as the JSON reader.
pub fn from_tensors(tensors : ArrayView[Tensor]) -> Tensors raise InputError {
  @comparator.from_tensors(tensors) catch {
    e => raise input_error(e)
  }
}

///|
/// Match outputs by exact name, then compare equal shapes element by element.
/// Both tolerances default to 1e-5. Set equal_inf to accept same-sign infinities.
pub fn compare(
  reference : Tensors,
  actual : Tensors,
  atol? : Double,
  rtol? : Double,
  equal_inf? : Bool,
  matching? : Matching,
) -> Report raise InputError {
  @comparator.compare(reference, actual, atol?, rtol?, equal_inf?, matching?) catch {
    e => raise input_error(e)
  }
}

///|
/// Compare with per-output overrides. Keys must exactly match reference
/// names. Unspecified bounds use the corresponding global tolerance.
pub fn compare_named(
  reference : Tensors,
  actual : Tensors,
  atol_by_name? : Map[String, Double],
  rtol_by_name? : Map[String, Double],
  atol? : Double,
  rtol? : Double,
  equal_inf? : Bool,
  matching? : Matching,
) -> Report raise InputError {
  @comparator.compare_named(
    reference,
    actual,
    atol_by_name?,
    rtol_by_name?,
    atol?,
    rtol?,
    equal_inf?,
    matching?,
  ) catch {
    e => raise input_error(e)
  }
}

///|
/// Select elemwise (default), max, mean, median or quantile for each output.
/// Named modes, quantiles and tolerances override defaults independently.
/// Quantile defaults to 0.99. A named quantile requires quantile mode for
/// that reference output. Elementwise diagnostics remain available.
/// Set collect_stats to retain max, mean and median scores in one pass.
/// on_output accepts a replayable error view for each aligned output.
/// Consuming a view revisits the inputs without allocating a difference array.
pub fn compare_stat(
  reference : Tensors,
  actual : Tensors,
  check_error_stat? : String,
  collect_stats? : Bool,
  on_output? : (ErrorView) -> Unit,
  error_quantile? : Double,
  check_error_stat_by_name? : Map[String, String],
  error_quantile_by_name? : Map[String, Double],
  atol_by_name? : Map[String, Double],
  rtol_by_name? : Map[String, Double],
  atol? : Double,
  rtol? : Double,
  equal_inf? : Bool,
  matching? : Matching,
) -> Report raise InputError {
  @comparator.compare_stat(
    reference,
    actual,
    check_error_stat?,
    collect_stats?,
    on_output?,
    error_quantile?,
    check_error_stat_by_name?,
    error_quantile_by_name?,
    atol_by_name?,
    rtol_by_name?,
    atol?,
    rtol?,
    equal_inf?,
    matching?,
  ) catch {
    e => raise input_error(e)
  }
}

///|
/// Canonical dtype metadata shared by in-memory and binary inputs.
pub using @datatype {type DataType}

///|
/// Compute the element count of a tensor shape with overflow checks.
/// A scalar contains one element and a zero-length axis gives zero.
pub fn element_count(
  name : String,
  shape : ReadOnlyArray[Int32],
) -> Int32 raise InputError {
  @comparator.element_count(name, shape) catch {
    e => raise input_error(e)
  }
}
