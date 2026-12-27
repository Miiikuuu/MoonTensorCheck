// SPDX-License-Identifier: Apache-2.0

///|
/// A group of reports in the order the functions were supplied.
pub using @comparator {type AccuracyResults}

///|
/// Joint verdict, validation diagnostics and per-criterion accuracy.
pub using @comparator {type RunEvaluation}

///|
/// A named comparison callback receiving the reference and actual outputs.
pub(all) struct CompareFunc {
  name : String
  evaluate : (Tensors, Tensors) -> Comparison raise InputError
}

///|
/// An iteration-aware comparison. Receives the reference runner and
/// iteration first, followed by the candidate runner and iteration.
pub(all) struct IterationCompareFunc {
  name : String
  evaluate : (String, IterationResult, String, IterationResult) -> Comparison raise InputError
}

///|
/// Turn ordered, named boolean checks into a comparison. Verdicts have
/// no numeric scores, so they cannot be averaged or re-thresholded.
pub fn from_verdicts(
  verdicts : Map[String, Bool],
) -> Comparison raise InputError {
  @comparator.from_verdicts(verdicts) catch {
    e => raise input_error(e)
  }
}

///|
/// Build a comparison from named scalar scores, paired error summaries
/// or verdicts. Scores retain their bounds for averaging and later rechecks.
/// Missing statistics and invalid metric thresholds raise InputError.
pub fn from_scores(
  scores : Map[String, SavedScore],
) -> Comparison raise InputError {
  @comparator.from_scores(scores) catch {
    e => raise input_error(e)
  }
}

///|
fn iteration_callbacks(
  functions : ArrayView[IterationCompareFunc],
) -> Array[@comparator.IterationCompareFunc] {
  functions.map(item => @comparator.IterationCompareFunc::{
    name: item.name,
    evaluate: (left, a, right, b) => {
      (item.evaluate)(left, a, right, b) catch {
        InvalidInput(msg) => raise @comparator.InvalidInput(msg)
      }
    },
  })
}

///|
/// Group existing reports under unique names and recompute the group verdict.
pub fn combine_accuracy(
  criteria : ArrayView[String],
  comparisons : ArrayView[AccuracyResult],
) -> AccuracyResults raise InputError {
  @comparator.combine_accuracy(criteria, comparisons) catch {
    e => raise input_error(e)
  }
}

///|
fn comparison_callbacks(
  functions : ArrayView[CompareFunc],
) -> Array[@comparator.CompareFunc] {
  functions.map(item => @comparator.CompareFunc::{
    name: item.name,
    evaluate: (a, b) => {
      (item.evaluate)(a, b) catch {
        InvalidInput(msg) => raise @comparator.InvalidInput(msg)
      }
    },
  })
}

///|
/// Evaluate all functions on each runner pair before advancing the stream.
/// With fail_fast, complete all functions on the first failed pair, then stop.
pub fn multi_accuracy_stream(
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
) -> RunStream[AccuracyResults] raise InputError {
  let inner = @comparator.multi_accuracy_stream(
    comparison_callbacks(functions),
    iteration_functions=iteration_callbacks(iteration_functions),
    comparisons?,
    fail_fast?,
    check_average?,
  ) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Validate all runner outputs and compare selected pairs on the same
/// samples. Both NaN and infinity fail by default. With fail_fast, stop
/// after a failed pair or the end of the first invalid sample.
pub fn evaluation_stream(
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
  check_nan? : Bool,
  check_inf? : Bool,
) -> RunStream[RunEvaluation] raise InputError {
  let inner = @comparator.evaluation_stream(
    comparison_callbacks(functions),
    iteration_functions=iteration_callbacks(iteration_functions),
    comparisons?,
    fail_fast?,
    check_average?,
    check_nan?,
    check_inf?,
  ) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Validate and compare in-memory runs. The result passes if every
/// runner passes validation and all accuracy criteria pass.
pub fn evaluate_runs(
  results : RunResults,
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
  check_nan? : Bool,
  check_inf? : Bool,
) -> RunEvaluation raise InputError {
  @comparator.evaluate_runs(
    results,
    comparison_callbacks(functions),
    iteration_functions=iteration_callbacks(iteration_functions),
    comparisons?,
    fail_fast?,
    check_average?,
    check_nan?,
    check_inf?,
  ) catch {
    e => raise input_error(e)
  }
}

///|
/// Compare aligned runner outputs with a nonempty list of named functions.
/// Each criterion has its own per-iteration or average verdict.
pub fn compare_many(
  results : RunResults,
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
) -> AccuracyResults raise InputError {
  let stream = multi_accuracy_stream(
    functions,
    iteration_functions~,
    comparisons?,
    fail_fast?,
    check_average?,
  )
  ignore(stream.push(results))
  stream.finish()
}

///|
/// Check the allowed threshold range before loading tensors or models.
pub fn check_metric_bound(
  metric : String,
  threshold : Double,
) -> Unit raise InputError {
  @comparator.check_metric_bound(metric, threshold) catch {
    e => raise input_error(e)
  }
}
