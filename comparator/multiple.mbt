// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Comparator.compare_accuracy and AccuracyResults in Polygraphy.
// Criterion labels preserve caller order independently of the runner pairs.

///|
/// A named callback receiving the reference and actual outputs in that order.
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
/// One report per criterion. The group passes only when every criterion
/// passes. All reports produced by compare_many cover the same samples.
#derive(ToJson, FromJson)
pub struct AccuracyResults {
  criteria : Array[String]
  comparisons : Array[AccuracyResult]
  passed : Bool
  stopped_early : Bool
}

///|
fn check_criteria(names : ArrayView[String]) -> Unit raise InputError {
  guard !names.is_empty() else {
    raise InvalidInput("at least one comparison function is required")
  }
  let seen = Map([])
  for name in names {
    guard !name.is_blank() && !seen.contains(name) else {
      raise InvalidInput("blank or duplicate comparison name: \{name}")
    }
    seen[name] = true
  }
}

///|
fn collect_results(
  criteria : Array[String],
  comparisons : Array[AccuracyResult],
) -> AccuracyResults {
  {
    criteria,
    comparisons,
    passed: comparisons.all(c => c.passed),
    stopped_early: comparisons.any(c => c.stopped_early),
  }
}

///|
/// Group separately evaluated criteria, preserving the supplied order.
/// Names must be unique and nonblank, with one per report.
pub fn combine_accuracy(
  criteria : ArrayView[String],
  comparisons : ArrayView[AccuracyResult],
) -> AccuracyResults raise InputError {
  check_criteria(criteria)
  guard criteria.length() == comparisons.length() else {
    raise InvalidInput("expected one report per comparison name")
  }
  collect_results(criteria.to_owned(), comparisons.to_owned())
}

///|
/// Compare each pair once per iteration using every supplied function.
/// The callback order is sample, then runner pair, then criterion.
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
