// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's Comparator.validate and compare_accuracy.
// Share the aligned sample and report both outcomes even on invalid values.

///|
/// Value checks for every runner and scores for the selected pairs.
/// Both checks must pass. Averages apply only to the accuracy scores.
#derive(ToJson)
pub struct RunEvaluation {
  validation : RunValidation
  accuracy : AccuracyResults
  passed : Bool
  stopped_early : Bool
}

///|
/// Validate every runner once per sample before comparing the selected
/// pairs. By default both NaN and infinity fail. With fail_fast, stop after
/// a failed pair or the end of the first sample with invalid values.
pub fn evaluation_stream(
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast~ : Bool = false,
  check_average~ : Bool = false,
  check_nan~ : Bool = true,
  check_inf~ : Bool = true,
) -> RunStream[RunEvaluation] raise InputError {
  let checks = []
  let mut first_failure = None
  comparison_stream(
    functions,
    comparisons,
    fail_fast,
    check_average,
    accuracy => {
      let validation = RunValidation::{
        passed: first_failure is None,
        first_failure,
        checks,
      }
      {
        validation,
        accuracy,
        passed: validation.passed && accuracy.passed,
        stopped_early: accuracy.stopped_early,
      }
    },
    iteration_functions~,
    validate=(batch, row, iteration) => {
      let failed = validate_sample(
        batch,
        row,
        iteration,
        checks,
        Some(check_nan),
        Some(check_inf),
        false,
      )
      if first_failure is None {
        first_failure = failed
      }
      failed is None
    },
  )
}

///|
/// Validate and compare an in-memory run matrix in one pass.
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
  let stream = evaluation_stream(
    functions,
    iteration_functions~,
    comparisons?,
    fail_fast?,
    check_average?,
    check_nan?,
    check_inf?,
  )
  ignore(stream.push(results))
  stream.finish()
}
