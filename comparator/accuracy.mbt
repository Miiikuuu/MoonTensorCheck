// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy comparator/comparator.py and struct.py.
// Explicit runner indices preserve duplicate names. Validate pairs before
// executing callbacks, and record the position of the first failure.

///|
/// All evaluated samples for one ordered runner pair. Counts always refer
/// to individual comparisons, even when averages determine the verdict.
#derive(ToJson, FromJson)
pub struct PairResult {
  reference_index : Int32
  actual_index : Int32
  reference : String
  actual : String
  matched : Int32
  mismatched : Int32
  total : Int32
  passed : Bool
  iterations : Array[Comparison]
  averages : Array[Average]?
}

///|
/// Comparisons in requested pair order. first_pair indexes this list.
/// A failed average has no single first_iteration.
#derive(ToJson, FromJson)
pub struct AccuracyResult {
  passed : Bool
  aggregation : String
  first_failure : String?
  first_pair : Int32?
  first_iteration : Int32?
  stopped_early : Bool
  pairs : Array[PairResult]
}

///|
fn runner_pairs(
  size : Int32,
  requested : Array[(Int32, Int32)]?,
) -> Array[(Int32, Int32)] raise InputError {
  guard size >= 2 else {
    raise InvalidInput("accuracy comparison requires at least two runners")
  }
  let pairs = match requested {
    None => Array::makei(size - 1, i => (i, i + 1))
    Some(xs) => xs.copy()
  }
  guard !pairs.is_empty() else { raise InvalidInput("empty comparison list") }
  let seen = Map([])
  for pair in pairs {
    let (a, b) = pair
    guard a >= 0 && b >= 0 && a < size && b < size && a != b else {
      raise InvalidInput("invalid runner pair (\{a}, \{b}) for \{size} runners")
    }
    guard !seen.contains(pair) else {
      raise InvalidInput("duplicate runner pair (\{a}, \{b})")
    }
    seen[pair] = true
  }
  pairs
}

///|
/// Compare aligned outputs in iteration order. By default compare adjacent
/// runners elementwise. The callback receives the reference first. Averages
/// require scalar scores and all samples, so exclude fail_fast.
pub fn compare_accuracy(
  results : RunResults,
  compare_func? : (Tensors, Tensors) -> Comparison raise InputError,
  comparisons? : Array[(Int32, Int32)],
  fail_fast~ : Bool = false,
  check_average~ : Bool = false,
) -> AccuracyResult raise InputError {
  let stream = accuracy_stream(
    compare_func?,
    comparisons?,
    fail_fast~,
    check_average~,
  )
  ignore(stream.push(results))
  stream.finish()
}

///|
fn summarize_pair(
  a : Int32,
  b : Int32,
  reference : String,
  actual : String,
  iterations : Array[Comparison],
  check_average : Bool,
) -> PairResult raise InputError {
  let total = iterations.length()
  let mut matched = 0
  for row in iterations {
    if row.passed {
      matched += 1
    }
  }
  let averages = if check_average {
    Some(average_results(iterations))
  } else {
    None
  }
  let passed = match averages {
    None => matched == total
    Some(outputs) => outputs.all(x => x.passed)
  }
  {
    reference_index: a,
    actual_index: b,
    reference,
    actual,
    matched,
    mismatched: total - matched,
    total,
    passed,
    iterations,
    averages,
  }
}

///|
fn summarize_accuracy(
  pairs : Array[PairResult],
  check_average : Bool,
  stopped_early : Bool,
) -> AccuracyResult {
  let mut first_failure = None
  let mut first_pair = None
  let mut first_iteration = None
  for p, pair in pairs {
    if pair.passed {
      continue
    }
    if pair.averages is Some(outputs) {
      for output in outputs {
        if !output.passed {
          first_pair = Some(p)
          first_failure = Some(output.name)
          break
        }
      }
      break
    }
    for j, row in pair.iterations {
      if !row.passed {
        if first_iteration is None || j < first_iteration.unwrap() {
          first_iteration = Some(j)
          first_pair = Some(p)
          first_failure = row.first_failure
        }
        break
      }
    }
  }
  {
    passed: first_pair is None,
    aggregation: if check_average {
      "average"
    } else {
      "per_sample"
    },
    first_failure,
    first_pair,
    first_iteration,
    stopped_early,
    pairs,
  }
}

///|
/// Validation diagnostics for a specific runner and iteration.
#derive(ToJson)
pub struct IterationValidation {
  runner_index : Int32
  runner : String
  iteration : Int32
  report : ValidationReport
}

///|
/// Validation of a run matrix in sample order.
#derive(ToJson)
pub struct RunValidation {
  passed : Bool
  first_failure : String?
  checks : Array[IterationValidation]
}

///|
/// Check every runner for invalid values. Optionally stop after the first
/// failing iteration while retaining its complete per-tensor diagnostics.
pub fn validate_runs(
  runs : RunResults,
  check_nan? : Bool,
  check_inf? : Bool,
  fail_fast~ : Bool = false,
) -> RunValidation {
  let checks = []
  let first_failure = append_validation(
    runs, 0, checks, check_nan, check_inf, fail_fast,
  )
  { passed: first_failure is None, first_failure, checks, }
}

///|
fn append_validation(
  runs : RunResults,
  offset : Int32,
  checks : Array[IterationValidation],
  check_nan : Bool?,
  check_inf : Bool?,
  fail_fast : Bool,
) -> String? {
  let mut first_failure = None
  for j in 0..<runs.iteration_count() {
    let failed = validate_sample(
      runs,
      j,
      offset + j,
      checks,
      check_nan,
      check_inf,
      fail_fast,
    )
    if first_failure is None {
      first_failure = failed
      if fail_fast && failed is Some(_) {
        return failed
      }
    }
  }
  first_failure
}

///|
fn validate_sample(
  runs : RunResults,
  row : Int32,
  iteration : Int32,
  checks : Array[IterationValidation],
  check_nan : Bool?,
  check_inf : Bool?,
  fail_fast : Bool,
) -> String? {
  let mut first_failure = None
  for i, r in runs.runners {
    let report = validate(r.iterations[row].outputs, check_nan?, check_inf?)
    checks.push(IterationValidation::{
      runner_index: i,
      runner: r.name,
      iteration,
      report,
    })
    if !report.passed && first_failure is None {
      first_failure = report.first_failure
      if fail_fast {
        return first_failure
      }
    }
  }
  first_failure
}
