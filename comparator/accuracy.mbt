// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from NVIDIA Polygraphy comparator/comparator.py and struct.py.
// Explicit runner indices preserve duplicate names. Validate pairs before
// executing callbacks, and record the position of the first failure.

///|
/// All evaluated samples for one ordered runner pair. Counts always refer
/// to individual comparisons, even when averages determine the verdict.
#derive(ToJson)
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
#derive(ToJson)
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
  guard !check_average || !fail_fast else {
    raise InvalidInput("check_average cannot be combined with fail_fast")
  }
  let runners = results.runners
  let pairs = runner_pairs(runners.length(), comparisons)
  let rows : Array[Array[Comparison]] = Array::makei(pairs.length(), _ => [])
  let mut stopped = false
  for j in 0..<results.iteration_count() {
    for p, (a, b) in pairs {
      let left = runners[a].iterations[j].outputs
      let right = runners[b].iterations[j].outputs
      let row = try {
        match compare_func {
          Some(f) => f(left, right)
          None => compare(left, right).comparison()
        }
      } catch {
        InvalidInput(msg) =>
          raise InvalidInput("pair \{a},\{b}, iteration \{j}: \{msg}")
      }
      rows[p].push(row)
      if fail_fast && !row.passed {
        stopped = j + 1 < results.iteration_count() || p + 1 < pairs.length()
        break
      }
    }
    if stopped {
      break
    }
  }
  let reports = pairs.mapi((i, pair) => {
    let (a, b) = pair
    summarize_pair(
      a,
      b,
      runners[a].name,
      runners[b].name,
      rows[i],
      check_average,
    )
  })
  summarize_accuracy(reports, check_average, stopped)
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
  let mut first_failure = None
  for j in 0..<runs.iteration_count() {
    for i, r in runs.runners {
      let report = validate(r.iterations[j].outputs, check_nan?, check_inf?)
      checks.push(IterationValidation::{
        runner_index: i,
        runner: r.name,
        iteration: j,
        report,
      })
      if !report.passed && first_failure is None {
        first_failure = report.first_failure
        if fail_fast {
          return { passed: false, first_failure, checks, }
        }
      }
    }
  }
  { passed: first_failure is None, first_failure, checks, }
}
