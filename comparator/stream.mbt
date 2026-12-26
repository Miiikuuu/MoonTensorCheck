// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's streamed RunResults iteration. Keep the runner
// layout and diagnostics across batches, without retaining model outputs.

///|
/// Consume aligned batches in order. A stopped or finalized stream cannot
/// accept further batches. Discard the stream after any input error.
struct RunStream[T] {
  names : Array[String]
  mut offset : Int32
  mut closed : Bool
  mut stopped : Bool
  consume : (RunResults, Int32, Bool) -> Bool raise InputError
  complete : () -> T raise InputError
}

///|
/// Create a batch consumer with shared runner validation and lifecycle
/// checks. The callback receives the batch, the global iteration offset and
/// whether further batches are expected. Return false to stop the stream.
pub fn[T] new_stream(
  consume : (RunResults, Int32, Bool) -> Bool raise InputError,
  complete : () -> T raise InputError,
) -> RunStream[T] {
  { names: [], offset: 0, closed: false, stopped: false, consume, complete, }
}

///|
/// Append a batch and return whether processing can continue. Set more=true
/// when unread batches remain, for accurate fail-fast diagnostics.
pub fn[T] RunStream::push(
  self : RunStream[T],
  batch : RunResults,
  more~ : Bool = false,
) -> Bool raise InputError {
  guard !self.closed && !self.stopped else {
    raise InvalidInput("cannot append to a closed or stopped result stream")
  }
  self.closed = true
  let start = self.offset
  guard batch.iteration_count() <= 0x7fffffff - start else {
    raise InvalidInput("too many iterations")
  }
  if start == 0 {
    for runner in batch.runners {
      self.names.push(runner.name)
    }
  } else {
    guard batch.runners.length() == self.names.length() else {
      raise InvalidInput("iteration \{start}: runner count changed")
    }
    for i, runner in batch.runners {
      guard runner.name == self.names[i] else {
        raise InvalidInput(
          "iteration \{start}: expected runner \{self.names[i]} at position \{i}",
        )
      }
    }
  }
  let proceed = (self.consume)(batch, start, more)
  self.offset += batch.iteration_count()
  self.stopped = !proceed
  self.closed = false
  proceed
}

///|
/// Finalize the whole stream exactly once, including any metric averages.
pub fn[T] RunStream::finish(self : RunStream[T]) -> T raise InputError {
  guard !self.closed else { raise InvalidInput("result stream already closed") }
  guard self.offset > 0 else { raise InvalidInput("empty result stream") }
  self.closed = true
  (self.complete)()
}

///|
/// Compare each incoming batch in sample order. Average scalar scores across
/// all samples at finish time, allowing uneven batch sizes.
pub fn accuracy_stream(
  compare_func? : (Tensors, Tensors) -> Comparison raise InputError,
  comparisons? : Array[(Int32, Int32)],
  fail_fast~ : Bool = false,
  check_average~ : Bool = false,
) -> RunStream[AccuracyResult] raise InputError {
  let evaluate = match compare_func {
    Some(f) => f
    None => (a, b) => compare(a, b).comparison()
  }
  comparison_stream(
    [{ name: "default", evaluate, }],
    comparisons,
    fail_fast,
    check_average,
    results => results.comparisons[0],
  )
}

///|
/// Evaluate a nonempty list of named comparison functions for each pair
/// and sample. On a mismatch, fail_fast completes the current set of
/// functions before stopping. Each criterion has its own average verdict.
pub fn multi_accuracy_stream(
  functions : ArrayView[CompareFunc],
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  comparisons? : Array[(Int32, Int32)],
  fail_fast~ : Bool = false,
  check_average~ : Bool = false,
) -> RunStream[AccuracyResults] raise InputError {
  comparison_stream(
    functions,
    comparisons,
    fail_fast,
    check_average,
    x => x,
    iteration_functions~,
  )
}

///|
// All entry points use the same iteration order and runner checks. Keep
// reports per function and pair, never per-function copies of the tensors.
fn[T] comparison_stream(
  functions : ArrayView[CompareFunc],
  comparisons : Array[(Int32, Int32)]?,
  fail_fast : Bool,
  check_average : Bool,
  complete : (AccuracyResults) -> T,
  iteration_functions~ : ArrayView[IterationCompareFunc] = [],
  validate? : (RunResults, Int32, Int32) -> Bool,
) -> RunStream[T] raise InputError {
  guard !check_average || !fail_fast else {
    raise InvalidInput("check_average cannot be combined with fail_fast")
  }
  let funcs = functions.map(f => IterationCompareFunc::{
    name: f.name,
    evaluate: (_, a, _, b) => (f.evaluate)(a.outputs, b.outputs),
  })
  for f in iteration_functions {
    funcs.push(f)
  }
  let criteria = funcs.map(f => f.name)
  check_criteria(criteria)
  let requested = comparisons.map(xs => xs.copy())
  let mut pairs : Array[(Int32, Int32)] = []
  let names = []
  let rows : Array[Array[Array[Comparison]]] = funcs.map(_ => [])
  let mut skipped = false
  fn consume(
    batch : RunResults,
    start : Int32,
    more : Bool,
  ) -> Bool raise InputError {
    let runners = batch.runners
    if start == 0 {
      pairs = runner_pairs(runners.length(), requested)
      for (a, b) in pairs {
        names.push((runners[a].name, runners[b].name))
        for group in rows {
          group.push([])
        }
      }
    }
    for j in 0..<batch.iteration_count() {
      // Inspect every runner, including those outside the selected pairs.
      // Keep the comparison diagnostics for this same sample on failure.
      let valid = match validate {
        Some(check) => check(batch, j, start + j)
        None => true
      }
      for p, (a, b) in pairs {
        let left = runners[a].iterations[j]
        let right = runners[b].iterations[j]
        let mut matched = true
        for c, f in funcs {
          let row = (f.evaluate)(runners[a].name, left, runners[b].name, right) catch {
            InvalidInput(msg) => {
              let prefix = if funcs.length() > 1 { "\{f.name}: " } else { "" }
              raise InvalidInput(
                "\{prefix}pair \{a},\{b}, iteration \{start+j}: \{msg}",
              )
            }
          }
          rows[c][p].push(row)
          matched = matched && row.passed
        }
        if fail_fast && !matched {
          skipped = more ||
            j + 1 < batch.iteration_count() ||
            p + 1 < pairs.length()
          return false
        }
      }
      if fail_fast && !valid {
        skipped = more || j + 1 < batch.iteration_count()
        return false
      }
    }
    true
  }
  new_stream(consume, () => {
    let reports = rows.mapi((c, group) => {
      let results = pairs.mapi((i, pair) => {
        let (a, b) = pair
        let (reference, actual) = names[i]
        summarize_pair(a, b, reference, actual, group[i], check_average) catch {
          InvalidInput(msg) if funcs.length() > 1 =>
            raise InvalidInput("\{criteria[c]}: \{msg}")
          e => raise e
        }
      })
      summarize_accuracy(results, check_average, skipped)
    })
    complete(collect_results(criteria, reports))
  })
}

///|
/// Transform one aligned sample at a time before delivering it to this
/// evaluator. Each runner is transformed once per visited sample, even
/// when it belongs to more than one pair. Use the returned stream for
/// all pushes and finalization.
pub fn[T] RunStream::with_postprocess(
  self : RunStream[T],
  transform : (Tensors) -> Tensors raise InputError,
) -> RunStream[T] {
  self.with_iteration_postprocess((_, row) => transform(row.outputs))
}

///|
/// Transform each visited sample with access to its runner name and runtime.
pub fn[T] RunStream::with_iteration_postprocess(
  self : RunStream[T],
  transform : (String, IterationResult) -> Tensors raise InputError,
) -> RunStream[T] {
  new_stream(
    (batch, start, more) => {
      let count = batch.iteration_count()
      for i in 0..<count {
        let runners = batch.runners.mapi((r, runner) => {
          let row = runner.iterations[i]
          let outputs = transform(runner.name, row) catch {
            InvalidInput(msg) =>
              raise InvalidInput(
                "runner \{r} (\{runner.name}), iteration \{start+i}: \{msg}",
              )
          }
          guard !outputs.is_empty() else {
            raise InvalidInput(
              "runner \{r} (\{runner.name}), iteration \{start+i}: postprocessing returned empty outputs",
            )
          }
          RunnerResults::{
            name: runner.name,
            iterations: [{ ..row, outputs, }],
          }
        })
        if !self.push({ runners, }, more=more || i + 1 < count) {
          return false
        }
      }
      true
    },
    () => self.finish(),
  )
}

///|
/// Validate values across batches and number iterations globally.
pub fn validation_stream(
  check_nan? : Bool,
  check_inf? : Bool,
  fail_fast~ : Bool = false,
) -> RunStream[RunValidation] {
  let checks = []
  let mut first_failure = None
  new_stream(
    (batch, start, _) => {
      let failed = append_validation(
        batch, start, checks, check_nan, check_inf, fail_fast,
      )
      if first_failure is None {
        first_failure = failed
      }
      !fail_fast || failed is None
    },
    () => { passed: first_failure is None, first_failure, checks, },
  )
}
