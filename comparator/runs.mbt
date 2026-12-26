// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy comparator/struct.py. MoonTensorCheck validates
// the complete runner matrix and keeps its shape immutable.

///|
/// Outputs from one inference and optional elapsed time in seconds.
#derive(ToJson)
pub(all) struct IterationResult {
  outputs : Tensors
  runtime : Double?
}

///|
/// One named runner and its outputs, in input order.
#derive(ToJson)
pub(all) struct RunnerResults {
  name : String
  iterations : ReadOnlyArray[IterationResult]
}

///|
/// A nonempty rectangular set of runs. Position identifies each runner
/// even when two engines share a name.
#derive(ToJson)
pub struct RunResults {
  runners : ReadOnlyArray[RunnerResults]
}

///|
/// Validate names, times and iteration counts before doing any comparisons.
pub fn from_runs(
  runners : ArrayView[RunnerResults],
) -> RunResults raise InputError {
  guard !runners.is_empty() else { raise InvalidInput("empty runner list") }
  let count = runners[0].iterations.length()
  guard count > 0 else {
    raise InvalidInput("at least one iteration is required")
  }
  for i, runner in runners {
    guard !runner.name.is_blank() else {
      raise InvalidInput("runner \{i}: blank name")
    }
    guard runner.iterations.length() == count else {
      raise InvalidInput(
        "runner \{i} (\{runner.name}): expected \{count} iterations, got \{runner.iterations.length()}",
      )
    }
    for j, iteration in runner.iterations {
      guard !iteration.outputs.is_empty() else {
        raise InvalidInput("empty outputs at iteration \{j} of runner \{i}")
      }
      if iteration.runtime is Some(t) && (!t.is_finite() || t < 0) {
        raise InvalidInput(
          "runner \{i}, iteration \{j}: runtime must be finite and non-negative",
        )
      }
    }
  }
  { runners: ReadOnlyArray::from_array(runners), }
}

///|
/// Number of aligned samples per runner.
pub fn RunResults::iteration_count(self : RunResults) -> Int32 {
  self.runners[0].iterations.length()
}

///|
/// Iterate over single-sample runs without copying tensor payloads.
pub fn RunResults::split(self : RunResults) -> Iter[RunResults] {
  self.runners[0].iterations
  .iter()
  .mapi((i, _) => RunResults::{
    runners: self.runners.map(r => {
      name: r.name,
      iterations: [r.iterations[i]],
    }),
  })
}

///|
/// Append iterations in order. All parts must have the same runner names
/// in the same order. Tensor values and shapes can change between samples.
pub fn concat_runs(
  parts : ArrayView[RunResults],
) -> RunResults raise InputError {
  guard !parts.is_empty() else { raise InvalidInput("no runs to concatenate") }
  let first = parts[0].runners
  let iters : Array[Array[IterationResult]] = Array::makei(first.length(), _ => {
    []
  })
  for i, part in parts {
    guard part.runners.length() == first.length() else {
      raise InvalidInput("run \{i}: runner count changed")
    }
    for j, r in part.runners {
      guard r.name == first[j].name else {
        raise InvalidInput(
          "run \{i}: expected runner \{first[j].name} at position \{j}",
        )
      }
      for sample in r.iterations {
        iters[j].push(sample)
      }
    }
  }
  {
    runners: first.mapi((i, r) => {
      name: r.name,
      iterations: ReadOnlyArray::from_array(iters[i]),
    }),
  }
}

///|
/// Transform each runner output without altering the input runs or timings.
pub fn postprocess(
  results : RunResults,
  transform : (Tensors) -> Tensors raise InputError,
) -> RunResults raise InputError {
  postprocess_iterations(results, (_, row) => transform(row.outputs))
}

///|
/// Transform the named iterations in runner order. The callback can read
/// the original timing. Only the output tensors are replaced.
pub fn postprocess_iterations(
  results : RunResults,
  transform : (String, IterationResult) -> Tensors raise InputError,
) -> RunResults raise InputError {
  let runners = results.runners.map(r => {
    let iterations = r.iterations.map(it => {
      let outputs = transform(r.name, it)
      guard !outputs.is_empty() else {
        raise InvalidInput("\{r.name}: postprocessing returned empty outputs")
      }
      { ..it, outputs, }
    })
    { ..r, iterations, }
  })
  { runners, }
}
