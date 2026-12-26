// SPDX-License-Identifier: Apache-2.0

///|
/// A single named output set, an ordered sequence of inputs, or aligned
/// results from one or more runners.
pub(all) enum Dataset {
  Outputs(@comparator.Tensors)
  Inputs(ReadOnlyArray[@comparator.Tensors])
  Runs(@comparator.RunResults)
}

///|
/// Number of samples, or aligned iterations per runner for a run matrix.
pub fn Dataset::iteration_count(self : Dataset) -> Int32 {
  match self {
    Outputs(_) => 1
    Inputs(rows) => rows.length()
    Runs(runs) => runs.iteration_count()
  }
}

///|
/// Return the input sequence, treating one tensor set as one iteration.
/// An explicit runner is required when a set of results has several.
pub fn Dataset::samples(
  self : Dataset,
  runner? : Int32,
) -> ReadOnlyArray[@comparator.Tensors] raise @comparator.InputError {
  if runner is Some(_) && !(self is Runs(_)) {
    raise @comparator.InvalidInput("runner selection requires run results")
  }
  match self {
    Outputs(values) => [values]
    Inputs(samples) => {
      guard !samples.is_empty() else {
        raise @comparator.InvalidInput("empty input data")
      }
      samples
    }
    Runs(runs) => {
      guard runner is Some(_) || runs.runners.length() == 1 else {
        raise @comparator.InvalidInput("select one runner by index")
      }
      let index = runner.unwrap_or(0)
      guard index >= 0 && index < runs.runners.length() else {
        raise @comparator.InvalidInput("runner index out of range")
      }
      runs.runners[index].iterations.map(it => it.outputs)
    }
  }
}

///|
/// Label the input samples as a new runner, preserving existing runs.
pub fn Dataset::as_runs(
  self : Dataset,
  name : String,
) -> @comparator.RunResults raise @comparator.InputError {
  match self {
    Runs(runs) => runs
    _ => {
      let iterations = self
        .samples()
        .map(outputs => @comparator.IterationResult::{ outputs, runtime: None, })
      @comparator.from_runs([{ name, iterations, }])
    }
  }
}

///|
/// Combine runner columns without modifying the iteration sequence.
pub fn join_runs(
  parts : ArrayView[@comparator.RunResults],
) -> @comparator.RunResults raise @comparator.InputError {
  let runners = []
  for part in parts {
    for runner in part.runners {
      runners.push(runner)
    }
  }
  @comparator.from_runs(runners)
}

///|
/// Append samples. Run matrices must have the same ordered runner names.
/// Result files and plain input samples cannot be mixed.
pub fn concat(
  datasets : ArrayView[Dataset],
) -> Dataset raise @comparator.InputError {
  guard !datasets.is_empty() else {
    raise @comparator.InvalidInput("no data to concatenate")
  }
  let runs = []
  let inputs = []
  for d in datasets {
    match d {
      Runs(part) => runs.push(part)
      _ =>
        for sample in d.samples() {
          inputs.push(sample)
        }
    }
  }
  if runs.is_empty() {
    return Inputs(ReadOnlyArray::from_array(inputs))
  }
  guard inputs.is_empty() else {
    raise @comparator.InvalidInput("cannot concatenate inputs with run results")
  }
  Runs(@comparator.concat_runs(runs))
}

///|
/// Merge named outputs at the same iteration index. Each runner supplies
/// one input stream. Reject unequal lengths and duplicate names by default.
pub fn merge(
  datasets : ArrayView[Dataset],
  overwrite~ : Bool = false,
) -> Dataset raise @comparator.InputError {
  let streams = []
  for d in datasets {
    match d {
      Runs(runs) =>
        for r in runs.runners {
          streams.push(r.iterations.map(x => x.outputs))
        }
      _ => streams.push(d.samples())
    }
  }
  guard !streams.is_empty() else {
    raise @comparator.InvalidInput("no data to merge")
  }
  let count = streams[0].length()
  guard streams.all(stream => stream.length() == count) else {
    raise @comparator.InvalidInput(
      "input streams have different iteration counts",
    )
  }
  let inputs = ReadOnlyArray::makei(count, i => {
    let columns = Map([])
    for stream in streams {
      for t in stream[i].tensors() {
        guard overwrite || !columns.contains(t.name) else {
          raise @comparator.InvalidInput(
            "duplicate output name in merge: \{t.name}",
          )
        }
        columns[t.name] = t
      }
    }
    @comparator.from_tensors(columns.values().collect())
  })
  Inputs(inputs)
}
