// SPDX-License-Identifier: Apache-2.0

///|
/// Immutable inputs and ordered comparison and validation results for
/// multiple runners evaluating the same sequence of samples.
pub using @comparator {
  type RunResults,
  type RunnerResults,
  type IterationResult,
  type AccuracyResult,
  type PairResult,
  type Average,
  type RunValidation,
  type IterationValidation,
  validate_runs,
}

///|
/// Construct a nonempty set of aligned runner outputs.
pub fn from_runs(
  runners : ArrayView[RunnerResults],
) -> RunResults raise InputError {
  @comparator.from_runs(runners) catch {
    e => raise input_error(e)
  }
}

///|
/// Decode runner names, timings and tensor outputs from a run document.
pub fn parse_runs(text : String) -> RunResults raise InputError {
  @tensor_json.parse_runs(text) catch {
    e => raise input_error(e)
  }
}

///|
/// Append samples from runs with the same runner names and order.
pub fn concat_runs(
  parts : ArrayView[RunResults],
) -> RunResults raise InputError {
  @comparator.concat_runs(parts) catch {
    e => raise input_error(e)
  }
}

///|
/// Transform all iterations without overwriting outputs or timings.
pub fn postprocess(
  results : RunResults,
  transform : (Tensors) -> Tensors raise InputError,
) -> RunResults raise InputError {
  postprocess_iterations(results, (_, row) => transform(row.outputs))
}

///|
/// Transform outputs in runner order with access to each runner's name
/// and elapsed time. The returned runs retain the original metadata.
pub fn postprocess_iterations(
  results : RunResults,
  transform : (String, IterationResult) -> Tensors raise InputError,
) -> RunResults raise InputError {
  @comparator.postprocess_iterations(results, (name, row) => {
    transform(name, row) catch {
      InvalidInput(msg) => raise @comparator.InvalidInput(msg)
    }
  }) catch {
    e => raise input_error(e)
  }
}

///|
/// Compare adjacent runners or selected pairs of indices. Default to
/// elementwise checks. The callback can instead return compare_metric,
/// compare_indices, or the comparison() of a compare_stat report.
pub fn compare_accuracy(
  results : RunResults,
  compare_func? : (Tensors, Tensors) -> Comparison raise InputError,
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
) -> AccuracyResult raise InputError {
  let stream = accuracy_stream(
    compare_func?,
    comparisons?,
    fail_fast?,
    check_average?,
  )
  ignore(stream.push(results))
  stream.finish()
}

///|
/// An incremental evaluator that retains diagnostics across batches.
struct RunStream[T] {
  inner : @comparator.RunStream[T]
}

///|
/// Append aligned outputs. A false return indicates fail_fast. Set more=true
/// if a later batch is pending so stopped_early reflects unread samples.
pub fn[T] RunStream::push(
  self : RunStream[T],
  batch : RunResults,
  more~ : Bool = false,
) -> Bool raise InputError {
  self.inner.push(batch, more~) catch {
    e => raise input_error(e)
  }
}

///|
/// Transform each visited runner output once, before validation, inspection
/// or comparison. Push into the returned stream and finish it once. No
/// outputs beyond the first failing sample are transformed on early exit.
pub fn[T] RunStream::with_postprocess(
  self : RunStream[T],
  transform : (Tensors) -> Tensors raise InputError,
) -> RunStream[T] {
  self.with_iteration_postprocess((_, row) => transform(row.outputs))
}

///|
/// Transform each visited runner once per sample, retaining the original
/// runner names and runtimes for validation and comparison.
pub fn[T] RunStream::with_iteration_postprocess(
  self : RunStream[T],
  transform : (String, IterationResult) -> Tensors raise InputError,
) -> RunStream[T] {
  let inner = self.inner.with_iteration_postprocess((name, row) => {
    transform(name, row) catch {
      InvalidInput(msg) => raise @comparator.InvalidInput(msg)
    }
  })
  { inner, }
}

///|
/// Finalize a nonempty stream exactly once.
pub fn[T] RunStream::finish(self : RunStream[T]) -> T raise InputError {
  self.inner.finish() catch {
    e => raise input_error(e)
  }
}

///|
/// Validate runner batches without keeping tensor payloads between calls.
pub fn validation_stream(
  check_nan? : Bool,
  check_inf? : Bool,
  fail_fast? : Bool,
) -> RunStream[RunValidation] {
  { inner: @comparator.validation_stream(check_nan?, check_inf?, fail_fast?), }
}

///|
/// Compare batches with a common runner layout, averaging over individual
/// iterations when requested. Stop on errors and discard the stream.
pub fn accuracy_stream(
  compare_func? : (Tensors, Tensors) -> Comparison raise InputError,
  comparisons? : Array[(Int32, Int32)],
  fail_fast? : Bool,
  check_average? : Bool,
) -> RunStream[AccuracyResult] raise InputError {
  fn evaluate(
    a : Tensors,
    b : Tensors,
  ) -> Comparison raise @comparator.InputError {
    guard compare_func is Some(f) else {
      return @comparator.compare(a, b).comparison()
    }
    f(a, b) catch {
      InvalidInput(msg) => raise @comparator.InvalidInput(msg)
    }
  }
  let inner = @comparator.accuracy_stream(
    compare_func=evaluate,
    comparisons?,
    fail_fast?,
    check_average?,
  ) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Write a NumPy-backed Polygraphy RunResults document with timings.
pub fn polygraphy_json(runs : RunResults) -> String raise InputError {
  @tensor_json.polygraphy_json(runs) catch {
    e => raise input_error(e)
  }
}

///|
/// Parse a UTF-8 run file, decoding large embedded NumPy arrays from bytes.
pub fn parse_runs_bytes(input : BytesView) -> RunResults raise InputError {
  @tensor_json.parse_runs_bytes(input) catch {
    e => raise input_error(e)
  }
}
