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
  @comparator.postprocess(results, x => {
    transform(x) catch {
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
  @comparator.compare_accuracy(
    results,
    compare_func=evaluate,
    comparisons?,
    fail_fast?,
    check_average?,
  ) catch {
    e => raise input_error(e)
  }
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
