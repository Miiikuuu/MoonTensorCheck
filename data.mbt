// SPDX-License-Identifier: Apache-2.0

///|
/// A named output set, aligned run matrix or sequence of input sets.
pub using @data {type Dataset}

///|
/// Tensor data or a saved accuracy comparison, selected by the root schema.
pub using @tensor_json {type InspectionSource}

///|
/// Read a JSON document for inspection. Set feed=true for per-iteration
/// files where a lone dictionary, even an empty one, is one input.
pub fn parse_inspection_bytes(
  input : BytesView,
  feed? : Bool,
) -> InspectionSource raise InputError {
  @tensor_json.parse_inspection_bytes(input, feed?) catch {
    e => raise input_error(e)
  }
}

///|
/// Accept native tensor, input and run documents or Polygraphy NumPy JSON.
pub fn parse_data(text : String) -> Dataset raise InputError {
  @tensor_json.parse_data(text) catch {
    e => raise input_error(e)
  }
}

///|
/// Decode UTF-8 dataset bytes, including Polygraphy saved outputs.
pub fn parse_data_bytes(input : BytesView) -> Dataset raise InputError {
  @tensor_json.parse_data_bytes(input) catch {
    e => raise input_error(e)
  }
}

///|
/// Serialize data as native JSON or Polygraphy JSON with binary arrays.
pub fn data_json(
  dataset : Dataset,
  polygraphy? : Bool,
) -> String raise InputError {
  @tensor_json.data_json(dataset, polygraphy?) catch {
    e => raise input_error(e)
  }
}

///|
/// Select a sequence of samples from an input or a specified runner.
pub fn samples(
  dataset : Dataset,
  runner? : Int32,
) -> ReadOnlyArray[Tensors] raise InputError {
  dataset.samples(runner?) catch {
    e => raise input_error(e)
  }
}

///|
/// Assign a runner name to input data. Existing runs retain their names.
pub fn as_runs(dataset : Dataset, name : String) -> RunResults raise InputError {
  dataset.as_runs(name) catch {
    e => raise input_error(e)
  }
}

///|
/// Combine aligned runners as additional columns for comparison.
pub fn join_runs(parts : ArrayView[RunResults]) -> RunResults raise InputError {
  @data.join_runs(parts) catch {
    e => raise input_error(e)
  }
}

///|
/// Append samples from compatible input files or run matrices.
pub fn concat_data(datasets : ArrayView[Dataset]) -> Dataset raise InputError {
  @data.concat(datasets) catch {
    e => raise input_error(e)
  }
}

///|
/// Combine outputs from aligned samples. Reject name collisions unless
/// overwrite=true is set, in which case the last value wins.
pub fn merge_data(
  datasets : ArrayView[Dataset],
  overwrite? : Bool,
) -> Dataset raise InputError {
  @data.merge(datasets, overwrite?) catch {
    e => raise input_error(e)
  }
}

///|
/// Finite-value statistics and optional previews for inspected tensors.
pub using @data {type DataSummary, type IterationSummary, type TensorSummary}

///|
/// Inspect one or all iterations, optionally including histograms and
/// bounded previews. Pass num_items=-1 to include every value.
pub fn inspect_data(
  dataset : Dataset,
  all? : Bool,
  histogram? : Bool,
  num_items? : Int32,
) -> DataSummary raise InputError {
  @data.inspect_data(dataset, all?, histogram?, num_items?) catch {
    e => raise input_error(e)
  }
}

///|
/// Inspect a stream of aligned runs without keeping previous tensor arrays.
/// By default report only the first sample of each runner, but count every
/// iteration. Explicit previews are retained in the final report.
pub fn inspection_stream(
  all? : Bool,
  histogram? : Bool,
  num_items? : Int32,
) -> RunStream[DataSummary] raise InputError {
  let inner = @data.inspection_stream(all?, histogram?, num_items?) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// An incremental inspector for either input batches or aligned runs.
struct DataInspector {
  inner : @data.Inspector
}

///|
/// Keep summaries of selected samples while validating every input batch.
pub fn data_inspector(
  all? : Bool,
  histogram? : Bool,
  num_items? : Int32,
) -> DataInspector raise InputError {
  let inner = @data.inspector(all?, histogram?, num_items?) catch {
    e => raise input_error(e)
  }
  { inner, }
}

///|
/// Append a batch, preserving the original input order or runner layout.
pub fn DataInspector::push(
  self : DataInspector,
  data : Dataset,
) -> Unit raise InputError {
  self.inner.push(data) catch {
    e => raise input_error(e)
  }
}

///|
/// Finish the inspection once. An empty or rejected stream is an error.
pub fn DataInspector::finish(
  self : DataInspector,
) -> DataSummary raise InputError {
  self.inner.finish() catch {
    e => raise input_error(e)
  }
}

///|
/// Draw reproducible standard normal values for synthetic numeric tensors.
pub using @data {normal_sampler}
