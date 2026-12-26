// SPDX-License-Identifier: Apache-2.0

///|
fn test_path(
  args : ArrayView[String],
  i : Int32,
  previous : String?,
) -> String raise @mtc.InputError {
  guard previous is None &&
    i + 1 < args.length() &&
    !args[i + 1].has_prefix("-") &&
    !args[i + 1].is_blank() else {
    raise @mtc.InvalidInput("\{args[i]} expects one path")
  }
  args[i + 1]
}

///|
// Both commands validate the graph only when explicitly requested. Copying
// a model into an export is a separate opt-in.
async fn onnx_cases(args : ArrayView[String]) -> Int32 {
  let exporting = args[0] == "export-onnx"
  let mut source = None
  let mut target = None
  let mut model = None
  let mut expected = None
  let mut runner = None
  let mut copy = false
  let mut polygraphy = false
  for i = 1; i < args.length(); i = i + 1 {
    match args[i] {
      "--model" => {
        model = Some(test_path(args, i, model))
        continue i + 2
      }
      "-o" | "--output" => {
        target = Some(test_path(args, i, target))
        continue i + 2
      }
      "--expected" if exporting => {
        expected = Some(test_path(args, i, expected))
        continue i + 2
      }
      "--runner" if exporting => {
        runner = Some(integer_option(args, i, runner))
        continue i + 2
      }
      "--copy-model" if exporting => copy = true
      "--polygraphy" if !exporting => polygraphy = true
      arg if arg.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown \{args[0]} option: \{arg}")
      arg if source is None && !arg.is_blank() => source = Some(arg)
      _ => raise @mtc.InvalidInput("\{args[0]} expects one source")
    }
  }
  guard source is Some(input) && target is Some(path) else {
    raise @mtc.InvalidInput(data_usage)
  }
  guard !copy || model is Some(_) else {
    raise @mtc.InvalidInput("--copy-model requires --model")
  }
  guard runner is None || (expected is Some(_) && runner is Some(i) && i >= 0) else {
    raise @mtc.InvalidInput(
      "--runner requires --expected and a nonnegative index",
    )
  }
  let output = @path.Path(path).resolve().to_string()
  guard !@fs.exists(output) else {
    raise @mtc.InvalidInput("expected a new output directory: \{path}")
  }
  guard @fs.exists(input) else {
    raise @mtc.InvalidInput("missing ONNX test source: \{input}")
  }
  // Keep partial iterations private. The exclusive sibling and destination
  // reside on the same filesystem, and neither can replace existing data.
  let parent = @path.Path(output).dirname().to_string()
  let staging = "\{parent}/.mtc-onnx-\{@async.now()}-\{output.hash()}"
  @fs.mkdir(staging, permission=0o700, recursive=true, allow_existing=false)
  errdefer @fs.remove(staging, recursive=true, allow_missing=true)
  let summary = if exporting {
    export_onnx_tests(input, staging, model, expected, runner, copy)
  } else {
    import_onnx_tests(input, staging, model, polygraphy)
  }
  @fs.rename(staging, output, replace=false)
  println(summary)
  0
}

///|
fn check_test_ports(
  row : @mtc.Tensors,
  metadata : @mtc.TensorMetadata?,
  symbols : Map[String, Int32],
) -> Unit raise @mtc.InputError {
  if metadata is Some(contract) {
    @mtc.check_inputs(contract, row)
    // ONNX symbolic dimensions have model-wide scope, including the
    // boundary between inputs and expected outputs in one test case.
    for port in contract.inputs {
      let tensor = row.get(port.name).unwrap()
      for i, dim in port.shape {
        if dim is Symbol(key) {
          let size = tensor.shape[i]
          if symbols.get(key) is Some(bound) && bound != size {
            raise @mtc.InvalidInput(
              "\{port.name}: \{key}=\{size} conflicts with \{bound}",
            )
          }
          symbols[key] = size
        }
      }
    }
  }
}

///|
// Drop the graph and any weight payloads before reading the first sample.
async fn test_metadata(
  model : String?,
  expected : Bool,
  copy_to~ : String? = None,
) -> (@mtc.TensorMetadata?, @mtc.TensorMetadata?) {
  guard model is Some(path) else { return (None, None) }
  guard @fs.kind(path) == Regular else {
    raise @mtc.InvalidInput("expected a regular model file: \{path}")
  }
  let data = @fs.read_binary(path)
  let graph = @onnx.parse(data)
  if copy_to is Some(destination) {
    guard graph.external_ranges().is_empty() else {
      raise @mtc.InvalidInput(
        "--copy-model requires a self-contained model with embedded weights",
      )
    }
    @fs.write_binary(destination, data, create_mode=CreateNew)
  }
  (
    Some(graph.input_metadata()),
    if expected {
      Some(graph.output_metadata())
    } else {
      None
    },
  )
}
