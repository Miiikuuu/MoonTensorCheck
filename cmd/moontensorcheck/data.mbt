// SPDX-License-Identifier: Apache-2.0

///|
let data_usage =
  #|Usage: moontensorcheck data COMMAND FILE... -o OUTPUT [options]
  #|  generate METADATA -o OUTPUT   Generate reproducible model inputs
  #|  adapt METADATA INPUT -o FILE  Adapt cached inputs for another runner
  #|  metadata FILE -o SPEC         Infer metadata from a sample
  #|  import-onnx CASE_OR_ROOT -o DIR [--model FILE.onnx] [--polygraphy]
  #|      Import numbered TensorProto test cases into input and reference directories
  #|  check METADATA INPUT...       Check every feed against the metadata
  #|  convert   Read or write MoonTensorCheck and Polygraphy data
  #|  split     Write one JSON file per sample in a new or empty directory
  #|  concat    Append samples in file order
  #|  join      Combine aligned runners for accuracy comparison
  #|  merge     Merge named tensors at each sample position
  #|  --polygraphy    Write NumPy-backed Polygraphy JSON
  #|  --runner I      Select an output runner for conversion (zero-based)
  #|  --iteration I   Extract a single sample during conversion
  #|  --overwrite     Allow later tensors to replace earlier names during merge
  #|Files and import-onnx directories must be new. Other directories may be empty.
  #|Use data generate --help for input options. --overwrite only affects tensor names.

///|
async fn load_data(path : String, feed~ : Bool = false) -> @mtc.Dataset {
  if binary_tensor_file(path) {
    return Outputs(load(path))
  }
  try {
    let input = @fs.read_binary(path)
    if feed {
      guard @mtc.parse_inspection_bytes(input, feed=true) is Data(batch) else {
        raise @mtc.InvalidInput("expected input data, got accuracy scores")
      }
      batch
    } else {
      @mtc.parse_data_bytes(input)
    }
  } catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
async fn save_data(
  path : String,
  data : @mtc.Dataset,
  polygraphy : Bool,
) -> Unit {
  if path.to_lower().has_suffix(".json") {
    let text = @mtc.data_json(data, polygraphy~)
    @fs.write_text(path, text + "\n", create_mode=CreateNew)
    return
  }
  guard !polygraphy else {
    raise @mtc.InvalidInput("--polygraphy needs a .json output")
  }
  let rows = @mtc.samples(data)
  guard rows.length() == 1 else {
    raise @mtc.InvalidInput("select one iteration for .npy, .npz or .pb output")
  }
  save(path, rows[0])
}

///|
fn select_data(
  dataset : @mtc.Dataset,
  runner : Int32?,
  iteration : Int32?,
) -> @mtc.Dataset raise @mtc.InputError {
  if runner is None && iteration is None {
    return dataset
  }
  let rows = @mtc.samples(dataset, runner?)
  if iteration is Some(i) {
    guard i >= 0 && i < rows.length() else {
      raise @mtc.InvalidInput("iteration index out of range")
    }
    return Outputs(rows[i])
  }
  Inputs(rows)
}

///|
async fn prepare_directory(path : String) -> Unit {
  @fs.mkdir(path, recursive=true, allow_existing=true)
  guard @fs.readdir(path, include_hidden=true).is_empty() else {
    raise @mtc.InvalidInput("\{path}: expected an empty output directory")
  }
}

///|
fn iteration_stem(path : String, index : Int32) -> String {
  let name = index.to_string().pad_start(10, '0')
  "\{path}/\{name}"
}

///|
fn iteration_path(path : String, index : Int32) -> String {
  iteration_stem(path, index) + ".json"
}

///|
fn data_rows(data : @mtc.Dataset) -> Iter[@mtc.Dataset] raise @mtc.InputError {
  match data {
    Runs(runs) => runs.split().map(row => Runs(row))
    _ => @mtc.samples(data).iter().map(row => Outputs(row))
  }
}

///|
async fn split_data(
  path : String,
  data : @mtc.Dataset,
  polygraphy : Bool,
) -> Unit {
  prepare_directory(path)
  for i, row in data_rows(data).iter2() {
    save_data(iteration_path(path, i), row, polygraphy)
  }
}

///|
async fn data_command(args : ArrayView[String]) -> Int32 {
  if args is ["adapt", .. tail] {
    return adapt_inputs(tail)
  }
  if args is ["generate", .. tail] {
    return generate_inputs(tail)
  }
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(data_usage)
    return 0
  }
  let command = args[0]
  if command == "check" {
    return check_inputs(args[1:])
  }
  guard command
    is ("metadata"
    | "convert"
    | "split"
    | "concat"
    | "merge"
    | "join"
    | "import-onnx") else {
    raise @mtc.InvalidInput(data_usage)
  }
  let paths = []
  let mut target = None
  let mut polygraphy = false
  let mut overwrite = false
  let mut model = None
  let mut runner = None
  let mut iteration = None
  for i = 1; i < args.length(); i = i + 1 {
    match args[i] {
      "--polygraphy" => polygraphy = true
      "--overwrite" => overwrite = true
      "--model" if command == "import-onnx" => {
        guard model is None &&
          i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") else {
          raise @mtc.InvalidInput("--model expects one ONNX model path")
        }
        model = Some(args[i + 1])
        continue i + 2
      }
      "-o" | "--output" => {
        guard target is None && i + 1 < args.length() else {
          raise @mtc.InvalidInput("expected one output path")
        }
        target = Some(args[i + 1])
        continue i + 2
      }
      "--runner" => {
        runner = Some(integer_option(args, i, runner))
        continue i + 2
      }
      "--iteration" => {
        iteration = Some(integer_option(args, i, iteration))
        continue i + 2
      }
      x if x.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown data option: \{x}")
      path => paths.push(path)
    }
  }
  guard !paths.is_empty() && target is Some(path) else {
    raise @mtc.InvalidInput(data_usage)
  }
  guard !overwrite || command == "merge" else {
    raise @mtc.InvalidInput("--overwrite requires merge")
  }
  if command == "import-onnx" {
    guard paths.length() == 1 &&
      iteration is None &&
      runner is None &&
      !path.is_blank() &&
      !path.has_prefix("-") else {
      raise @mtc.InvalidInput(
        "data import-onnx CASE_OR_ROOT -o DIR [--model FILE.onnx] [--polygraphy]",
      )
    }
    return import_onnx_tests(paths[0], path, model, polygraphy)
  }
  if command == "metadata" {
    guard paths.length() == 1 && !polygraphy else {
      raise @mtc.InvalidInput(
        "data metadata expects one source and produces native metadata",
      )
    }
    let (data, index) = load_iteration(paths[0], iteration.unwrap_or(0))
    let sample = select_data(data, runner, Some(index))
    let inputs = @mtc.samples(sample)
    let doc = @json.to_json(@mtc.from_feed_dict(inputs[0])).stringify(indent=2)
    @fs.write_text(path, doc + "\n", create_mode=CreateNew)
    return 0
  }
  if command == "convert" {
    guard paths.length() == 1 else {
      raise @mtc.InvalidInput("data convert expects one file")
    }
    if iteration is Some(requested) {
      let (data, index) = load_iteration(paths[0], requested)
      save_data(path, select_data(data, runner, Some(index)), polygraphy)
      return 0
    }
  } else if runner is Some(_) || iteration is Some(_) {
    raise @mtc.InvalidInput(
      "runner and iteration selection require data convert",
    )
  }
  if command == "split" {
    guard paths.length() == 1 else {
      raise @mtc.InvalidInput("data split expects one file")
    }
    if index_data_file(paths[0]) is Some(reader) {
      defer reader.close()
      split_indexed(reader, path, polygraphy)
    } else {
      split_data(path, load_data(paths[0]), polygraphy)
    }
    return 0
  }
  let datasets = []
  for source in paths {
    datasets.push(load_data(source))
  }
  let result : @mtc.Dataset = match command {
    "convert" => select_data(datasets[0], runner, iteration)
    "concat" => @mtc.concat_data(datasets)
    "merge" => @mtc.merge_data(datasets, overwrite~)
    _ => {
      let parts = datasets.mapi((i, d) => @mtc.as_runs(d, paths[i]))
      Runs(@mtc.join_runs(parts))
    }
  }
  save_data(path, result, polygraphy)
  0
}
