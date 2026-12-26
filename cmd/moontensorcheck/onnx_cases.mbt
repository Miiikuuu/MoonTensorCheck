// SPDX-License-Identifier: Apache-2.0
//
// ONNX backend tests group numbered TensorProtos into test_data_set_N
// directories. Only the numbered cases are iterations. Multiple inputs
// within a case belong to one feed.

///|
priv struct TestSet {
  path : String
  inputs : Map[Int32, String]
  outputs : Map[Int32, String]
}

///|
fn fixture_index(
  seen : Map[Int32, String],
  name : String,
  prefix : String,
  suffix : String,
) -> Unit raise @mtc.InputError {
  let id = name[prefix.length():name.length() - suffix.length()]
  guard !id.is_empty() && id.iter().all(c => c is ('0'..<='9')) else {
    raise @mtc.InvalidInput("invalid numbered ONNX test entry: \{name}")
  }
  let index = @string.parse_int(id, radix=10) catch {
    _ => raise @mtc.InvalidInput("invalid ONNX test index: \{name}")
  }
  guard index >= 0 && !seen.contains(index) else {
    raise @mtc.InvalidInput("duplicate ONNX test index: \{name}")
  }
  seen[index] = name
}

///|
fn fixture_names(names : Map[Int32, String]) -> Array[String] {
  let ids = names.keys().collect()
  ids.sort()
  ids.map(i => names[i])
}

///|
async fn fixture_sets(root : String) -> Array[TestSet] {
  guard @fs.kind(root, follow_symlink=false) == Directory else {
    raise @mtc.InvalidInput("expected an ONNX test directory: \{root}")
  }
  let names = @fs.readdir(root, include_hidden=false)
  let dirs = Map([])
  let mut direct = false
  for name in names {
    if name.has_prefix("test_data_set_") {
      fixture_index(dirs, name, "test_data_set_", "")
    } else if name.has_suffix(".pb") &&
      (name.has_prefix("input_") || name.has_prefix("output_")) {
      direct = true
    }
  }
  guard direct || !dirs.is_empty() else {
    raise @mtc.InvalidInput("missing ONNX test data in \{root}")
  }
  guard !direct || dirs.is_empty() else {
    raise @mtc.InvalidInput(
      "expected one ONNX test case or a directory of test_data_set_N cases",
    )
  }
  let cases = if direct {
    [root]
  } else {
    fixture_names(dirs).map(dir => "\{root}/\{dir}")
  }
  let result : Array[TestSet] = []
  for path in cases {
    guard direct || @fs.kind(path, follow_symlink=false) == Directory else {
      raise @mtc.InvalidInput("expected a test directory: \{path}")
    }
    let inputs = Map([])
    let outputs = Map([])
    let files = if direct {
      names
    } else {
      @fs.readdir(path, include_hidden=false)
    }
    for name in files {
      guard name.has_suffix(".pb") else { continue }
      if name.has_prefix("input_") {
        fixture_index(inputs, name, "input_", ".pb")
      } else if name.has_prefix("output_") {
        fixture_index(outputs, name, "output_", ".pb")
      }
    }
    guard !inputs.is_empty() || !outputs.is_empty() else {
      raise @mtc.InvalidInput("\{path}: missing input_N.pb and output_N.pb")
    }
    if !result.is_empty() && outputs.is_empty() != result[0].outputs.is_empty() {
      raise @mtc.InvalidInput(
        "all ONNX test cases must agree on whether outputs are present",
      )
    }
    result.push({ path, inputs, outputs, })
  }
  result
}

///|
async fn read_test_ports(
  path : String,
  ports : Map[Int32, String],
  metadata : @mtc.TensorMetadata?,
  symbols : Map[String, Int32],
) -> @mtc.Tensors {
  let ids = ports.keys().collect()
  ids.sort()
  let tensors = []
  for i in ids {
    let source = "\{path}/\{ports[i]}"
    guard @fs.kind(source, follow_symlink=false) == Regular else {
      raise @mtc.InvalidInput("expected a regular test tensor: \{source}")
    }
    let fallback_name = match metadata {
      Some(spec) if i < spec.inputs.length() => spec.inputs[i].name
      _ => ""
    }
    let bytes = @fs.read_binary(source)
    let tensor = @onnx.load_tensor(bytes, fallback_name~).unpack() catch {
      @mtc.InvalidInput("blank tensor name") =>
        raise @mtc.InvalidInput(
          "\{ports[i]}: anonymous tensor needs an indexed port in --model",
        )
      @mtc.InvalidInput(why) => raise @mtc.InvalidInput("\{ports[i]}: \{why}")
    }
    tensors.push(tensor)
  }
  let row = if tensors.is_empty() {
    @mtc.empty_feed()
  } else {
    @mtc.from_tensors(tensors)
  }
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
  row
}

///|
// Drop the graph and any weight payloads before reading the first sample.
async fn test_metadata(
  model : String?,
  expected : Bool,
) -> (@mtc.TensorMetadata?, @mtc.TensorMetadata?) {
  guard model is Some(path) else { return (None, None) }
  let graph = @onnx.parse(@fs.read_binary(path))
  (
    Some(graph.input_metadata()),
    if expected {
      Some(graph.output_metadata())
    } else {
      None
    },
  )
}

///|
async fn import_onnx_tests(
  source : String,
  target : String,
  model : String?,
  polygraphy : Bool,
) -> Int32 {
  let output = @path.Path(target).resolve().to_string()
  guard !@fs.exists(output) else {
    raise @mtc.InvalidInput("expected a new output directory: \{target}")
  }
  let cases = fixture_sets(@path.Path(source).resolve().to_string())
  let expected = !cases[0].outputs.is_empty()
  let (inputs, outputs) = test_metadata(model, expected)
  // A private sibling can be renamed without crossing filesystem
  // boundaries. Invalid later samples never expose a partial dataset.
  let staging = "\{output}.mtc-\{@async.now()}"
  @fs.mkdir(staging, permission=0o700, recursive=true, allow_existing=false)
  errdefer @fs.remove(staging, recursive=true, allow_missing=true)
  let feeds = "\{staging}/inputs"
  let golden = "\{staging}/expected"
  @fs.mkdir(feeds)
  if expected {
    @fs.mkdir(golden)
  }
  let manifest : Array[Json] = []
  for i, item in cases {
    let row = try {
      let symbols = Map([])
      let feed = read_test_ports(item.path, item.inputs, inputs, symbols)
      save_data(iteration_path(feeds, i), Outputs(feed), polygraphy)
      if expected {
        let values = read_test_ports(item.path, item.outputs, outputs, symbols)
        let reference = @mtc.as_runs(Outputs(values), "expected")
        save_data(iteration_path(golden, i), Runs(reference), polygraphy)
      }
      let name = @path.Path(item.path).normalize().basename().to_owned()
      let info : Json = {
        "case": @json.to_json(name),
        "iteration": @json.to_json(i),
        "inputs": @json.to_json(fixture_names(item.inputs)),
        "outputs": @json.to_json(fixture_names(item.outputs)),
      }
      info
    } catch {
      @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{item.path}: \{msg}")
      other => raise other
    }
    manifest.push(row)
  }
  let index : Json = {
    "cases": Json::array(manifest),
    "has_expected": @json.to_json(expected),
    "polygraphy": @json.to_json(polygraphy),
  }
  @fs.write_text(
    "\{staging}/manifest.json",
    index.stringify(indent=2) + "\n",
    create_mode=CreateNew,
  )
  @fs.rename(staging, output, replace=false)
  println(
    "Imported \{cases.length()} ONNX test cases, expected outputs=\{expected}",
  )
  0
}
