// SPDX-License-Identifier: Apache-2.0

///|
priv struct GraphFiles {
  directory : String?
  external : String?
  threshold : Int32?
}

///|
// Parse common ONNX file options once. A static inspection only reads
// external data when the caller supplies a directory explicitly.
fn graph_files(
  args : ArrayView[String],
  writable~ : Bool = true,
) -> (GraphFiles, Array[String]) raise @mtc.InputError {
  let mut directory = None
  let mut external = None
  let mut threshold = None
  let rest = []
  for i = 0; i < args.length(); i = i + 1 {
    let flag = args[i]
    match flag {
      "--external-data-dir"
      | "--load-external-data"
      | "--ext"
      | "--external-data-size-threshold" => {
        guard i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() else {
          raise @mtc.InvalidInput("missing value for \{flag}")
        }
        let value = args[i + 1]
        if flag != "--external-data-size-threshold" && directory is None {
          directory = Some(value)
        } else if flag == "--external-data-size-threshold" &&
          writable &&
          threshold is None {
          threshold = Some(byte_count(value))
        } else {
          raise @mtc.InvalidInput("unexpected or duplicate \{flag}")
        }
        continue i + 2
      }
      "--save-external-data" | "--external-data-path" => {
        guard external is None && writable else {
          raise @mtc.InvalidInput("unexpected or duplicate \{flag}")
        }
        if i + 1 < args.length() && !args[i + 1].has_prefix("-") {
          let value = args[i + 1]
          guard !value.is_blank() &&
            !value.contains_any(chars="/\\:\u0000") &&
            value != "." &&
            value != ".." else {
            raise @mtc.InvalidInput(
              "expected a relative external data filename",
            )
          }
          external = Some(value)
          continue i + 2
        }
        external = Some("")
      }
      _ => rest.push(flag)
    }
  }
  guard threshold is None || external is Some(_) else {
    raise @mtc.InvalidInput(
      "--external-data-size-threshold requires --save-external-data",
    )
  }
  ({ directory, external, threshold, }, rest)
}

///|
async fn open_weight_file(directory : String, location : String) -> @fs.File {
  let mut path = @path.Path(directory)
  for part in location.split("/") {
    path = path / @path.Path(part.to_owned())
    if @fs.kind(path.to_string(), follow_symlink=false) is SymLink {
      raise @mtc.InvalidInput("symlink in external data location: \{location}")
    }
  }
  let file = path.to_string()
  guard @fs.kind(file) is Regular else {
    raise @mtc.InvalidInput("\{location}: expected regular external data file")
  }
  @fs.open(file, mode=ReadOnly)
}

///|
async fn load_graph(path : String, directory? : String) -> @onnx.Model {
  let bytes = @fs.read_binary(path)
  let model = @onnx.parse(bytes)
  let references = model.external_data()
  if references.is_empty() {
    return model
  }
  let root = directory.unwrap_or_else(() => {
    @path.Path(path).dirname().to_string()
  })
  let base = @fs.realpath(root)
  let inputs = []
  let mut remaining = @int.MAX_VALUE - bytes.length()
  let mut cursor = 0
  while cursor < references.length() {
    let location = references[cursor].location
    let file = open_weight_file(base, location)
    defer file.close()
    let size = file.size()
    while cursor < references.length() &&
          references[cursor].location == location {
      let item = references[cursor]
      guard item.offset <= size && item.length.to_int64() <= size - item.offset else {
        raise @mtc.InvalidInput(
          "\{item.name}: external data slice exceeds file size",
        )
      }
      guard item.length <= remaining else {
        raise @mtc.InvalidInput("embedded ONNX graph exceeds byte limit")
      }
      remaining -= item.length
      inputs.push(file.at(item.offset).read_exactly(item.length))
      cursor += 1
    }
  }
  model.embed_external(inputs)
}

///|
// Create both outputs exclusively. Remove only files this call created if
// opening the second destination or writing either payload fails.
async fn GraphFiles::save(
  self : GraphFiles,
  path : String,
  model : @onnx.Model,
  verify~ : Bool = false,
  created? : Array[String],
) -> Unit {
  let mut data_path = None
  let mut parts : ReadOnlyArray[BytesView] = []
  let output = if self.external is Some(file) {
    let target = @path.Path(path)
    let name = if file.is_empty() {
      target.basename().to_owned() + ".data"
    } else {
      file
    }
    guard name != target.basename().to_owned() else {
      raise @mtc.InvalidInput(
        "model and external data require different filenames",
      )
    }
    let split = model.externalize(name, size_threshold?=self.threshold)
    parts = split.parts
    if !parts.is_empty() {
      data_path = Some((target.dirname() / @path.Path(name)).to_string())
    }
    split.model.serialize()
  } else {
    model.serialize()
  }
  let dest = @fs.open(path, mode=WriteOnly, create_mode=CreateNew)
  errdefer @fs.remove(path, allow_missing=true)
  defer dest.close()
  if data_path is Some(file) {
    let weights = @fs.open(file, mode=WriteOnly, create_mode=CreateNew)
    errdefer @fs.remove(file, allow_missing=true)
    defer weights.close()
    for bytes in parts {
      weights.write(bytes)
    }
    dest.write(output)
    if verify {
      ignore(@onnxrt.inspect(File(path), settings=@onnxrt.options(threads=1)))
    }
  } else {
    dest.write(output)
  }
  if created is Some(paths) {
    paths.push(path)
    if data_path is Some(file) {
      paths.push(file)
    }
  }
}

///|
async fn convert_graph(
  args : ArrayView[String],
  tf_source? : TfExportArgs,
) -> Int32 {
  let rest = []
  let mut format = None
  for i = 0; i < args.length(); i = i + 1 {
    match args[i] {
      "--convert-to" if format is None && i + 1 < args.length() => {
        format = Some(args[i + 1])
        continue i + 2
      }
      _ => rest.push(args[i])
    }
  }
  guard format is None || format == Some("onnx") else {
    raise @mtc.InvalidInput("expected --convert-to onnx")
  }
  if rest.length() >= 2 && !rest[0].has_prefix("-") && !rest[1].has_prefix("-") {
    rest.insert(1, "-o")
  }
  let (files, options) = graph_files(rest)
  let edit = parse_graph_edit("sanitize", options)
  guard edit.target.to_lower().has_suffix(".onnx") || format == Some("onnx") else {
    raise @mtc.InvalidInput("expected a .onnx output or --convert-to onnx")
  }
  let graph = if tf_source is Some(source) {
    source.export_model(edit.source, edit.target, directory?=files.directory)
  } else {
    load_graph(edit.source, directory?=files.directory)
  }
  let result = edit.apply(graph)
  files.save(edit.target, result, verify=edit.verify)
  if tf_source is Some(source) && source.json {
    let report : Json = {
      "path": @json.to_json(edit.target),
      "opset": @json.to_json(source.opset),
      "optimize": @json.to_json(source.optimize),
      "inputs": @json.to_json(result.info().inputs),
      "outputs": @json.to_json(result.info().outputs),
      "nodes": @json.to_json(result.info().nodes.length()),
    }
    println(report.stringify())
  } else {
    println("saved \{edit.target}")
  }
  0
}
