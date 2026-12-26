// SPDX-License-Identifier: Apache-2.0

///|
async fn read_model(path : String) -> @onnx.Model {
  @onnx.parse(@fs.read_binary(path))
}

///|
fn show_graph(graph : @onnx.GraphInfo, layers : Bool, attrs : Bool) -> Unit {
  let title = @json.to_json(graph.name).stringify()
  println(
    "graph \{title} ir=\{graph.ir_version} opsets=\{@json.to_json(graph.opsets).stringify()}",
  )
  for (label, items) in [("input", graph.inputs), ("output", graph.outputs)] {
    for item in items {
      println(
        "\{label} \{@json.to_json(item.name).stringify()} \{item.dtype}\{item.shape.map(dims => @json.to_json(dims).stringify()).unwrap_or("?")}",
      )
    }
  }
  println(
    "nodes=\{graph.nodes.length()} initializers=\{graph.initializers.length()} functions=\{graph.functions}",
  )
  if layers {
    for n in graph.nodes {
      let name = @json.to_json(n.name).stringify()
      let op = if n.domain.is_empty() { n.op } else { "\{n.domain}::\{n.op}" }
      println(
        "[\{n.index}] \{name} \{op} \{@json.to_json(n.inputs).stringify()} -> \{@json.to_json(n.outputs).stringify()}",
      )
      if attrs {
        for attr in n.attributes {
          println(
            "  \{@json.to_json(attr.name).stringify()} (\{attr.kind}) = \{attr.value.stringify()}",
          )
        }
      }
    }
  }
}

///|
async fn inspect_graph(argv : ArrayView[String]) -> Int32 {
  let (files, args) = graph_files(argv, writable=false, allow_ignore=true)
  if args.contains("-h") || args.contains("--help") {
    println(model_usage)
    return 0
  }
  let mut json = false
  let mut layers = false
  let mut attrs = false
  let mut weights = false
  let mut list_dds = false
  let mut metadata = None
  let mut visual = None
  let mut file = None
  for i = 0; i < args.length(); i = i + 1 {
    match args[i] {
      "--graph" => {
        layers = true
        attrs = true
      }
      "--json" => json = true
      "--list-unbounded-dds" if !list_dds => list_dds = true
      "--save-visual" if i + 1 < args.length() && visual is None => {
        visual = Some(args[i + 1])
        continue i + 2
      }
      "--save-input-metadata" if i + 1 < args.length() && metadata is None => {
        metadata = Some(args[i + 1])
        continue i + 2
      }
      "--show" => {
        let mut next = i + 1
        while next < args.length() {
          match args[next] {
            "layers" => layers = true
            "attrs" => {
              attrs = true
              layers = true
            }
            "weights" => weights = true
            _ => break
          }
          next += 1
        }
        guard next > i + 1 else {
          raise @mtc.InvalidInput("--show expects layers, attrs or weights")
        }
        continue next
      }
      arg if file is Some(_) || arg.has_prefix("-") =>
        raise @mtc.InvalidInput("invalid ONNX graph argument: \{arg}")
      path => file = Some(path)
    }
  }
  guard file is Some(path) else { raise @mtc.InvalidInput(model_usage) }
  guard !(visual is Some(a) && metadata is Some(b) && a == b) else {
    raise @mtc.InvalidInput(
      "metadata and viewer must have different destinations",
    )
  }
  let model = if files.directory is Some(directory) {
    load_graph(path, directory~)
  } else {
    read_model(path)
  }
  let data = if weights { Some(model.weights()) } else { None }
  let controls = if list_dds {
    Some(model.unbounded_dds_tensors())
  } else {
    None
  }
  if metadata is Some(destination) {
    @fs.write_text(
      destination,
      @json.to_json(model.input_metadata()).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if visual is Some(target) {
    @fs.write_text(target, model.visualize(), create_mode=CreateNew)
  }
  if json {
    let graph = @json.to_json(model.info())
    if data is Some(tensors) && graph is Object(fields) {
      fields["weights"] = @json.to_json(tensors)
    }
    if controls is Some(names) && graph is Object(fields) {
      fields["unbounded_dds"] = @json.to_json(names)
    }
    println(graph.stringify())
  } else {
    show_graph(model.info(), layers, attrs)
    if controls is Some(names) {
      println("unbounded_dds=\{@json.to_json(names).stringify()}")
    }
    if data is Some(tensors) {
      for tensor in tensors {
        println("weight \{@json.to_json(tensor).stringify()}")
      }
    }
  }
  0
}
