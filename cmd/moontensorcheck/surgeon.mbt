// SPDX-License-Identifier: Apache-2.0

///|
let surgeon_usage =
  #|Usage: moontensorcheck surgeon extract MODEL -o NEW [--inputs NAME...] [--outputs NAME...]
  #|       moontensorcheck surgeon insert MODEL -o NEW --op OP --inputs NAME... --outputs NAME...
  #|       moontensorcheck surgeon sanitize MODEL -o NEW [--cleanup] [--toposort]
  #|       moontensorcheck surgeon prune MODEL -o NEW [--exclude-list FILE]
  #|       moontensorcheck surgeon weight-strip MODEL -o NEW [--exclude-list FILE]
  #|       moontensorcheck surgeon weight-reconstruct MODEL -o NEW [--seed N] [--max-bytes N]
  #|  Pruning changes accuracy. Stripped models need synthetic weights for execution.
  #|  Reconstruction creates proxy data. It cannot recover the original values.
  #|  --inputs X:[batch,2]:float32  Override an extracted input contract, or use X:auto:auto
  #|  --outputs Y:auto              Extract and infer a declared output type
  #|  --outputs-by-type OP...       Expose outputs of matching operator types
  #|  --onnx-outputs mark all       Expose intermediate values on the sanitized graph
  #|  --onnx-exclude-outputs N...   Exclude named outputs
  #|  --attrs KEY=VALUE...          Insert string, integer, float or homogeneous list attributes
  #|  --name NAME --domain DOMAIN   Name the inserted node and select an imported domain
  #|  --shape NAME DIMS             Change an input shape, e.g. 1,3,224,224
  #|  --override-input-shapes X:[3,2] ...    Set graph input shapes in sanitize
  #|  --model-input-shapes X:[3,2] ...       Set generated sample shapes in extract
  #|  --shape-inference             Refresh shape metadata with ONNX Runtime (--do-shape-inference)
  #|  --no-onnxruntime-shape-inference  Use Python onnx for static shape inference
  #|  --no-shape-inference          Require declared or explicit cut-point metadata
  #|  --force-fallback-shape-inference   Specialize extract or sanitize to one sample
  #|  Choose generated inputs (--dim, --values, --seed), --load-inputs PATH
  #|  or a trusted --data-loader-script FILE.py[:FUNC]. Dynamic axes become static.
  #|  --trim-inputs                 Drop unused inputs during extraction or cleanup
  #|  --fold-constants              Evaluate pure constant regions in sanitize
  #|  --partitioning basic|recursive  Isolate failures or retry upstream constant producers
  #|  --set-unbounded-dds-upper-bound [NAME:]N...   Clip data-dependent sizes with Min
  #|  --fp-to-fp16                  Convert eligible float32 operators, keep I/O types
  #|  --num-passes N                Limit folding passes (default until stable)
  #|  --no-fold-shapes              Keep Shape operations live
  #|  --no-per-pass-shape-inference Skip refreshing types between folding passes
  #|  --fold-size-threshold N       Maximum bytes per new initializer (K/M/G allowed)
  #|  --verify                      Open the new graph with ONNX Runtime before saving
  #|  --external-data-dir DIR       Resolve model weight files relative to DIR
  #|  --ignore-external-data        Inspect or edit graph structure without reading weight files
  #|  --save-external-data [FILE]   Save large weights separately, as in convert
  #|  --no-save-all-tensors-to-one-file  Write a numbered file for each external weight

///|
priv struct GraphEdit {
  source : String
  target : String
  command : String
  inputs : Array[String]?
  outputs : Array[String]?
  exclude : Array[String]
  types : Array[String]
  shapes : Map[String, ReadOnlyArray[@mtc.Dimension]]
  attrs : Map[String, @onnx.AttributeValue]
  name : String
  op : String
  domain : String
  topological : Bool
  cleanup : Bool
  trim_inputs : Bool
  inference : GraphInference
  fold : FoldOptions?
  bounds : Map[String, Int64]
  half : Bool
  verify : Bool
}

///|
fn list_end(args : ArrayView[String], start : Int32) -> Int32 {
  let mut end = start
  while end < args.length() &&
        !args[end].has_prefix("--") &&
        args[end] != "-o" &&
        args[end] != "-h" {
    end += 1
  }
  end
}

///|
fn parse_bounds(
  items : ArrayView[String],
) -> Map[String, Int64] raise @mtc.InputError {
  let bounds = Map([])
  for item in items {
    let (name, text) = match item.rev_split_once(":") {
      None => ("", item)
      Some((name, text)) if !name.is_blank() =>
        (name.to_owned(), text.to_owned())
      _ => raise @mtc.InvalidInput("expected [NAME:]N for an upper bound")
    }
    guard !bounds.contains(name) else {
      raise @mtc.InvalidInput("duplicate upper bound: \{item}")
    }
    bounds[name] = @string.parse_int64(text) catch {
      _ => raise @mtc.InvalidInput("expected integer upper bound: \{item}")
    }
  }
  bounds
}

///|
fn parse_graph_edit(
  command : String,
  args : ArrayView[String],
) -> GraphEdit raise @mtc.InputError {
  guard command is ("extract" | "insert" | "sanitize") else {
    raise @mtc.InvalidInput("unknown surgeon command: \{command}")
  }
  let mut source = None
  let mut target = None
  let mut inputs = None
  let mut outputs = None
  let mut exclude = None
  let mut types = None
  let mut attrs = None
  let mut bounds = None
  let mut name = None
  let mut op = None
  let mut domain = None
  let mut topological = false
  let mut cleanup = false
  let mut trim_inputs = false
  let mut infer = None
  let mut onnx_inference = false
  let mut fallback = false
  let mut saved = None
  let mut script = None
  let generation = Generation::new()
  let mut verify = false
  let mut fold = false
  let mut partitioning : @onnx.FoldPartitioning? = None
  let mut half = false
  let mut fold_shapes = true
  let mut per_pass = true
  let mut passes = None
  let mut threshold = None
  let shapes = Map([])
  for i = 0; i < args.length(); i = i + 1 {
    let option = args[i]
    if option != "--shape" && option != "--input-shapes" {
      let next = generation.consume(args, i)
      if next != i {
        continue next
      }
    }
    match option {
      "--toposort" => topological = true
      "--cleanup" => cleanup = true
      "--trim-inputs" => trim_inputs = true
      "--verify" => verify = true
      "--fold-constants" => fold = true
      "--partitioning" if partitioning is None && i + 1 < args.length() => {
        partitioning = match args[i + 1] {
          "basic" => Some(Basic)
          "recursive" => Some(Recursive)
          _ =>
            raise @mtc.InvalidInput("--partitioning expects basic or recursive")
        }
        continue i + 2
      }
      "--fp-to-fp16" | "--convert-to-fp16" => half = true
      "--no-fold-shapes" => fold_shapes = false
      "--no-per-pass-shape-inference" => per_pass = false
      "--num-passes" | "--num-const-fold-passes" => {
        let count = integer_option(args, i, passes)
        guard count > 0 else {
          raise @mtc.InvalidInput(
            "expected a positive number of folding passes",
          )
        }
        passes = Some(count)
        continue i + 2
      }
      "--fold-size-threshold" if threshold is None && i + 1 < args.length() => {
        threshold = Some(byte_count(args[i + 1]))
        continue i + 2
      }
      "--shape-inference" | "--do-shape-inference" if infer is None =>
        infer = Some(true)
      "--no-shape-inference" if infer is None => infer = Some(false)
      "--no-onnxruntime-shape-inference" if !onnx_inference =>
        onnx_inference = true
      "--force-fallback-shape-inference" if infer is None => {
        infer = Some(false)
        fallback = true
      }
      "--data-loader-script" => {
        script = Some(input_script_option(args, i, script))
        continue i + 2
      }
      "--load-inputs" | "--load-input-data" if saved is None => {
        let end = list_end(args, i + 1)
        guard end > i + 1 &&
          args[i + 1:end].all(path => !path.has_prefix("-") && !path.is_blank()) else {
          raise @mtc.InvalidInput("expected input paths for \{option}")
        }
        saved = Some(args[i + 1:end].to_owned())
        continue end
      }
      "--model-input-shapes" | "--model-inputs" | "--input-shapes" if command ==
        "extract" => {
        let end = list_end(args, i + 1)
        named_shapes(args[i + 1:end], generation.shapes)
        continue end
      }
      "--override-input-shapes" | "--override-inputs" | "--input-shapes" if command ==
        "sanitize" => {
        let end = list_end(args, i + 1)
        parse_graph_shapes(args[i + 1:end], shapes)
        continue end
      }
      "--shape" if i + 2 < args.length() => {
        let key = args[i + 1]
        guard !shapes.contains(key) else {
          raise @mtc.InvalidInput("duplicate --shape for \{key}")
        }
        shapes[key] = parse_shape_arg(args[i + 2])
        continue i + 3
      }
      "--inputs"
      | "--outputs"
      | "--onnx-outputs"
      | "--outputs-by-type"
      | "--onnx-outputs-by-type"
      | "--exclude-outputs"
      | "--onnx-exclude-outputs"
      | "--set-unbounded-dds-upper-bound"
      | "--attrs" => {
        let end = list_end(args, i + 1)
        let items = args[i + 1:end].to_owned()
        guard !items.is_empty() ||
          (command == "extract" && option == "--inputs") else {
          raise @mtc.InvalidInput("expected values for \{option}")
        }
        match option {
          "--inputs" if inputs is None => inputs = Some(items)
          "--outputs" | "--onnx-outputs" if outputs is None =>
            outputs = Some(items)
          "--outputs-by-type" | "--onnx-outputs-by-type" if types is None =>
            types = Some(items)
          "--exclude-outputs" | "--onnx-exclude-outputs" if exclude is None =>
            exclude = Some(items)
          "--attrs" if attrs is None => attrs = Some(parse_attributes(items))
          "--set-unbounded-dds-upper-bound" if bounds is None =>
            bounds = Some(parse_bounds(items[:]))
          _ => raise @mtc.InvalidInput("duplicate option: \{option}")
        }
        continue end
      }
      "--name" | "--domain" | "--op" | "-o" | "--output" if i + 1 <
        args.length() => {
        let value = args[i + 1]
        guard !value.has_prefix("-") && !value.is_blank() else {
          raise @mtc.InvalidInput("invalid option: \{option}")
        }
        match option {
          "-o" | "--output" if target is None => target = Some(value)
          "--name" if name is None => name = Some(value)
          "--op" if op is None => op = Some(value)
          "--domain" if domain is None => domain = Some(value)
          _ => raise @mtc.InvalidInput("duplicate option: \{option}")
        }
        continue i + 2
      }
      arg if arg.has_prefix("-") || source is Some(_) =>
        raise @mtc.InvalidInput("invalid surgeon argument: \{arg}")
      path => source = Some(path)
    }
  }
  guard source is Some(path) && target is Some(destination) else {
    raise @mtc.InvalidInput(surgeon_usage)
  }
  let sample = shape_sample(command, fallback, generation, saved, script)
  let inference = graph_inference(infer, onnx_inference, sample)
  guard !fold || command == "sanitize" else {
    raise @mtc.InvalidInput("--fold-constants requires surgeon sanitize")
  }
  guard bounds is None || command == "sanitize" else {
    raise @mtc.InvalidInput("setting upper bounds requires surgeon sanitize")
  }
  guard fold ||
    (
      fold_shapes &&
      per_pass &&
      passes is None &&
      threshold is None &&
      partitioning is None
    ) else {
    raise @mtc.InvalidInput("folding options require --fold-constants")
  }
  if command == "insert" {
    guard op is Some(_) &&
      inputs is Some(_) &&
      outputs is Some(_) &&
      exclude is None &&
      types is None &&
      !trim_inputs &&
      !cleanup else {
      raise @mtc.InvalidInput("insert requires --op, --inputs and --outputs")
    }
  } else {
    guard op is None && name is None && attrs is None && domain is None else {
      raise @mtc.InvalidInput("operator options require surgeon insert")
    }
    guard command != "sanitize" || (inputs is None && (!trim_inputs || cleanup)) else {
      raise @mtc.InvalidInput(
        "use surgeon extract to change inputs or --cleanup with --trim-inputs",
      )
    }
  }
  {
    command,
    source: path,
    target: destination,
    inputs,
    outputs,
    exclude: exclude.unwrap_or([]),
    types: types.unwrap_or([]),
    shapes,
    attrs: attrs.unwrap_or(Map([])),
    bounds: bounds.unwrap_or(Map([])),
    name: name.unwrap_or(""),
    op: op.unwrap_or(""),
    domain: domain.unwrap_or(""),
    topological,
    cleanup,
    trim_inputs,
    inference,
    half,
    fold: if fold {
      Some({
        fold_shapes,
        partitioning,
        per_pass: per_pass && !(inference is (Declared | Sampled(_))),
        passes,
        threshold,
      })
    } else {
      None
    },
    verify,
  }
}

///|
fn half_graph(
  graph : @onnx.Model,
  infer~ : Bool = true,
) -> @onnx.Model raise @mtc.InputError {
  let ports = graph_ports(graph)
  let missing = graph
    .layer_outputs()
    .any(k => !ports.contains(k) || ports[k].dtype == "undefined")
  if missing && infer {
    infer_graph(graph).to_fp16()
  } else {
    graph.to_fp16()
  }
}

///|
async fn GraphEdit::select(
  self : GraphEdit,
  graph : @onnx.Model,
) -> @onnx.Model {
  let known = Map([])
  for item in graph.info().inputs {
    known[item.name] = true
  }
  for item in graph.info().initializers {
    known[item.name] = true
  }
  let constants = Map([])
  for item in graph.info().initializers {
    constants[item.name] = true
  }
  for name in graph.layer_outputs() {
    known[name] = true
  }
  let ins = self.inputs.map(items => {
    items.map(x => port_option(x, known, input=true))
  })
  let chosen = if self.command == "extract" &&
    self.types.is_empty() &&
    self.exclude.is_empty() &&
    self.outputs is Some(list) &&
    !(list is ["mark", "all"]) &&
    list.all(s => known.contains(s) || !s.contains_any(chars="*?[")) {
    list
  } else {
    graph.select_outputs(
      names?=self.outputs,
      types=self.types,
      exclude=self.exclude,
    )
  }
  let outs = chosen.map(x => port_option(x, known, input=false))
  let ports = ins.unwrap_or([])[:].to_owned()
  ports.append(outs)
  let declared = graph_ports(graph)
  let needs_types = ports.any(option => {
    !constants.contains(option.name) &&
    !(declared.get(option.name) is Some({ shape: Some(_), .. })) &&
    !(option.shape is Some(_) && option.dtype is Some(_))
  })
  // A user-supplied cut shape or type replaces the producer's contract.
  // Defer inference to the smaller graph if the ports are already typed.
  let infer_after_cut = self.inference is StaticOnnx &&
    ins is Some(items) &&
    items.any(port => port.shape is Some(_) || port.dtype is Some(_))
  let mut model = if self.inference is Sampled(sample) {
    let targets = if self.command == "extract" {
      let wanted = Map([])
      for port in ports {
        wanted[port.name] = true
      }
      Some(graph.layer_outputs().filter(name => wanted.contains(name)))
    } else {
      None
    }
    sample.specialize(graph, targets)
  } else if self.inference is StaticOnnx && (needs_types || !infer_after_cut) {
    infer_static_graph(graph)
  } else if needs_types && self.inference is (Automatic | Refresh) {
    infer_graph(graph)
  } else {
    graph
  }
  let overrides = ports.filter(p => p.shape is Some(_) || p.dtype is Some(_))
  let current = if overrides.is_empty() { declared } else { graph_ports(model) }
  if !overrides.is_empty() {
    model = model.annotate(overrides.map(p => p.spec(current)))
  }
  let outputs = outs.map(p => p.name)
  if self.command == "extract" || self.cleanup {
    let cut = model.extract(
      inputs?=ins.map(items => items.map(p => p.name)),
      outputs~,
      trim_inputs=self.trim_inputs,
    )
    if infer_after_cut {
      let changed_types = []
      for input in cut.info().inputs {
        if !constants.contains(input.name) &&
          !(current.get(input.name) is Some(old) && old.dtype == input.dtype) {
          changed_types.push(input.name)
        }
      }
      infer_static_graph(cut.clear_inferred_shapes(changed_types~))
    } else {
      cut
    }
  } else if self.outputs is Some(_) ||
    !self.exclude.is_empty() ||
    !self.types.is_empty() {
    model.mark_outputs(outputs)
  } else {
    model
  }
}

///|
async fn GraphEdit::apply(
  self : GraphEdit,
  source : @onnx.Model,
) -> @onnx.Model {
  let mut model = if self.topological { source.toposort() } else { source }
  if !self.shapes.is_empty() {
    let specs = []
    for name, shape in self.shapes {
      guard model.info().inputs.search_by(p => p.name == name) is Some(input) else {
        raise @mtc.InvalidInput("unknown graph input: \{name}")
      }
      specs.push(@mtc.spec(name, model.info().inputs[input].dtype, shape[:]))
    }
    model = model.annotate(specs)
    if self.inference is StaticOnnx && self.command != "insert" {
      model = model.clear_inferred_shapes()
    }
  }
  model = if self.command == "insert" {
    model.insert(
      self.op,
      inputs=self.inputs.unwrap(),
      outputs=self.outputs.unwrap(),
      name=self.name,
      domain=self.domain,
      attributes=self.attrs,
      prepare_inference=self.inference is StaticOnnx,
    )
  } else {
    self.select(model)
  }
  if self.command == "insert" && self.inference is StaticOnnx {
    model = infer_static_graph(model)
  } else if self.inference is Refresh ||
    (!self.shapes.is_empty() && self.inference is Automatic) {
    model = infer_graph(model)
  }
  if self.fold is Some(options) {
    model = options.apply(model, static_onnx=self.inference is StaticOnnx)
  }
  if !self.bounds.is_empty() {
    model = model.set_upper_bound(self.bounds)
  }
  if self.half {
    model = half_graph(model, infer=self.inference is (Automatic | Refresh))
  }
  validate_edit(model, verify=self.verify)
  model
}

///|
fn validate_edit(
  model : @onnx.Model,
  verify~ : Bool,
) -> Unit raise @mtc.InputError {
  let report = model.lint()
  for issue in report.lint_entries {
    if issue.level == "exception" {
      raise @mtc.InvalidInput("invalid edited graph: \{issue.message}")
    }
  }
  if verify {
    ignore(
      @onnxrt.inspect(
        Memory(model.serialize()),
        settings=@onnxrt.options(threads=1),
      ),
    )
  }
}

///|
async fn surgeon(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(surgeon_usage)
    return 0
  }
  let (files, rest) = graph_files(
    args[1:],
    allow_ignore=args[0] is ("extract" | "insert" | "sanitize"),
  )
  if args[0] is ("prune" | "weight-strip" | "weight-reconstruct") {
    return edit_weights(args[0], rest, files)
  }
  let options = parse_graph_edit(args[0], rest)
  let output = files.edit_graph(options)
  files.save(options.target, output, verify=options.verify)
  println(
    "saved \{options.target} nodes=\{output.info().nodes.length()} initializers=\{output.info().initializers.length()}",
  )
  0
}
