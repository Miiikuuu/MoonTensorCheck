// SPDX-License-Identifier: Apache-2.0

///|
let model_usage =
  #|Usage: moontensorcheck inspect model MODEL.onnx [--graph] [--json] [--save-input-metadata FILE]
  #|  --graph or --show layers attrs weights  Inspect ONNX directly without a runtime
  #|  --save-visual FILE.html         Save a standalone interactive graph
  #|  --external-data-dir DIR         Load external weights relative to DIR
  #|       moontensorcheck run MODEL.onnx... [--onnxrt] [--name RUNNER]...
  #|       moontensorcheck run MODEL.engine [--optimization-profile N]
  #|  --trt                           Build and run with TensorRT (see convert --convert-to trt --help)
  #|  --onnxrt --trt                  Compare ONNX Runtime and TensorRT on one ONNX model
  #|  --input-shapes NAME:[D,...]...  Set concrete input shapes
  #|  --provider cpu|cuda|tensorrt    ONNX Runtime provider (default cpu)
  #|  Repeat --provider for one model or supply one per model, in order.
  #|  --no-cpu-fallback              Require GPU providers to handle all nodes
  #|  --device N --threads N          GPU device and CPU intra-op thread count
  #|  --optimization LEVEL           disabled, basic, extended or all
  #|  --onnx-outputs NAME...         Select tensor names or wildcard patterns
  #|  --onnx-outputs-by-type OP...   Select intermediate outputs by operator
  #|  --onnx-exclude-outputs N...    Drop outputs by name or pattern
  #|  --fp-to-fp16                  Lower eligible FP32 operators before execution
  #|  --load-inputs FILE_OR_DIR      Replay existing inputs instead of generating them
  #|  --load-outputs FILE_OR_DIR     Add saved results after the active runners
  #|  --warm-up N                    Unrecorded calls using the first input
  #|  --save-inputs FILE --save-outputs FILE   Create new JSON documents
  #|  --polygraphy                    Write NumPy-backed inputs and outputs
  #|  --stream                        Keep all models active and save to directories
  #|Generation accepts the options of data generate. One runner returns outputs.
  #|Multiple runners accept --runs comparison options. Use --validate to check values.

///|
priv struct BackendOptions {
  providers : Array[String]
  mut no_cpu_fallback : Bool
  mut device : Int32?
  mut threads : Int32?
  mut optimization : String?
}

///|
fn BackendOptions::new() -> BackendOptions {
  {
    providers: [],
    no_cpu_fallback: false,
    device: None,
    threads: None,
    optimization: None,
  }
}

///|
fn BackendOptions::consume(
  self : BackendOptions,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  match args[i] {
    "--onnxrt" => return i + 1
    "--provider" if i + 1 < args.length() => self.providers.push(args[i + 1])
    "--no-cpu-fallback" => {
      self.no_cpu_fallback = true
      return i + 1
    }
    "--device" => self.device = Some(integer_option(args, i, self.device))
    "--threads" => self.threads = Some(integer_option(args, i, self.threads))
    "--optimization" if self.optimization is None && i + 1 < args.length() =>
      self.optimization = Some(args[i + 1])
    _ => return i
  }
  i + 2
}

///|
fn BackendOptions::options(
  self : BackendOptions,
  index~ : Int32 = 0,
) -> @onnxrt.Options raise @mtc.InputError {
  let provider = match self.providers {
    [] => "cpu"
    [single] => single
    values => values[index]
  }
  let device = if self.providers.length() > 1 &&
    provider.to_lower() is ("cpu" | "cpuexecutionprovider") {
    0
  } else {
    self.device.unwrap_or(0)
  }
  @onnxrt.options(
    provider~,
    allow_cpu_fallback=!self.no_cpu_fallback,
    device~,
    threads?=self.threads,
    optimization?=self.optimization,
  )
}

///|
async fn inspect_model(args : ArrayView[String]) -> Int32 {
  if args.contains("--graph") ||
    args.contains("--external-data-dir") ||
    args.contains("--load-external-data") ||
    args.contains("--ext") ||
    args.contains("--show") ||
    args.contains("--save-visual") {
    return inspect_graph(args)
  }
  if args.is_empty() || args.contains("--help") || args.contains("-h") {
    println(model_usage)
    return 0
  }
  let backend = BackendOptions::new()
  let mut path = None
  let mut metadata = None
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    let next = backend.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--json" => json = true
      "--save-input-metadata" if i + 1 < args.length() && metadata is None => {
        metadata = Some(args[i + 1])
        continue i + 2
      }
      x if x.has_prefix("-") || path is Some(_) =>
        raise @mtc.InvalidInput(model_usage)
      x => path = Some(x)
    }
  }
  guard path is Some(file) else { raise @mtc.InvalidInput(model_usage) }
  guard backend.providers.length() <= 1 else {
    raise @mtc.InvalidInput("inspect accepts a single --provider")
  }
  let model = @onnxrt.inspect(File(file), settings=backend.options())
  if metadata is Some(target) {
    let inputs = @mtc.metadata(model.inputs[:])
    @fs.write_text(
      target,
      @json.to_json(inputs).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if json {
    println(@json.to_json(model).stringify())
  } else {
    for (label, ports) in [("input", model.inputs), ("output", model.outputs)] {
      for item in ports {
        let name = @json.to_json(item.name).stringify()
        println(
          "\{label} \{name} \{item.dtype}\{@json.to_json(item.shape).stringify()}",
        )
      }
    }
  }
  0
}

///|
priv struct InferenceOptions {
  runners : Array[@base.Runner]
  generation : Generation
  load_inputs : Array[String]
  load_outputs : Array[String]
  save_inputs : String?
  save_outputs : String?
  polygraphy : Bool
  streaming : Bool
  warm_up : Int32
  compare : Options
  mode : RunOptions
}

///|
fn comparison_arity(arg : String) -> Int32 raise @mtc.InputError {
  match arg {
    "--json"
    | "--validate"
    | "--check-inf"
    | "--no-check-nan"
    | "--equal-inf"
    | "--fail-fast"
    | "--check-average"
    | "--indices" => 0
    "--metric"
    | "--threshold"
    | "--top-k"
    | "--axis"
    | "--index-tolerance"
    | "--atol"
    | "--rtol"
    | "--check-error-stat"
    | "--error-quantile"
    | "--save-accuracy-results" => 1
    "--pair"
    | "--threshold-for"
    | "--atol-for"
    | "--rtol-for"
    | "--check-error-stat-for"
    | "--error-quantile-for"
    | "--index-tolerance-for" => 2
    _ => raise @mtc.InvalidInput("unknown or incomplete run option: \{arg}")
  }
}

///|
async fn parse_inference(argv : ArrayView[String]) -> InferenceOptions {
  let (files, raw) = graph_files(argv, writable=false)
  let args = raw[:]
  let models = []
  let mut marked = None
  let mut half = false
  let mut omitted = None
  let mut by_type = None
  let names = []
  let load_inputs = []
  let load_outputs = []
  let mut save_inputs = None
  let mut save_outputs = None
  let mut polygraphy = false
  let mut streaming = false
  let mut warm = None
  let backend = BackendOptions::new()
  let trt = TrtArgs::new()
  let generation = Generation::new()
  let comparison = ["--runs"]
  for i = 0; i < args.length(); i = i + 1 {
    let next = backend.consume(args, i)
    if next != i {
      continue next
    }
    let next = trt.consume(args, i)
    if next != i {
      continue next
    }
    let next = generation.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--fp-to-fp16" | "--convert-to-fp16" => half = true
      "--onnx-outputs" | "--onnx-exclude-outputs" | "--onnx-outputs-by-type" => {
        let end = list_end(args, i + 1)
        let values = args[i + 1:end].to_owned()
        guard !values.is_empty() else {
          raise @mtc.InvalidInput("missing value for \{args[i]}")
        }
        match args[i] {
          "--onnx-outputs" if marked is None => marked = Some(values)
          "--onnx-exclude-outputs" if omitted is None => omitted = Some(values)
          "--onnx-outputs-by-type" if by_type is None => by_type = Some(values)
          _ => raise @mtc.InvalidInput("duplicate option: \{args[i]}")
        }
        continue end
      }
      "--polygraphy" => polygraphy = true
      "--stream" => streaming = true
      "--warm-up" => {
        warm = Some(integer_option(args, i, warm))
        continue i + 2
      }
      "--name"
      | "--load-inputs"
      | "--load-outputs"
      | "--save-inputs"
      | "--save-outputs" if i + 1 < args.length() => {
        let value = args[i + 1]
        guard !value.has_prefix("-") && !value.is_blank() else {
          raise @mtc.InvalidInput("invalid value for \{args[i]}")
        }
        match args[i] {
          "--name" => names.push(value)
          "--load-inputs" => load_inputs.push(value)
          "--load-outputs" => load_outputs.push(value)
          "--save-inputs" if save_inputs is None => save_inputs = Some(value)
          "--save-outputs" if save_outputs is None => save_outputs = Some(value)
          _ => raise @mtc.InvalidInput("duplicate \{args[i]}")
        }
        continue i + 2
      }
      arg if arg.has_prefix("-") => {
        let count = comparison_arity(arg)
        guard i + count < args.length() else {
          raise @mtc.InvalidInput("missing arguments for \{arg}")
        }
        for j in 0..<=count {
          comparison.push(args[i + j])
        }
        continue i + count + 1
      }
      path => models.push(path)
    }
  }
  let direct = trt.flags.contains("--trt")
  let both = direct &&
    (args.contains("--onnxrt") || !backend.providers.is_empty())
  guard !both || (models.length() == 1 && !engine_path(models[0])) else {
    raise @mtc.InvalidInput("use one ONNX model with --onnxrt --trt")
  }
  guard !(backend.providers.length() > 1 && models.any(engine_path)) else {
    raise @mtc.InvalidInput(
      "multiple ONNX Runtime providers require ONNX input",
    )
  }
  if backend.providers.length() > 1 && models.length() == 1 {
    for _ in 1..<backend.providers.length() {
      models.push(models[0])
    }
  }
  guard backend.providers.length() <= 1 ||
    backend.providers.length() == models.length() else {
    raise @mtc.InvalidInput(
      "provide one --provider for all models, one per model, or several for one model",
    )
  }
  let ort_count = models.length()
  if both {
    models.push(models[0])
  }
  let native = models.mapi((i, path) => {
    engine_path(path) || (direct && (!both || i >= ort_count))
  })
  let builds = models.mapi((i, path) => native[i] && !engine_path(path))
  guard trt.is_empty() || native.any(x => x) else {
    raise @mtc.InvalidInput(
      "TensorRT options require --trt or a serialized engine",
    )
  }
  guard !trt.has_builder_args() || builds.any(x => x) else {
    raise @mtc.InvalidInput("builder options require an ONNX model and --trt")
  }
  guard !native.iter().all(x => x) ||
    (
      backend.providers.is_empty() &&
      backend.threads is None &&
      backend.optimization is None &&
      !backend.no_cpu_fallback &&
      !args.contains("--onnxrt")
    ) else {
    raise @mtc.InvalidInput("ONNX Runtime options need an ONNX runner")
  }
  guard !(trt.values.contains("--save-engine") ||
    trt.values.contains("--save-timing-cache") ||
    trt.values.contains("--calibration-cache") ||
    trt.values.contains("--save-tactics")) ||
    builds.iter().filter(x => x).count() == 1 else {
    raise @mtc.InvalidInput(
      "saving TensorRT artifacts requires a single builder",
    )
  }
  guard !models.is_empty() &&
    (names.is_empty() || names.length() == models.length()) else {
    raise @mtc.InvalidInput(
      "provide one model path per runner and optionally one --name per path",
    )
  }
  guard load_inputs.is_empty() || generation.is_empty() else {
    raise @mtc.InvalidInput(
      "--load-inputs cannot be combined with input generation",
    )
  }
  let warm_up = warm.unwrap_or(0)
  guard warm_up >= 0 && !(streaming && warm_up > 0) else {
    raise @mtc.InvalidInput(
      "warm-up must be non-negative and is unavailable while streaming",
    )
  }
  guard !polygraphy || save_inputs is Some(_) || save_outputs is Some(_) else {
    raise @mtc.InvalidInput(
      "--polygraphy requires --save-inputs or --save-outputs",
    )
  }
  let explicit = comparison.any(arg => arg != "--runs" && arg != "--json")
  comparison.push(models[0])
  guard parse_args(comparison) is Some(compare) && compare.runs is Some(mode) else {
    raise @mtc.InvalidInput(model_usage)
  }
  guard !(models.length() == 1 &&
    load_outputs.is_empty() &&
    explicit &&
    !mode.validate) else {
    raise @mtc.InvalidInput(
      "accuracy comparison requires two runners or --load-outputs",
    )
  }
  let destinations = Map([])
  for
    option in [
      save_inputs,
      save_outputs,
      mode.save_accuracy,
      trt.values.get("--save-engine"),
      trt.values.get("--save-timing-cache"),
      trt.values.get("--calibration-cache"),
      trt.values.get("--save-tactics"),
    ] {
    if option is Some(path) {
      let resolved = @path.Path(path).resolve().to_string()
      guard !destinations.contains(resolved) else {
        raise @mtc.InvalidInput("duplicate output destination: \{path}")
      }
      destinations[resolved] = true
    }
  }
  let prepared = Map([])
  if marked is Some(_) ||
    half ||
    omitted is Some(_) ||
    by_type is Some(_) ||
    files.directory is Some(_) {
    guard models.any(path => !engine_path(path)) else {
      raise @mtc.InvalidInput("ONNX graph options require an ONNX model")
    }
    for path in models {
      if engine_path(path) || prepared.contains(path) {
        continue
      }
      let source = load_graph(path, directory?=files.directory)
      let graph = if half { half_graph(source) } else { source }
      if marked is None && omitted is None && by_type is None {
        prepared[path] = graph.serialize()
        continue
      }
      let keys = graph.select_outputs(
        names?=marked,
        types?=by_type,
        exclude?=omitted,
      )
      prepared[path] = graph.mark_outputs(keys, allow_untyped=true).serialize()
    }
  }
  let runners = []
  for i, path in models {
    let prefix = if native[i] { "trt" } else { "onnxrt" }
    let name = if names.is_empty() { "\{prefix}-\{i}" } else { names[i] }
    if native[i] {
      let settings = trt.settings(backend.device)
      let source : @trt.Source = match prepared.get(path) {
        None => File(path)
        Some(bytes) => Memory(bytes)
      }
      let engine = if builds[i] {
        let result = trt.build_engine(
          source,
          settings,
          generation,
          trt.values.get("--save-engine"),
          inputs=load_inputs,
        )
        @trt.Source::Memory(result.engine)
      } else {
        source
      }
      runners.push(@trt.runner(engine, name~, settings~))
    } else {
      let model : @onnxrt.Model = match prepared.get(path) {
        None => File(path)
        Some(bytes) => Memory(bytes)
      }
      runners.push(
        @onnxrt.runner(model, name~, settings=backend.options(index=i)),
      )
    }
  }
  {
    runners,
    generation,
    load_inputs,
    load_outputs,
    save_inputs,
    save_outputs,
    polygraphy,
    streaming,
    warm_up,
    compare,
    mode,
  }
}
