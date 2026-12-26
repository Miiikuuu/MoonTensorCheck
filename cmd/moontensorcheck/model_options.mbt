// SPDX-License-Identifier: Apache-2.0

///|
let model_usage =
  #|Usage: moontensorcheck inspect model MODEL.onnx [--graph] [--json] [--save-input-metadata FILE]
  #|  --graph or --show layers attrs weights  Inspect ONNX directly without a runtime
  #|  --list-unbounded-dds            List unbounded controls of data-dependent sizes
  #|  --save-visual FILE.html         Save a standalone interactive graph
  #|  --external-data-dir DIR         Load external weights relative to DIR
  #|       moontensorcheck run MODEL.onnx... [--onnxrt] [--name RUNNER]...
  #|       moontensorcheck run MODEL.engine [--optimization-profile N]
  #|       moontensorcheck run --load-outputs REFERENCE CANDIDATE... [comparison options]
  #|  --trt                           Build and run with TensorRT (see convert --convert-to trt --help)
  #|  --mark-debug NAME...           Add intermediate outputs in TensorRT builds
  #|  --debug-tensor-limit SIZE      Per-iteration TensorRT debug bytes, 8M by default
  #|  --allocation-strategy MODE      TensorRT activations: static, profile or runtime
  #|  --weight-streaming              Build with --strongly-typed for streamed weights
  #|  --preview-features [NAME...]    TensorRT builder previews
  #|  --weight-streaming-budget SIZE  GPU weights: -2 off, -1 auto, bytes or 0..100%
  #|  --rtx                           TensorRT-RTX (see convert --convert-to rtx --help)
  #|  --onnxrt --trt                  Compare ONNX Runtime and TensorRT on one ONNX model
  #|  --pluginref                     Run CPU reference operators alone or alongside other backends
  #|  --pyt FILE                      Trusted .py factory, .pt2 export or TorchScript file
  #|  --pyt-loader NAME               Default load_model() in the trusted .py file
  #|  --pyt-input-metadata FILE       JSON signature, required for serialized models
  #|  --pyt-outputs NAME...           Output names, required for serialized models
  #|  --pyt-device cpu|cuda|cuda:N    PyTorch device, default cpu
  #|  --tf PATH                       Trusted GraphDef, Keras, SavedModel or checkpoint
  #|  --tf-format frozen|keras|saved-model|checkpoint   --tf-signature NAME --ckpt NAME
  #|  --tf-inputs [NAME=]PORT...      Input bindings, e.g. x=x:0
  #|  --tf-outputs [NAME=]PORT...     Choose output bindings or '*' for all layers
  #|  --tf-device cpu|cuda|cuda:N     --tf-threads N --gpu-memory-fraction V --allow-growth
  #|  --xla --freeze-graph --save-pb FILE --save-tensorboard DIR --save-timeline DIR
  #|  --worker-timeout-ms N           Per activation and inference, default 120000
  #|  --input-shapes NAME:[D,...]...  Set concrete input shapes
  #|  --provider cpu|cuda|tensorrt    ONNX Runtime provider (default cpu)
  #|  Repeat --provider for one model or supply one per model, in order.
  #|  --no-cpu-fallback              Require GPU providers to handle all nodes
  #|  --device N --threads N          GPU device and CPU intra-op thread count
  #|  --optimization LEVEL           disabled, basic, extended or all
  #|  --onnx-outputs NAME...         Select tensor names or wildcard patterns
  #|  --trt-outputs NAME...          Select outputs on a parsed TensorRT network
  #|  --trt-outputs-by-type TYPE...  Select by TensorRT layer type
  #|  --trt-exclude-outputs NAME...  Exclude TensorRT output names or patterns
  #|  --tensor-datatypes NAME:TYPE... --all-tensor-datatypes TYPE
  #|  --tensor-formats NAME:[FMT,...]... --all-tensor-formats FMT...
  #|  --onnx-outputs-by-type OP...   Select intermediate outputs by operator
  #|  --onnx-exclude-outputs N...    Drop outputs by name or pattern
  #|  --set-unbounded-dds-upper-bound [NAME:]N...   Clip ONNX size controls in memory
  #|  --fp-to-fp16                  Lower eligible FP32 operators before execution
  #|  --load-inputs PATH...          Replay feed files and directories in order
  #|  --load-outputs PATH...         Compare saved results side by side, optionally after live runners
  #|  --load-results PATH...         Alias for --load-outputs. Place model paths first.
  #|  --load-input-data, --save-input-data, --save-results are accepted aliases.
  #|  --warm-up N                    Unrecorded calls using the first input
  #|  --save-inputs PATH --save-outputs PATH   New .json file or extensionless directory
  #|  --save-input-blob [DIR]         Write <iteration>/<name>.bin, default current directory
  #|  --polygraphy                    Write NumPy-backed inputs and outputs
  #|  --sequential-runners            Run each model on cached feeds in turn (default)
  #|  --stream                        Keep all models active and save to directories
  #|  --metric lpips --lpips-model FILE   Compare image outputs on CPU
  #|Generation accepts the options of data generate. One runner returns outputs.
  #|  --postprocess [NAME:]top-K[,axis=N]...   Rank outputs after saving raw model values
  #|  --compare NAME...   Apply multiple criteria to the same outputs, e.g. simple distance_metrics
  #|  --validate                      Check for NaN, add --check-inf to require finite values
  #|  --validate --compare NAME...    Require finite values and accuracy on the same samples
  #|Multiple runners accept --runs comparison options.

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
  if (args.contains("--pyt") || args.contains("--tf")) &&
    !args.contains("--help") &&
    !args.contains("-h") {
    return inspect_framework(args)
  }
  if args.contains("--graph") ||
    args.contains("--list-unbounded-dds") ||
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
  capture : RunCapture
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
    | "--no-shape-check"
    | "--fail-fast"
    | "--check-average"
    | "--indices" => 0
    "--metric"
    | "--match-outputs"
    | "--lpips-model"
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
    | "--match-output"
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
// Saved inputs extend the sample sequence. Saved outputs add runners.
// Also accept a trailing model path after the first file.
fn saved_paths(
  args : ArrayView[String],
  i : Int32,
  destinations : Array[String],
) -> Int32 raise @mtc.InputError {
  let end = list_end(args, i + 1)
  guard end > i + 1 else {
    raise @mtc.InvalidInput("\{args[i]} expects at least one path")
  }
  for j in (i + 1)..<end {
    let path = args[j]
    guard !path.is_blank() && !path.has_prefix("-") else {
      raise @mtc.InvalidInput("invalid path for \{args[i]}")
    }
    if j > i + 1 && (path.to_lower().has_suffix(".onnx") || engine_path(path)) {
      return j
    }
    destinations.push(path)
  }
  end
}

///|
async fn parse_inference(argv : ArrayView[String]) -> InferenceOptions {
  let (files, raw) = graph_files(argv, writable=false)
  let args = raw[:]
  let paths = []
  let mut pluginref = false
  let frameworks = FrameworkArgs::new()
  let mut marked = None
  let mut bounds = None
  let mut half = false
  let mut omitted = None
  let mut by_type = None
  let names = []
  let load_inputs = []
  let load_outputs = []
  let mut save_inputs = None
  let mut save_outputs = None
  let mut save_blobs = None
  let mut polygraphy = false
  let mut streaming = false
  let mut sequential = false
  let mut warm = None
  let backend = BackendOptions::new()
  let trt = TrtArgs::new()
  let rtx = RtxArgs::new()
  let generation = Generation::new()
  let comparison = ["--runs"]
  let mut explicit = false
  for i = 0; i < args.length(); i = i + 1 {
    let next = frameworks.consume(args, i)
    if next != i {
      continue next
    }
    let next = backend.consume(args, i)
    if next != i {
      continue next
    }
    let next = rtx.consume(args, i)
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
      "--onnx-outputs"
      | "--onnx-exclude-outputs"
      | "--onnx-outputs-by-type"
      | "--set-unbounded-dds-upper-bound" => {
        let end = list_end(args, i + 1)
        let values = args[i + 1:end].to_owned()
        guard !values.is_empty() else {
          raise @mtc.InvalidInput("missing value for \{args[i]}")
        }
        match args[i] {
          "--onnx-outputs" if marked is None => marked = Some(values)
          "--set-unbounded-dds-upper-bound" if bounds is None =>
            bounds = Some(parse_bounds(values[:]))
          "--onnx-exclude-outputs" if omitted is None => omitted = Some(values)
          "--onnx-outputs-by-type" if by_type is None => by_type = Some(values)
          _ => raise @mtc.InvalidInput("duplicate option: \{args[i]}")
        }
        continue end
      }
      "--pluginref" if !pluginref => pluginref = true
      "--polygraphy" => polygraphy = true
      "--stream" => streaming = true
      "--sequential-runners" => sequential = true
      "--warm-up" => {
        warm = Some(integer_option(args, i, warm))
        continue i + 2
      }
      "--load-outputs" | "--load-results" =>
        continue saved_paths(args, i, load_outputs)
      "--load-inputs" | "--load-input-data" =>
        continue saved_paths(args, i, load_inputs)
      "--save-input-blob" => {
        guard save_blobs is None else {
          raise @mtc.InvalidInput("duplicate --save-input-blob")
        }
        if i + 1 < args.length() && !args[i + 1].has_prefix("-") {
          guard !args[i + 1].is_blank() else {
            raise @mtc.InvalidInput("empty --save-input-blob directory")
          }
          save_blobs = Some(args[i + 1])
          continue i + 2
        }
        save_blobs = Some(".")
      }
      "--name"
      | "--save-inputs"
      | "--save-input-data"
      | "--save-results"
      | "--save-outputs" if i + 1 < args.length() => {
        let value = args[i + 1]
        guard !value.has_prefix("-") && !value.is_blank() else {
          raise @mtc.InvalidInput("invalid value for \{args[i]}")
        }
        match args[i] {
          "--name" => names.push(value)
          "--save-inputs" | "--save-input-data" if save_inputs is None =>
            save_inputs = Some(value)
          "--save-outputs" | "--save-results" if save_outputs is None =>
            save_outputs = Some(value)
          _ => raise @mtc.InvalidInput("duplicate \{args[i]}")
        }
        continue i + 2
      }
      arg if arg.has_prefix("-") => {
        let end = comparison_group_end(args, i)
        if end != i {
          if !is_postprocess(arg) {
            explicit = true
          }
          for j in i..<end {
            comparison.push(args[j])
          }
          continue end
        }
        if arg != "--json" {
          explicit = true
        }
        let count = comparison_arity(arg)
        guard i + count < args.length() else {
          raise @mtc.InvalidInput("missing arguments for \{arg}")
        }
        for j in 0..<=count {
          comparison.push(args[i + j])
        }
        continue i + count + 1
      }
      path => paths.push(path)
    }
  }
  let selected = backend.plan(
    paths,
    trt,
    rtx,
    onnxrt=args.contains("--onnxrt"),
    pluginref~,
  )
  guard !pluginref || !paths.is_empty() else {
    raise @mtc.InvalidInput("--pluginref requires an ONNX model")
  }
  frameworks.append(selected)
  let models = selected.map(s => s.path)
  guard (!models.is_empty() || !load_outputs.is_empty()) &&
    (names.is_empty() || names.length() == models.length()) else {
    raise @mtc.InvalidInput(
      "provide one model path per runner and optionally one --name per path",
    )
  }
  if models.is_empty() {
    guard load_inputs.is_empty() &&
      generation.is_empty() &&
      warm is None &&
      save_inputs is None &&
      save_outputs is None &&
      save_blobs is None &&
      !polygraphy else {
      raise @mtc.InvalidInput(
        "input, warm-up and raw save options require a live runner",
      )
    }
  }
  guard load_inputs.is_empty() || generation.is_empty() else {
    raise @mtc.InvalidInput(
      "--load-inputs cannot be combined with input generation",
    )
  }
  let warm_up = warm.unwrap_or(0)
  guard !(streaming && sequential) else {
    raise @mtc.InvalidInput("choose either --stream or --sequential-runners")
  }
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
  // Keep the placeholder path outside trailing variable-length compare options.
  comparison.insert(
    1,
    if models.is_empty() {
      load_outputs[0]
    } else {
      models[0]
    },
  )
  guard parse_args(comparison) is Some(compare) && compare.runs is Some(mode) else {
    raise @mtc.InvalidInput(model_usage)
  }
  guard !(models.length() == 1 &&
    load_outputs.is_empty() &&
    explicit &&
    !(mode.checks is ValidateOnly)) else {
    raise @mtc.InvalidInput(
      "accuracy comparison requires two runners or --load-outputs",
    )
  }
  let capture = RunCapture::{
    inputs: save_inputs,
    outputs: save_outputs,
    blobs: save_blobs,
    polygraphy,
  }
  capture.check_paths(
    load_inputs,
    load_outputs,
    [
      mode.save_accuracy,
      trt.values.get("--save-engine"),
      rtx.values.get("--save-runtime-cache"),
      trt.values.get("--save-timing-cache"),
      trt.values.get("--calibration-cache"),
      trt.values.get("--save-tactics"),
    ],
    streaming,
  )
  // In a mixed run each parser has its own output namespace. An ONNX
  // intermediate may have no declared type until ORT infers it. Keep
  // those extra ports out of the graph parsed by TensorRT, while still
  // applying shared transformations (external data, bounds and FP16).
  let other_runner = selected.any(s => s.kind is (Ort | PluginRef))
  let tracing = !trt.mark_debug.is_empty() ||
    trt.flags.contains("--mark-unfused-tensors-as-debug-tensors")
  let separate_outputs = (
      !trt.output_options.is_empty() || (tracing && other_runner)
    ) &&
    (marked is Some(_) || omitted is Some(_) || by_type is Some(_))
  guard !separate_outputs || other_runner else {
    raise @mtc.InvalidInput(
      "combining ONNX and TensorRT output selectors requires an ONNX runner",
    )
  }
  let prepared = Map([])
  let trt_graphs = if separate_outputs { Map([]) } else { prepared }
  if marked is Some(_) ||
    bounds is Some(_) ||
    half ||
    omitted is Some(_) ||
    by_type is Some(_) ||
    files.directory is Some(_) {
    guard !selected.any(s => s.kind is Rtx && !engine_path(s.path)) else {
      raise @mtc.InvalidInput(
        "save ONNX edits to a file before building a TensorRT-RTX engine",
      )
    }
    guard paths.any(path => !engine_path(path)) else {
      raise @mtc.InvalidInput("ONNX graph options require an ONNX model")
    }
    for path in paths {
      if engine_path(path) || prepared.contains(path) {
        continue
      }
      let source = load_graph(path, directory?=files.directory)
      let model = if bounds is Some(limits) {
        source.set_upper_bound(limits)
      } else {
        source
      }
      let graph = if half { half_graph(model) } else { model }
      if separate_outputs &&
        (bounds is Some(_) || half || files.directory is Some(_)) &&
        selected.any(s => s.path == path && s.kind is Trt) {
        trt_graphs[path] = graph.serialize()
      }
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
    let kind = selected[i].kind
    let prefix = kind.prefix()
    let name = if names.is_empty() { "\{prefix}-\{i}" } else { names[i] }
    if kind is Pyt {
      runners.push(@pyt.runner(frameworks.torch(path), name~))
    } else if kind is Tf {
      runners.push(@tf.runner(frameworks.tensorflow(path), name~))
    } else if kind is PluginRef {
      let model = match prepared.get(path) {
        Some(bytes) => @onnx.parse(bytes)
        None => load_graph(path, directory?=files.directory)
      }
      runners.push(@pluginref.runner(model, name~))
    } else if kind is Rtx {
      runners.push(
        rtx.runner(path, name, trt, backend.device, generation.shapes),
      )
    } else if kind is Trt {
      let settings = trt.settings(backend.device)
      let source : @trt.Source = match trt_graphs.get(path) {
        None => File(path)
        Some(bytes) => Memory(bytes)
      }
      let engine = if !engine_path(path) {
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
    capture,
    streaming,
    warm_up,
    compare,
    mode,
  }
}
