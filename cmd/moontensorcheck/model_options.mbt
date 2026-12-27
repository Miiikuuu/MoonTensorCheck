// SPDX-License-Identifier: Apache-2.0

///|
let model_usage =
  #|Usage: moontensorcheck inspect model MODEL.onnx [--graph] [--json] [--save-input-metadata FILE]
  #|       moontensorcheck inspect model MODEL.onnx --display-as trt [--show layers]
  #|       Use --trt or --convert-to trt for the same model inspection.
  #|       moontensorcheck inspect model MODEL.om --atc [--soc-version SOC | --npu-id N [--chip-id N]] [--json]
  #|  --atc                          Read the OM build target without loading AscendCL
  #|  --graph or --show layers attrs weights  Inspect ONNX directly without a runtime
  #|  --list-unbounded-dds            List unbounded controls of data-dependent sizes
  #|  --save-visual FILE.html         Save a standalone interactive graph
  #|  --external-data-dir DIR         Load external weights relative to DIR
  #|  --ignore-external-data          Inspect the ONNX graph without opening weight files
  #|       moontensorcheck run MODEL.onnx... [--onnxrt] [--name RUNNER]...
  #|       moontensorcheck run [MODEL.onnx] MODEL.om [--device N]
  #|  --ascend-raw-names              Keep ATC node:slot: prefixes on OM outputs
  #|       moontensorcheck run MODEL.engine [--optimization-profile N]
  #|       moontensorcheck run --load-outputs REFERENCE CANDIDATE... [comparison options]
  #|  --gen-script FILE.py | -        Generate a Python replay script and exit (--gen)
  #|                                 Set MTC_CLI at replay time or put moontensorcheck on PATH
  #|  --trt                           Build and run with TensorRT (see convert --convert-to trt --help)
  #|  --mark-debug NAME...           Add intermediate outputs in TensorRT builds
  #|  --debug-tensor-limit SIZE      Per-iteration TensorRT debug bytes, 8M by default
  #|  --allocation-strategy MODE      TensorRT activations: static, profile or runtime
  #|  --weight-streaming              Build with --strongly-typed for streamed weights
  #|  --preview-features [NAME...]    TensorRT builder previews
  #|  --max-aux-streams N --tactic-sources [NAME...]   TensorRT build controls
  #|  --tiling-optimization-level LEVEL --hardware-compatibility-level LEVEL
  #|  --direct-io --fp8 --exclude-lean-runtime --disable-compilation-cache
  #|  --error-on-timing-cache-miss   Reject new timings when building with a cache
  #|  --onnx-flags NAME... --plugin-instancenorm    TensorRT ONNX parser controls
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
  #|  --provider cpu|cuda|tensorrt|cann|azure  ONNX Runtime provider (default cpu)
  #|  Repeat --provider for one model or supply one per model, in order.
  #|  --providers EP...              Provider priority in each session (--execution-providers)
  #|  --no-cpu-fallback              Require non-CPU providers to handle all nodes
  #|  --device N --threads N          Logical GPU/NPU device and CPU intra-op thread count
  #|  --devices ID...                 One device per live runner in order. Use 0 for CPU.
  #|  --optimization LEVEL           disabled, basic, extended or all
  #|  --graph-optimization-level LEVEL  Use ONNX Runtime enum names
  #|    ORT_DISABLE_ALL, ORT_ENABLE_BASIC, ORT_ENABLE_EXTENDED, ORT_ENABLE_ALL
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
  #|  --data-loader-script FILE.py[:FUNC]  Use a trusted Python input factory (default load_data)
  #|  --iters N --val-range [NAME:][LOW,HIGH]...   Generate inputs
  #|  --data-loader-backend-module numpy|torch    CPU sampling (torch floats in [0,1))
  #|  --load-outputs PATH...         Compare saved results side by side, optionally after live runners
  #|  --load-results PATH...         Alias for --load-outputs. Place model paths first.
  #|  --load-input-data, --save-input-data, --save-results are accepted aliases.
  #|  --warm-up N                    Unrecorded calls using the first input
  #|  --save-inputs PATH --save-outputs PATH   New .json file or extensionless directory
  #|  --save-input-blob [DIR]         Write <iteration>/<name>.bin, default current directory
  #|  --polygraphy                    Write NumPy-backed inputs and outputs
  #|  --sequential-runners            Run each model on cached feeds in turn (default)
  #|  --use-subprocess                Run one live runner per process, using temporary storage
  #|  --subprocess-timeout SECONDS    Limit the lifetime of each isolated runner
  #|  --stream                        Keep all models active and save to directories
  #|  --metric lpips --lpips-model FILE   Compare image outputs on CPU
  #|Generation accepts the options of data generate. One runner returns outputs.
  #|  --postprocess [NAME:]top-K[,axis=N]...   Rank outputs after saving raw model values
  #|  --postprocess-func-script FILE.py[:FUNC]  Trusted postprocess_outputs(row)
  #|  --compare-func-script FILE.py[:FUNC]      Trusted compare_outputs(left, right)
  #|    Requires Python and NumPy. Each script overrides its built-in counterpart.
  #|  --compare NAME...   Apply multiple criteria to the same outputs, e.g. simple distance_metrics
  #|  --save-heatmaps DIR             Save error maps for the simple comparison
  #|  --save-error-metrics-plot DIR   Plot errors against reference magnitude
  #|  --validate                      Check for NaN, add --check-inf to require finite values
  #|  --validate --compare NAME...    Require finite values and accuracy on the same samples
  #|Multiple runners accept --runs comparison options.

///|
priv struct BackendOptions {
  providers : Array[String]
  priority : Array[String]
  mut raw_om_names : Bool
  mut no_cpu_fallback : Bool
  mut device : Int32?
  devices : Array[Int32]
  mut threads : Int32?
  mut optimization : String?
}

///|
fn BackendOptions::new() -> BackendOptions {
  {
    providers: [],
    priority: [],
    raw_om_names: false,
    no_cpu_fallback: false,
    device: None,
    devices: [],
    threads: None,
    optimization: None,
  }
}

///|
fn BackendOptions::has_providers(self : BackendOptions) -> Bool {
  !self.providers.is_empty() || !self.priority.is_empty()
}

///|
fn BackendOptions::consume(
  self : BackendOptions,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  match args[i] {
    "--onnxrt" => return i + 1
    "--ascend-raw-names" if !self.raw_om_names => {
      self.raw_om_names = true
      return i + 1
    }
    "--provider" => {
      guard self.priority.is_empty() &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") else {
        raise @mtc.InvalidInput(
          "expected --provider NAME without a priority list",
        )
      }
      self.providers.push(args[i + 1])
    }
    "--providers" | "--execution-providers" => {
      guard !self.has_providers() else {
        raise @mtc.InvalidInput(
          "choose repeated --provider or one --providers list",
        )
      }
      let mut end = i + 1
      while end < args.length() {
        let value = args[end]
        if value.has_prefix("-") || is_backend_model_path(value) {
          break
        }
        self.priority.push(value)
        end += 1
      }
      guard !self.priority.is_empty() else {
        raise @mtc.InvalidInput("\{args[i]} requires at least one provider")
      }
      return end
    }
    "--no-cpu-fallback" => {
      self.no_cpu_fallback = true
      return i + 1
    }
    "--device" => self.device = Some(integer_option(args, i, self.device))
    "--threads" => self.threads = Some(integer_option(args, i, self.threads))
    "--optimization" | "--graph-optimization-level" if self.optimization is None &&
      i + 1 < args.length() &&
      !args[i + 1].has_prefix("-") => self.optimization = Some(args[i + 1])
    _ => return i
  }
  i + 2
}

///|
fn BackendOptions::options(
  self : BackendOptions,
  index~ : Int32 = 0,
  with_npu~ : Bool = false,
) -> @onnxrt.Options raise @mtc.InputError {
  let provider = match self.providers {
    [] => None
    [single] => Some(single)
    values => Some(values[index])
  }
  let cpu = match self.priority {
    [] =>
      provider.unwrap_or("cpu").to_lower() is ("cpu" | "cpuexecutionprovider")
    [name] => name.to_lower() is ("cpu" | "cpuexecutionprovider")
    _ => false
  }
  let device = if !self.devices.is_empty() {
    self.devices[index]
  } else if (with_npu || self.providers.length() > 1) && cpu {
    0
  } else {
    self.device.unwrap_or(0)
  }
  @onnxrt.options(
    provider?,
    providers?=if self.priority.is_empty() {
      None
    } else {
      Some(self.priority[:])
    },
    allow_cpu_fallback=!self.no_cpu_fallback,
    device~,
    threads?=self.threads,
    optimization?=self.optimization,
  )
}

///|
async fn inspect_model(args : ArrayView[String]) -> Int32 {
  if args.contains("--atc") {
    if args.contains("--help") || args.contains("-h") {
      println(model_usage)
      return 0
    }
    return inspect_om_compilation(args)
  }
  if (args.contains("--pyt") || args.contains("--tf")) &&
    !args.contains("--help") &&
    !args.contains("-h") {
    return inspect_framework(args)
  }
  if args.contains("--graph") ||
    args.contains("--list-unbounded-dds") ||
    args.contains("--ignore-external-data") ||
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
  if om_path(file) {
    guard !backend.has_providers() &&
      !backend.no_cpu_fallback &&
      backend.threads is None &&
      backend.optimization is None &&
      !args.contains("--onnxrt") else {
      raise @mtc.InvalidInput("ONNX Runtime options cannot inspect a .om model")
    }
    return inspect_om(file, backend, metadata, json)
  }
  guard !backend.raw_om_names else {
    raise @mtc.InvalidInput("--ascend-raw-names requires a .om model")
  }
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
  plan : RunnerPlan
  generation : Generation
  input_script : InputScript?
  load_inputs : Array[String]
  load_outputs : Array[String]
  capture : RunCapture
  streaming : Bool
  isolated : Bool
  subprocess_timeout : Int32?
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
    | "--infinities-compare-equal"
    | "--no-shape-check"
    | "--fail-fast"
    | "--check-average"
    | "--indices" => 0
    "--metric"
    | "--postprocess-func-script"
    | "--compare-func-script"
    | "--match-outputs"
    | "--lpips-model"
    | "--top-k"
    | "--axis"
    | "--save-heatmaps"
    | "--save-error-metrics-plot"
    | "--save-accuracy-results" => 1
    "--pair" | "--match-output" => 2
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
    if j > i + 1 &&
      (
        path.to_lower().has_suffix(".onnx") ||
        engine_path(path) ||
        om_path(path)
      ) {
      return j
    }
    destinations.push(path)
  }
  end
}

///|
async fn parse_inference(
  argv : ArrayView[String],
  script? : String,
) -> InferenceOptions {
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
  let mut input_script = None
  let load_inputs = []
  let load_outputs = []
  let mut save_inputs = None
  let mut save_outputs = None
  let mut save_blobs = None
  let mut polygraphy = false
  let mut streaming = false
  let mut sequential = false
  let mut isolated = false
  let mut subprocess_timeout = None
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
      "--devices" => continue backend.read_devices(args, i)
      "--polygraphy" => polygraphy = true
      "--stream" => streaming = true
      "--sequential-runners" => sequential = true
      "--use-subprocess" => isolated = true
      "--subprocess-timeout" => {
        let seconds = integer_option(args, i, subprocess_timeout)
        guard seconds > 0 && seconds <= @int.MAX_VALUE / 1000 else {
          raise @mtc.InvalidInput(
            "--subprocess-timeout needs 1 to 2147483 seconds",
          )
        }
        subprocess_timeout = Some(seconds)
        continue i + 2
      }
      "--warm-up" => {
        warm = Some(integer_option(args, i, warm))
        continue i + 2
      }
      "--load-outputs" | "--load-results" =>
        continue saved_paths(args, i, load_outputs)
      "--load-inputs" | "--load-input-data" =>
        continue saved_paths(args, i, load_inputs)
      "--data-loader-script" => {
        input_script = Some(input_script_option(args, i, input_script))
        continue i + 2
      }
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
        if arg != "--json" && arg != "--postprocess-func-script" {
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
  backend.validate_devices(selected[:])
  let models = selected.map(s => s.path)
  guard (!models.is_empty() || !load_outputs.is_empty()) &&
    (names.is_empty() || names.length() == models.length()) else {
    raise @mtc.InvalidInput(
      "provide one model path per runner and optionally one --name per path",
    )
  }
  if models.is_empty() {
    guard load_inputs.is_empty() &&
      input_script is None &&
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
  guard input_script is None ||
    (load_inputs.is_empty() && generation.is_empty()) else {
    raise @mtc.InvalidInput(
      "choose one of --data-loader-script, --load-inputs or input generation",
    )
  }
  let warm_up = warm.unwrap_or(0)
  guard isolated || subprocess_timeout is None else {
    raise @mtc.InvalidInput("--subprocess-timeout requires --use-subprocess")
  }
  guard !isolated || (!models.is_empty() && !streaming) else {
    raise @mtc.InvalidInput(
      "--use-subprocess requires a live runner and cannot be combined with --stream",
    )
  }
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
  let sources = if input_script is Some(loader) {
    [loader.path]
  } else {
    load_inputs.copy()
  }
  for spec in [mode.scripts.postprocess, mode.scripts.compare] {
    if spec is Some(callback) {
      sources.push(callback.path)
    }
  }
  if script is Some(target) {
    // Check provider names and numeric ranges even when no runtime is loaded.
    for i, spec in selected {
      if spec.kind is Ort {
        ignore(
          backend.options(index=i, with_npu=selected.any(s => s.kind is Ascend)),
        )
      }
    }
    if target != "-" {
      let output = @path.Path(target).resolve().to_string()
      for path in [..models, ..sources, ..load_outputs] {
        guard output != @path.Path(path).resolve().to_string() else {
          raise @mtc.InvalidInput(
            "script destination conflicts with a source: \{path}",
          )
        }
      }
    }
  }
  let plot_dirs = if compare.plots is Some(capture) {
    if script is None {
      capture.check_paths(mode.save_accuracy)
    }
    capture.directories()
  } else {
    []
  }
  capture.check_paths(
    sources,
    load_outputs,
    [
      if script == Some("-") {
        None
      } else {
        script
      },
      mode.save_accuracy,
      ..plot_dirs,
      trt.values.get("--save-engine"),
      rtx.values.get("--save-runtime-cache"),
      trt.values.get("--save-timing-cache"),
      trt.values.get("--calibration-cache"),
      trt.values.get("--save-tactics"),
    ],
    streaming,
    check_existing=script is None,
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
  let edits = if marked is Some(_) ||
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
    guard paths.any(path => !engine_path(path) && !om_path(path)) else {
      raise @mtc.InvalidInput("ONNX graph options require an ONNX model")
    }
    Some(GraphEdits::{
      marked,
      bounds,
      half,
      omitted,
      by_type,
      separate_outputs,
    })
  } else {
    None
  }
  let plan = RunnerPlan::{
    selected,
    names,
    frameworks,
    directory: files.directory,
    backend,
    trt,
    rtx,
    edits,
  }
  {
    plan,
    generation,
    input_script,
    load_inputs,
    load_outputs,
    capture,
    streaming,
    isolated,
    subprocess_timeout,
    warm_up,
    compare,
    mode,
  }
}
