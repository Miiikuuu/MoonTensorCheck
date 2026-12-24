// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy tools/debug/subtool/{build,precision}.py.
// Build a fresh engine with immutable settings for each candidate.

///|
priv struct DebugBuilder {
  args : TrtArgs
  sample : Map[String, ReadOnlyArray[Int32]]
  settings : @trt.Options
  model : @trt.Source
  tactics : @tactics.Replay?
  calibration : @trt.Calibration?
}

///|
fn DebugBuilder::trial(
  self : DebugBuilder,
  overrides~ : Map[String, String] = {},
) -> @debugger.Trial raise @mtc.InputError {
  let built = @trt.build(
    self.model,
    settings=self.settings,
    builder=self.args.builder(
      self.tactics,
      self.sample,
      overrides~,
      calibration?=self.calibration,
    ),
  )
  let generated = Map([])
  if built.tactics is Some(record) {
    generated[self.args.values["--save-tactics"]] = @utf8.encode(
      @json.to_json(record).stringify(indent=2) + "\n",
    )
  }
  if built.timing_cache is Some(cache) {
    generated[self.args.values["--save-timing-cache"]] = cache
  }
  if built.calibration_cache is Some(scales) &&
    self.args.values.get("--calibration-cache") is Some(path) {
    generated[path] = scales
  }
  { model: built.engine, generated, }
}

///|
fn DebugBuilder::eligible(
  self : DebugBuilder,
) -> Array[String] raise @mtc.InputError {
  guard self.args.parsed_network(self.model, self.settings) is Object(network) &&
    network.get("layers") is Some(Array(layers)) else {
    raise @mtc.InvalidInput("missing TensorRT network layers")
  }
  let names = []
  for layer in layers {
    guard layer is Object(info) &&
      info.get("name") is Some(String(name)) &&
      info.get("precision_eligible") is Some(true | false) else {
      raise @mtc.InvalidInput(
        "missing layer precision metadata, rebuild the TensorRT module",
      )
    }
    if info.get("precision_eligible") is Some(true) {
      names.push(name)
    }
  }
  names
}

///|
fn parse_debug_builder(
  mode : String,
  argv : ArrayView[String],
) -> (DebugArgs, TrtArgs, Int32?, Generation, Array[String]) raise @mtc.InputError {
  let trt = TrtArgs::new()
  let generation = Generation::new()
  let inputs = []
  let leftover = []
  let mut device = None
  for i = 0; i < argv.length(); i = i + 1 {
    // The child command may itself contain builder options.
    if debug_alias(argv[i]) == "--check" {
      for value in argv[i:] {
        leftover.push(value)
      }
      break
    }
    let next = trt.consume(argv, i)
    if next != i {
      continue next
    }
    let next = generation.consume(argv, i)
    if next != i {
      continue next
    }
    match argv[i] {
      "--device" => {
        device = Some(integer_option(argv, i, device))
        continue i + 2
      }
      "--load-inputs" if i + 1 < argv.length() && !argv[i + 1].has_prefix("-") => {
        inputs.push(argv[i + 1])
        continue i + 2
      }
      arg => leftover.push(arg)
    }
  }
  guard !trt.values.contains("--save-engine") &&
    !trt.values.contains("--optimization-profile") &&
    !trt.has_memory_options() &&
    !trt.flags.contains("--allow-host-code") else {
    raise @mtc.InvalidInput(
      "debug accepts builder options and -o for the final engine",
    )
  }
  let args = parse_debug(leftover, mode)
  if mode == "precision" {
    guard ["--tf32", "--fp16", "--int8", "--bf16"].any(key => {
      trt.flags.contains(key)
    }) else {
      raise @mtc.InvalidInput(
        "debug precision requires --fp16, --bf16, --int8 or --tf32",
      )
    }
    let dtype = args.values.get("--precision").unwrap_or("float32")
    guard dtype == "float32" ||
      (dtype == "float16" && trt.flags.contains("--fp16")) else {
      raise @mtc.InvalidInput(
        "--precision expects float32 or float16 with --fp16",
      )
    }
    guard args.values.get("--direction").unwrap_or("forward")
      is ("forward" | "reverse") &&
      args.values.get("--mode").unwrap_or("bisect") is ("bisect" | "linear") else {
      raise @mtc.InvalidInput(
        "expected --direction forward|reverse and --mode bisect|linear",
      )
    }
    if !trt.values.contains("--precision-constraints") {
      trt.values["--precision-constraints"] = "obey"
    }
  } else if !args.values.contains("--until") {
    raise @mtc.InvalidInput("debug build requires --until COUNT|good|bad")
  }
  for key in ["--save-tactics", "--save-timing-cache"] {
    if trt.values.get(key) is Some(path) && !args.artifacts.contains(path) {
      args.artifacts.push(path)
    }
  }
  require_calibration_options(trt, generation, inputs)
  (args, trt, device, generation, inputs)
}

///|
async fn debug_trt(mode : String, argv : ArrayView[String]) -> Int32 {
  let (args, trt, device, generation, inputs) = parse_debug_builder(mode, argv)
  let sample = generation.shapes
  guard args.source is Some(source) && !engine_path(source) else {
    raise @mtc.InvalidInput("debug \{mode} requires an ONNX model")
  }
  let candidate = args.values
    .get("--iter-artifact")
    .unwrap_or("polygraphy_debug.engine")
  if trt.values.get("--calibration-cache") is Some(cache) &&
    !@fs.exists(cache) &&
    !args.artifacts.contains(cache) {
    args.artifacts.push(cache)
  }
  for key in ["--save-tactics", "--save-timing-cache", "--calibration-cache"] {
    guard trt.values.get(key) != Some(candidate) else {
      raise @mtc.InvalidInput(
        "generated artifact conflicts with candidate: \{candidate}",
      )
    }
  }
  let out = args.values.get("-o")
  let reserved = if out is Some(p) { [p] } else { [] }
  let session = args.session(Some(candidate), reserved~)
  let tactics = if trt.values.get("--load-tactics") is Some(path) {
    Some(@tactics.parse(@fs.read_text(path)))
  } else {
    None
  }
  ignore(trt.builder(tactics, sample))
  let settings = trt.settings(device)
  let bytes = load_graph(
    source,
    directory?=args.values.get("--external-data-dir"),
  ).serialize()
  let calibration = trt.calibrator(Memory(bytes), settings, generation, inputs)
  let builder : DebugBuilder = {
    args: trt,
    sample,
    settings,
    model: Memory(bytes),
    tactics,
    calibration,
  }
  let fields = Map([])
  let data = if mode == "build" {
    session.build(
      args.values["--until"],
      () => builder.trial(),
      limit?=args.integer("--max-iterations"),
    )
  } else {
    let dtype = args.values.get("--precision").unwrap_or("float32")
    let direction = args.values.get("--direction").unwrap_or("forward")
    let strategy = args.values.get("--mode").unwrap_or("bisect")
    let names = builder.eligible()
    let search = @debugger.precision_search(
      names,
      reverse=direction == "reverse",
      linear=strategy == "linear",
    )
    let fingerprint = if args.values.contains("--save-debug-replay") ||
      args.values.contains("--load-debug-replay") {
      let modules = []
      for path in trt.python_plugins {
        modules.push((path, @debugger.signature(@fs.read_binary(path))))
      }
      let details : Json = {
        "config": @json.to_json(trt.builder(tactics, sample, calibration?)),
        "calibration": if calibration is Some(cal) {
          @json.to_json(cal.buffers().map(@debugger.signature).to_array())
        } else {
          Json::null()
        },
        "device": @json.to_json(device.unwrap_or(0)),
        "plugins": @json.to_json(trt.plugins),
        "direction": @json.to_json(direction),
        "mode": @json.to_json(strategy),
        "precision": @json.to_json(dtype),
        "layers": @json.to_json(names),
        "model": @json.to_json(@debugger.signature(bytes)),
      }
      if !modules.is_empty() && details is Object(fields) {
        fields["python_plugins"] = @json.to_json(modules)
      }
      @debugger.signature(@utf8.encode(details.stringify()))
    } else {
      "uncached"
    }
    let result = session.precision(
      search,
      selected => {
        let overrides = Map([])
        for name in selected {
          overrides[name] = dtype
        }
        builder.trial(overrides~)
      },
      fingerprint~,
    )
    fields["precision"] = @json.to_json(dtype)
    fields["direction"] = @json.to_json(direction)
    fields["eligible"] = @json.to_json(names.length())
    fields["layers"] = @json.to_json(result.layers)
    result.candidate
  }
  if args.flags.contains("--no-remove-intermediate") {
    @fs.write_binary(candidate, data, create_mode=CreateNew)
    errdefer @fs.remove(candidate, allow_missing=true)
    if out is Some(path) {
      @fs.write_binary(path, data, create_mode=CreateNew)
    }
  } else if out is Some(path) {
    @fs.write_binary(path, data, create_mode=CreateNew)
  }
  args.display(session.summary(), extra=fields)
  0
}
