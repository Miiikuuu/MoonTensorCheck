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
}

///|
fn DebugBuilder::trial(
  self : DebugBuilder,
  overrides~ : Map[String, String] = {},
) -> @debugger.Trial raise @mtc.InputError {
  let built = @trt.build(
    self.model,
    settings=self.settings,
    builder=self.args.builder(self.tactics, self.sample, overrides~),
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
  { model: built.engine, generated, }
}

///|
fn DebugBuilder::eligible(
  self : DebugBuilder,
) -> Array[String] raise @mtc.InputError {
  guard @trt.network(self.model, settings=self.settings) is Object(network) &&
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
) -> (DebugArgs, TrtArgs, Int32?, Map[String, ReadOnlyArray[Int32]]) raise @mtc.InputError {
  let trt = TrtArgs::new()
  let sample = Map([])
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
    match argv[i] {
      "--device" => {
        device = Some(integer_option(argv, i, device))
        continue i + 2
      }
      "--input-shapes" => {
        let end = list_end(argv, i + 1)
        named_shapes(argv[i + 1:end], sample)
        continue end
      }
      arg => leftover.push(arg)
    }
  }
  guard !trt.values.contains("--save-engine") &&
    !trt.values.contains("--optimization-profile") &&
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
  (args, trt, device, sample)
}

///|
async fn debug_trt(mode : String, argv : ArrayView[String]) -> Int32 {
  let (args, trt, device, sample) = parse_debug_builder(mode, argv)
  guard args.source is Some(source) && !engine_path(source) else {
    raise @mtc.InvalidInput("debug \{mode} requires an ONNX model")
  }
  let candidate = args.values
    .get("--iter-artifact")
    .unwrap_or("polygraphy_debug.engine")
  for key in ["--save-tactics", "--save-timing-cache"] {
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
  let config = trt.builder(tactics, sample)
  let settings = trt.settings(device)
  let bytes = load_graph(
    source,
    directory?=args.values.get("--external-data-dir"),
  ).serialize()
  let builder : DebugBuilder = {
    args: trt,
    sample,
    settings,
    model: Memory(bytes),
    tactics,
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
      let details : Json = {
        "config": @json.to_json(config),
        "device": @json.to_json(device.unwrap_or(0)),
        "plugins": @json.to_json(trt.plugins),
        "direction": @json.to_json(direction),
        "mode": @json.to_json(strategy),
        "precision": @json.to_json(dtype),
        "layers": @json.to_json(names),
        "model": @json.to_json(@debugger.signature(bytes)),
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
