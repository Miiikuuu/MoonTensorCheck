// SPDX-License-Identifier: Apache-2.0

///|
fn converts_trt(args : ArrayView[String]) -> Bool {
  let mut by_path = false
  for i, arg in args {
    if i + 1 < args.length() {
      if arg == "--convert-to" {
        return args[i + 1]
          is ("trt" | "engine" | "tensorrt" | "onnx-like-trt-network")
      }
      if arg is ("-o" | "--output") && engine_path(args[i + 1]) {
        by_path = true
      }
    }
  }
  by_path
}

///|
async fn TrtArgs::build_engine(
  self : TrtArgs,
  source : @trt.Source,
  settings : @trt.Options,
  generation : Generation,
  destination : String?,
  inputs~ : ArrayView[String] = [],
  input_script? : InputScript,
) -> @trt.BuildResult {
  let cache = self.values.get("--save-timing-cache")
  let tactics = self.values.get("--save-tactics")
  let used = Map([])
  let scales = self.values.get("--calibration-cache")
  let existing = scales is Some(file) && @fs.exists(file)
  for
    path in [destination, cache, tactics, if existing { None } else { scales }] {
    if path is Some(p) {
      let key = @path.Path(p).resolve().to_string()
      guard !p.is_blank() && !used.contains(key) && !@fs.exists(p) else {
        raise @mtc.InvalidInput(
          "TensorRT destination already exists or conflicts: \{p}",
        )
      }
      used[key] = true
    }
  }
  let replay = if self.values.get("--load-tactics") is Some(path) {
    Some(@tactics.parse(@fs.read_text(path)))
  } else {
    None
  }
  let calibration = self.calibrator(
    source,
    settings,
    generation,
    inputs,
    input_script?,
  )
  let built = @trt.build(
    source,
    settings~,
    builder=self.builder(replay, generation.shapes, calibration?),
  )
  let created = []
  errdefer (for path in created {
    @fs.remove(path, allow_missing=true)
  })
  if cache is Some(path) && built.timing_cache is Some(bytes) {
    @fs.write_binary(path, bytes, create_mode=CreateNew)
    created.push(path)
  }
  if !existing && scales is Some(path) {
    guard built.calibration_cache is Some(bytes) else {
      raise @mtc.InvalidInput("TensorRT did not produce a calibration cache")
    }
    @fs.write_binary(path, bytes, create_mode=CreateNew)
    created.push(path)
  }
  if tactics is Some(path) && built.tactics is Some(record) {
    @fs.write_text(
      path,
      @json.to_json(record).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
    created.push(path)
  }
  if destination is Some(target) {
    @fs.write_binary(target, built.engine, create_mode=CreateNew)
  }
  built
}

///|
async fn convert_trt(
  argv : ArrayView[String],
  tf_source? : TfExportArgs,
) -> Int32 {
  if argv.contains("-h") || argv.contains("--help") {
    println(trt_usage)
    return 0
  }
  let (files, rest) = graph_files(argv, writable=false)
  let args = rest[:]
  let trt = TrtArgs::new()
  let mut source = None
  let mut out = None
  let mut device = None
  let mut json = tf_source is Some(source) && source.json
  let mut kind = None
  let generation = Generation::new()
  let mut input_script = None
  let inputs = []
  for i = 0; i < args.length(); i = i + 1 {
    let next = trt.consume(args, i)
    if next != i {
      continue next
    }
    let next = generation.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "-o" | "--output" if out is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        out = Some(args[i + 1])
        continue i + 2
      }
      "--convert-to" if kind is None &&
        i + 1 < args.length() &&
        args[i + 1] is ("trt" | "engine" | "tensorrt" | "onnx-like-trt-network") => {
        kind = Some(args[i + 1])
        continue i + 2
      }
      "--device" => {
        device = Some(integer_option(args, i, device))
        continue i + 2
      }
      "--load-inputs" if i + 1 < args.length() && !args[i + 1].has_prefix("-") => {
        inputs.push(args[i + 1])
        continue i + 2
      }
      "--data-loader-script" => {
        input_script = Some(input_script_option(args, i, input_script))
        continue i + 2
      }
      "--json" => json = true
      path if source is None && !path.has_prefix("-") => source = Some(path)
      arg => raise @mtc.InvalidInput("unexpected convert option: \{arg}")
    }
  }
  guard source is Some(file) &&
    out is Some(target) &&
    !trt.values.contains("--save-engine") &&
    !trt.values.contains("--optimization-profile") &&
    !trt.has_memory_options() &&
    !trt.flags.contains("--allow-host-code") else {
    raise @mtc.InvalidInput(trt_usage)
  }
  let snapshot = kind == Some("onnx-like-trt-network")
  if snapshot {
    guard !trt.has_builder_args(allow_network=true) &&
      generation.is_empty() &&
      input_script is None &&
      inputs.is_empty() else {
      raise @mtc.InvalidInput(
        "network visualization does not build an engine or accept calibration inputs",
      )
    }
    guard !target.is_blank() && !@fs.exists(target) else {
      raise @mtc.InvalidInput(
        "expected an unused network visualization destination",
      )
    }
    if tf_source is None && file.to_lower().has_suffix(".json") {
      guard trt.is_empty() && device is None && files.directory is None else {
        raise @mtc.InvalidInput(
          "saved network descriptions cannot use parser, plugin or device options",
        )
      }
      let network = @json.parse(
        @fs.read_text(file),
        preserve_number_repr=true,
        reject_duplicate_keys=true,
      ) catch {
        e => raise @mtc.InvalidInput("invalid network JSON: \{e}")
      }
      return files.save_network_view(target, network, json~)
    }
  } else {
    require_calibration_options(trt, generation, inputs, input_script?)
  }
  let settings = trt.settings(device)
  let model : @trt.Source = if tf_source is Some(source) {
    Memory(
      source.export_model(file, target, directory?=files.directory).serialize(),
    )
  } else if files.directory is Some(dir) {
    Memory(load_graph(file, directory=dir).serialize())
  } else {
    File(file)
  }
  if snapshot {
    return files.save_network_view(
      target,
      trt.parsed_network(model, settings, attributes=true),
      json~,
    )
  }
  let built = trt.build_engine(
    model,
    settings,
    generation,
    Some(target),
    inputs~,
    input_script?,
  )
  if json {
    println(built.metadata.stringify())
  } else {
    println("saved \{target} bytes=\{built.engine.length()}")
  }
  0
}

///|
async fn inspect_trt(command : String, args : ArrayView[String]) -> Int32 {
  if args.contains("--help") || args.contains("-h") {
    println(trt_usage)
    return 0
  }
  let trt = TrtArgs::new()
  let mut source = None
  let mut layers = false
  let mut json = false
  let mut device = None
  let mut metadata = None
  let mut dump = None
  let mut combine = None
  let mut visual = None
  let mut display_trt = args.contains("--trt")
  for i = 0; i < args.length(); i = i + 1 {
    let next = trt.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--display-as" | "--convert-to" if command == "model" => {
        guard !display_trt && i + 1 < args.length() && args[i + 1] == "trt" else {
          raise @mtc.InvalidInput(
            "choose one of --trt, --display-as trt or --convert-to trt",
          )
        }
        display_trt = true
        continue i + 2
      }
      "--device" => {
        device = Some(integer_option(args, i, device))
        continue i + 2
      }
      "--json" => json = true
      "--show" if command == "model" &&
        i + 1 < args.length() &&
        args[i + 1] is ("layers" | "all") => {
        layers = true
        continue i + 2
      }
      "--save-input-metadata" if command == "model" &&
        metadata is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        metadata = Some(args[i + 1])
        continue i + 2
      }
      "--save-layer-info" if command == "model" &&
        dump is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        dump = Some(args[i + 1])
        layers = true
        continue i + 2
      }
      "--save-visual" if command == "model" &&
        visual is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") => {
        visual = Some(args[i + 1])
        layers = true
        continue i + 2
      }
      "--combine-tensor-info" if command == "model" &&
        combine is None &&
        i + 1 < args.length() &&
        !args[i + 1].has_prefix("-") &&
        !args[i + 1].is_blank() => {
        combine = Some(args[i + 1])
        continue i + 2
      }
      path if source is None && !path.has_prefix("-") => source = Some(path)
      flag => raise @mtc.InvalidInput("unexpected inspect option: \{flag}")
    }
  }
  let parsed_network = command == "model" &&
    source is Some(path) &&
    path.to_lower().has_suffix(".onnx")
  guard combine is None || (layers && !parsed_network && source is Some(_)) else {
    raise @mtc.InvalidInput(
      "--combine-tensor-info requires a TensorRT engine or saved inspector and --show layers, --save-layer-info or --save-visual",
    )
  }
  guard !trt.values.contains("--debug-tensor-limit") else {
    raise @mtc.InvalidInput("--debug-tensor-limit requires run")
  }
  guard !trt.has_builder_args(
    allow_network=parsed_network,
    allow_parser=command == "capability",
  ) else {
    raise @mtc.InvalidInput("inspect does not accept builder options")
  }
  guard !trt.has_memory_options() || (command == "model" && !parsed_network) else {
    raise @mtc.InvalidInput(
      "TensorRT allocation and weight budgets require an engine",
    )
  }
  check_inspector_paths([metadata, dump, visual])
  let report = if command == "model" &&
    source is Some(path) &&
    path.to_lower().has_suffix(".json") {
    trt.flags.remove("--trt")
    guard trt.is_empty() && device is None && metadata is None else {
      raise @mtc.InvalidInput(
        "saved TensorRT layer information cannot use engine options or --save-input-metadata",
      )
    }
    guard combine is Some(_) || visual is Some(_) else {
      raise @mtc.InvalidInput(
        "saved TensorRT JSON requires --save-visual or --combine-tensor-info",
      )
    }
    read_trt_inspector(path, allow_network=combine is None && dump is None)
  } else {
    let settings = trt.settings(device)
    match (command, source) {
      ("runtime", None) => @trt.runtime(settings~)
      ("model", Some(path)) if !parsed_network =>
        @trt.inspect(File(path), settings~, layers~)
      ("model", Some(path)) if metadata is None && dump is None =>
        trt.parsed_network(File(path), settings, attributes=layers)
      ("capability", Some(path)) =>
        @trt.capability(File(path), settings~, parser?=trt.parser())
      _ => raise @mtc.InvalidInput(trt_usage)
    }
  }
  // The native inspector has released its engine before we load tensor data.
  if combine is Some(file) {
    guard report is Object(fields) && fields.get("inspector") is Some(inspector) else {
      raise @mtc.InvalidInput("missing TensorRT layer inspector")
    }
    let first = iteration_files([file], arrays=true)[0]
    let (data, _) = load_iteration(first, 0)
    fields["inspector"] = @trt.combine_tensor_info(inspector, data)
  }
  save_trt_inspection(report, metadata, dump, visual)
  if json {
    println(report.stringify())
  } else {
    println(report.stringify(indent=2))
  }
  if command == "capability" &&
    report is Object(values) &&
    values.get("supported") is Some(false) {
    1
  } else {
    0
  }
}
