// SPDX-License-Identifier: Apache-2.0

///|
fn converts_engine(args : ArrayView[String]) -> Bool {
  for i, arg in args {
    if i + 1 < args.length() {
      if arg == "--convert-to" {
        return args[i + 1] is ("trt" | "engine" | "tensorrt")
      }
      if arg is ("-o" | "--output") && engine_path(args[i + 1]) {
        return true
      }
    }
  }
  false
}

///|
async fn TrtArgs::build_engine(
  self : TrtArgs,
  source : @trt.Source,
  settings : @trt.Options,
  sample : Map[String, ReadOnlyArray[Int32]],
  destination : String?,
) -> @trt.BuildResult {
  let cache = self.values.get("--save-timing-cache")
  let tactics = self.values.get("--save-tactics")
  let used = Map([])
  for path in [destination, cache, tactics] {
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
  let built = @trt.build(
    source,
    settings~,
    builder=self.builder(replay, sample),
  )
  let created = []
  errdefer (for path in created {
    @fs.remove(path, allow_missing=true)
  })
  if cache is Some(path) && built.timing_cache is Some(bytes) {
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
async fn convert_engine(argv : ArrayView[String]) -> Int32 {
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
  let mut json = false
  let mut kind = None
  let sample = Map([])
  for i = 0; i < args.length(); i = i + 1 {
    let next = trt.consume(args, i)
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
        args[i + 1] is ("trt" | "engine" | "tensorrt") => {
        kind = Some(args[i + 1])
        continue i + 2
      }
      "--device" => {
        device = Some(integer_option(args, i, device))
        continue i + 2
      }
      "--input-shapes" => {
        let end = list_end(args, i + 1)
        named_shapes(args[i + 1:end], sample)
        continue end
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
    !trt.flags.contains("--allow-host-code") else {
    raise @mtc.InvalidInput(trt_usage)
  }
  let model : @trt.Source = if files.directory is Some(dir) {
    Memory(load_graph(file, directory=dir).serialize())
  } else {
    File(file)
  }
  let built = trt.build_engine(
    model,
    trt.settings(device),
    sample,
    Some(target),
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
  for i = 0; i < args.length(); i = i + 1 {
    let next = trt.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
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
        i + 1 < args.length() => {
        metadata = Some(args[i + 1])
        continue i + 2
      }
      "--save-layer-info" if command == "model" &&
        dump is None &&
        i + 1 < args.length() => {
        dump = Some(args[i + 1])
        layers = true
        continue i + 2
      }
      path if source is None && !path.has_prefix("-") => source = Some(path)
      flag => raise @mtc.InvalidInput("unexpected inspect option: \{flag}")
    }
  }
  guard !trt.has_builder_args() else {
    raise @mtc.InvalidInput("inspect does not accept builder options")
  }
  let settings = trt.settings(device)
  let report = match (command, source) {
    ("runtime", None) => @trt.runtime(settings~)
    ("model", Some(path)) if engine_path(path) ||
      !path.to_lower().has_suffix(".onnx") =>
      @trt.inspect(File(path), settings~, layers~)
    ("model", Some(path)) if metadata is None && dump is None =>
      @trt.network(File(path), settings~)
    ("capability", Some(path)) => @trt.capability(File(path), settings~)
    _ => raise @mtc.InvalidInput(trt_usage)
  }
  if metadata is Some(path) {
    let inputs = @mtc.parse_metadata(report.stringify())
    @fs.write_text(
      path,
      @json.to_json(inputs).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if dump is Some(path) &&
    report is Object(fields) &&
    fields.get("inspector") is Some(info) {
    @fs.write_text(path, info.stringify(indent=2) + "\n", create_mode=CreateNew)
  }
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
