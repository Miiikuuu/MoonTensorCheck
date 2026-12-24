// SPDX-License-Identifier: Apache-2.0

///|
fn converts_rtx(args : ArrayView[String]) -> Bool {
  let mut by_path = false
  for i, arg in args {
    if arg is ("--rtx" | "--tensorrt-rtx") {
      return true
    }
    if i + 1 < args.length() {
      if arg == "--convert-to" {
        return args[i + 1] is ("rtx" | "tensorrt-rtx")
      }
      if arg is ("-o" | "--output") && rtx_path(args[i + 1]) {
        by_path = true
      }
    }
  }
  by_path
}

///|
async fn build_rtx(
  path : String,
  target : String,
  builder : @rtx.Config,
  device : Int32?,
  timeout : Int32?,
  tf_source? : TfExportArgs,
) -> Json {
  guard !target.is_blank() && !@fs.exists(target) else {
    raise @mtc.InvalidInput(
      "TensorRT-RTX destination already exists or is blank: \{target}",
    )
  }
  let settings = @rtx.options(device?, timeout_ms?=timeout)
  let result = if tf_source is Some(source) {
    @rtx.build_bytes(
      source.export_model(path, target).serialize(),
      builder~,
      settings~,
    )
  } else {
    @rtx.build(path, builder~, settings~)
  }
  @fs.write_binary(target, result.engine, create_mode=CreateNew)
  result.metadata
}

///|
async fn rtx_command(
  action : String,
  args : ArrayView[String],
  tf_source? : TfExportArgs,
) -> Int32 {
  if args.contains("-h") || args.contains("--help") {
    println(rtx_usage)
    return 0
  }
  let rtx = RtxArgs::new()
  let shared = TrtArgs::new()
  let shapes = Map([])
  let mut device = None
  let mut src = None
  let mut target = None
  let mut kind = false
  let mut json = tf_source is Some(source) && source.json
  let mut layers = false
  let mut metadata = None
  let mut dump = None
  for i = 0; i < args.length(); i = i + 1 {
    let next = rtx.consume(args, i)
    if next != i {
      continue next
    }
    let next = shared.consume(args, i)
    if next != i {
      continue next
    }
    let value = i + 1 < args.length() &&
      !args[i + 1].has_prefix("-") &&
      !args[i + 1].is_blank()
    match args[i] {
      "--device" if action != "runtime" => {
        device = Some(integer_option(args, i, device))
        continue i + 2
      }
      "--json" => json = true
      "--convert-to" if action == "convert" &&
        !kind &&
        value &&
        args[i + 1] is ("rtx" | "tensorrt-rtx") => {
        kind = true
        continue i + 2
      }
      "-o" | "--output" if action == "convert" && target is None && value => {
        target = Some(args[i + 1])
        continue i + 2
      }
      "--input-shapes" if action == "convert" => {
        let end = list_end(args, i + 1)
        named_shapes(args[i + 1:end], shapes)
        continue end
      }
      "--show" if action == "model" &&
        value &&
        args[i + 1] is ("layers" | "all") => {
        layers = true
        continue i + 2
      }
      "--save-input-metadata" if action == "model" && metadata is None && value => {
        metadata = Some(args[i + 1])
        continue i + 2
      }
      "--save-layer-info" if action == "model" && dump is None && value => {
        dump = Some(args[i + 1])
        layers = true
        continue i + 2
      }
      path if src is None && action != "runtime" && !path.has_prefix("-") =>
        src = Some(path)
      flag =>
        raise @mtc.InvalidInput("unexpected TensorRT-RTX argument: \{flag}")
    }
  }
  check_rtx_args(shared)
  guard rtx.values.is_empty() && !shared.values.contains("--save-engine") else {
    raise @mtc.InvalidInput("use run to save an engine or use runtime caches")
  }
  let report = match (action, src, target) {
    ("convert", Some(path), Some(out)) if !shared.values.contains(
        "--optimization-profile",
      ) =>
      build_rtx(
        path,
        out,
        rtx.builder(shared, shapes),
        device,
        rtx.timeout,
        tf_source?,
      )
    ("runtime", None, None) if !rtx.building() && shared.is_empty() =>
      @rtx.runtime(timeout_ms?=rtx.timeout)
    ("model", Some(path), None) if !shared.has_builder_args() && !rtx.building() => {
      let source : @rtx.Source = if path.to_lower().has_suffix(".onnx") {
        Onnx(path)
      } else {
        Engine(path)
      }
      @rtx.inspect(source, settings=rtx.settings(shared, device), layers~)
    }
    _ => raise @mtc.InvalidInput(rtx_usage)
  }
  if metadata is Some(path) {
    let inputs = @mtc.parse_metadata(report.stringify())
    @fs.write_text(
      path,
      @json.to_json(inputs).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if dump is Some(path) {
    guard report is Object(fields) && fields.get("layers") is Some(data) else {
      raise @mtc.InvalidInput("missing RTX layer information")
    }
    @fs.write_text(path, data.stringify(indent=2) + "\n", create_mode=CreateNew)
  }
  if json {
    println(report.stringify())
  } else {
    println(report.stringify(indent=2))
  }
  0
}

///|
async fn RtxArgs::runner(
  self : RtxArgs,
  file : String,
  name : String,
  shared : TrtArgs,
  device : Int32?,
  shapes : Map[String, ReadOnlyArray[Int32]],
) -> @base.Runner {
  let settings = self.settings(shared, device)
  if engine_path(file) {
    return @rtx.runner(Engine(file), settings~, name~)
  }
  let builder = self.builder(shared, shapes)
  if shared.values.get("--save-engine") is Some(path) {
    ignore(build_rtx(file, path, builder, device, self.timeout))
    return @rtx.runner(Engine(path), settings~, name~)
  }
  @rtx.runner(Onnx(file), settings~, builder~, name~)
}
