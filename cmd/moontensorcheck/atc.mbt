// SPDX-License-Identifier: Apache-2.0

///|
let atc_usage =
  #|Usage: moontensorcheck convert MODEL.onnx -o OUTPUT.om (--soc-version SOC | --npu-id N [--chip-id N])
  #|  --soc-version SOC            Explicit target for offline conversion
  #|  --npu-id N [--chip-id N]     Read the target from npu-smi without opening AscendCL
  #|  --convert-to om              Compile a trusted ONNX model using ATC
  #|  --input-shapes NAME:[D,...]...   Positive dimensions or a leading -1 with dynamic batches
  #|  --dynamic-batch-size 1,2,4    Compile discrete batch sizes for inputs with a leading -1
  #|  --input-format ND|NCHW|NHWC  Optional ATC input layout
  #|  --precision-mode-v2 MODE     origin, fp16, mixed_float16, mixed_bfloat16
  #|                               or cube_fp16in_fp32out. Omit for ATC defaults.
  #|  --json                       Print the destination, SoC and file size
  #|Set MTC_ATC to the ATC executable or source CANN set_env.sh before use.

///|
fn converts_om(args : ArrayView[String]) -> Bool {
  for i, arg in args {
    if i + 1 < args.length() &&
      (
        (arg == "--convert-to" && args[i + 1] == "om") ||
        (arg is ("-o" | "--output") && om_path(args[i + 1]))
      ) {
      return true
    }
  }
  false
}

///|
fn atc_batch_sizes(raw : String) -> String raise @mtc.InputError {
  let sizes = parse_dims(raw)
  guard sizes.length() >= 2 && sizes.length() <= 128 else {
    raise @mtc.InvalidInput("ATC expects 2 to 128 batch sizes")
  }
  let values = []
  let mut previous = 0
  for n in sizes {
    guard n > previous else {
      raise @mtc.InvalidInput(
        "ATC batch sizes must be positive and strictly increasing",
      )
    }
    previous = n
    values.push(n.to_string())
  }
  values.join(",")
}

///|
fn atc_shapes(
  shapes : Map[String, ReadOnlyArray[Int32]],
  dynamic~ : Bool,
) -> String raise @mtc.InputError {
  let values = []
  let mut batched = false
  for name, dims in shapes {
    guard !name.is_blank() &&
      !name.contains(";") &&
      !name.contains("\u{0000}") &&
      !dims.is_empty() else {
      raise @mtc.InvalidInput(
        "ATC expects named static shapes with positive dimensions",
      )
    }
    let sizes : Array[String] = []
    for i, dim in dims {
      if i == 0 && dim == -1 && dynamic {
        batched = true
      } else if dim <= 0 {
        raise @mtc.InvalidInput(
          "only a leading -1 with --dynamic-batch-size can be dynamic",
        )
      }
      sizes.push(dim.to_string())
    }
    values.push(name + ":" + sizes.join(","))
  }
  guard !dynamic || batched else {
    raise @mtc.InvalidInput(
      "--dynamic-batch-size requires a leading -1 in --input-shapes",
    )
  }
  values.join(";")
}

///|
priv struct AtcTarget {
  mut soc : String?
  mut npu : Int32?
  mut chip : Int32?
}

///|
fn AtcTarget::new() -> AtcTarget {
  { soc: None, npu: None, chip: None, }
}

///|
fn AtcTarget::consume(
  self : AtcTarget,
  args : ArrayView[String],
  i : Int32,
) -> Bool raise @mtc.InputError {
  match args[i] {
    "--soc-version" => {
      guard self.soc is None &&
        i + 1 < args.length() &&
        !args[i + 1].is_empty() &&
        !args[i + 1].has_prefix("-") &&
        args[i + 1]
        .iter()
        .all(c => c is ('A'..<='Z' | 'a'..<='z' | '0'..<='9' | '_' | '-')) else {
        raise @mtc.InvalidInput("expected a single ATC --soc-version")
      }
      self.soc = Some(args[i + 1])
    }
    "--npu-id" => self.npu = Some(integer_option(args, i, self.npu))
    "--chip-id" => self.chip = Some(integer_option(args, i, self.chip))
    _ => return false
  }
  true
}

///|
async fn AtcTarget::resolve(self : AtcTarget) -> String? {
  match (self.soc, self.npu, self.chip) {
    (None, None, None) => None
    (Some(name), None, None) => Some(name)
    (None, Some(id), chip) => Some(@ascend.board(id, chip_id?=chip).soc)
    _ =>
      raise @mtc.InvalidInput(
        "use --soc-version or --npu-id with an optional --chip-id",
      )
  }
}

///|
// Resolve paths for the caller before moving ATC into its own directory.
// Pass an argument vector so file and tensor names are never shell commands.
async fn convert_om(args : ArrayView[String]) -> Int32 {
  if args.contains("--help") || args.contains("-h") {
    println(atc_usage)
    return 0
  }
  let shapes = Map([])
  let values = Map([])
  let mut source = None
  let target = AtcTarget::new()
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    if target.consume(args, i) {
      continue i + 2
    }
    let flag = if args[i] == "-o" { "--output" } else { args[i] }
    match flag {
      "--json" if !json => json = true
      "--input-shapes" => {
        let end = list_end(args, i + 1)
        named_shapes(args[i + 1:end], shapes)
        continue end
      }
      "--convert-to"
      | "--output"
      | "--dynamic-batch-size"
      | "--input-format"
      | "--precision-mode-v2" => {
        guard !values.contains(flag) &&
          i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() else {
          raise @mtc.InvalidInput("expected a single value for \{flag}")
        }
        values[flag] = args[i + 1]
        continue i + 2
      }
      name if !name.has_prefix("-") && source is None => source = Some(name)
      _ => raise @mtc.InvalidInput(atc_usage)
    }
  }
  guard source is Some(filename) &&
    filename.to_lower().has_suffix(".onnx") &&
    values.get("--output") is Some(destination) &&
    om_path(destination) &&
    values.get("--convert-to").unwrap_or("om") == "om" else {
    raise @mtc.InvalidInput(atc_usage)
  }
  let model = @path.Path(filename).resolve().to_string()
  let output = @path.Path(destination).resolve().to_string()
  guard !@fs.exists(output) else {
    raise @mtc.InvalidInput("OM destination already exists: \{destination}")
  }
  guard @fs.exists(model) && @fs.kind(model) is Regular else {
    raise @mtc.InvalidInput("missing ONNX model: \{filename}")
  }
  guard target.resolve() is Some(soc) else {
    raise @mtc.InvalidInput(atc_usage)
  }
  let flags = [
    "--framework=5",
    "--model=\{model}",
    "--soc_version=\{soc}",
    "--output=model",
  ]
  let dynamic = values.contains("--dynamic-batch-size")
  if !shapes.is_empty() || dynamic {
    flags.push("--input_shape=" + atc_shapes(shapes, dynamic~))
  }
  if values.get("--dynamic-batch-size") is Some(sizes) {
    flags.push("--dynamic_batch_size=" + atc_batch_sizes(sizes))
  }
  if values.get("--input-format") is Some(format) {
    guard format is ("ND" | "NCHW" | "NHWC") else {
      raise @mtc.InvalidInput("unsupported ATC input format: \{format}")
    }
    flags.push("--input_format=\{format}")
  }
  if values.get("--precision-mode-v2") is Some(mode) {
    guard mode
      is ("origin"
      | "fp16"
      | "mixed_float16"
      | "mixed_bfloat16"
      | "cube_fp16in_fp32out") else {
      raise @mtc.InvalidInput("unsupported ATC precision mode: \{mode}")
    }
    flags.push("--precision_mode_v2=\{mode}")
  }
  let program = @env.get_env_var("MTC_ATC").unwrap_or("atc")
  guard !program.is_blank() else { raise @mtc.InvalidInput("empty MTC_ATC") }
  let atc = if program.contains("/") {
    @path.Path(program).resolve().to_string()
  } else {
    program
  }
  let parent = @path.Path(output).dirname().to_string()
  let staging = "\{parent}/.mtc-atc-\{@async.now()}-\{output.hash()}"
  @fs.mkdir(staging, permission=0o700, allow_existing=false)
  defer @fs.remove(staging, recursive=true, allow_missing=true)
  let result = @process.run(
    atc,
    flags[:],
    cwd=staging,
    stdin=Empty,
    stdout=Stderr,
    stderr=Inherit,
    cancel_handler=@process.hard_cancel(),
  ) catch {
    error =>
      raise @mtc.InvalidInput(
        "cannot run ATC. Source CANN set_env.sh or set MTC_ATC: \{error}",
      )
  }
  guard result.exit_code == 0 else {
    raise @mtc.InvalidInput("ATC exited with code \{result.exit_code}")
  }
  let artifact = "\{staging}/model.om"
  guard @fs.exists(artifact) &&
    @fs.kind(artifact, follow_symlink=false) is Regular &&
    @fs.file_size(artifact) > 0 else {
    raise @mtc.InvalidInput(
      "ATC did not create a nonempty standalone .om model",
    )
  }
  let size = @fs.file_size(artifact)
  @fs.rename(artifact, output, replace=false)
  if json {
    let summary : Json = {
      "output": destination,
      "soc_version": soc,
      "bytes": @json.to_json(size),
    }
    println(summary.stringify())
  } else {
    println("Saved \{destination} for \{soc} (\{size} bytes)")
  }
  0
}
