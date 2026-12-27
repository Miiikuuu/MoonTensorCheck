// SPDX-License-Identifier: Apache-2.0

///|
fn om_path(path : String) -> Bool {
  path.to_lower().has_suffix(".om")
}

///|
async fn inspect_ascend_board(args : ArrayView[String]) -> Int32 {
  let mut npu_id = None
  let mut chip_id = None
  let mut json = false
  let mut strict = false
  let mut ascend = false
  for i = 0; i < args.length(); i = i + 1 {
    match args[i] {
      "--ascend" if !ascend => ascend = true
      "--json" if !json => json = true
      "--require-healthy" if !strict => strict = true
      "--npu-id" => {
        npu_id = Some(integer_option(args, i, npu_id))
        continue i + 2
      }
      "--chip-id" => {
        chip_id = Some(integer_option(args, i, chip_id))
        continue i + 2
      }
      _ => raise @mtc.InvalidInput(inspect_usage)
    }
  }
  guard ascend && npu_id is Some(id) else {
    raise @mtc.InvalidInput(inspect_usage)
  }
  let info = @ascend.board(id, chip_id?)
  if json {
    println(@json.to_json(info).stringify())
  } else {
    let chip = if chip_id is Some(c) { " chip \{c}" } else { "" }
    let code = if info.error_code is Some(e) { " (\{e})" } else { "" }
    println("NPU \{id}\{chip} \{info.soc} health \{info.health}\{code}")
  }
  if strict && !info.healthy {
    raise @mtc.InvalidInput(
      "NPU \{id} did not pass the health check (\{info.health})",
    )
  }
  0
}

///|
fn BackendOptions::ascend_options(
  self : BackendOptions,
  index~ : Int32 = 0,
) -> @ascend.Options raise @mtc.InputError {
  @ascend.options(device?=self.device_for(index), raw_names=self.raw_om_names)
}

///|
async fn inspect_om_compilation(args : ArrayView[String]) -> Int32 {
  let target = AtcTarget::new()
  let mut path = None
  let mut json = false
  let mut atc = false
  for i = 0; i < args.length(); i = i + 1 {
    if target.consume(args, i) {
      continue i + 2
    }
    match args[i] {
      "--atc" if !atc => atc = true
      "--json" if !json => json = true
      file if !file.has_prefix("-") && om_path(file) && path is None =>
        path = Some(file)
      _ => raise @mtc.InvalidInput(inspect_usage)
    }
  }
  guard path is Some(file) && atc else {
    raise @mtc.InvalidInput(inspect_usage)
  }
  let model = @path.Path(file).resolve().to_string()
  guard @fs.exists(model) && @fs.kind(model) is Regular else {
    raise @mtc.InvalidInput("missing OM model: \{file}")
  }
  let expected = target.resolve()
  let info = @ascend.inspect_compilation(model)
  if json {
    println(@json.to_json(info).stringify())
  } else {
    println(
      "\{info.framework_type} model for \{info.soc_version}, ATC \{info.atc_version}",
    )
  }
  if expected is Some(soc) && soc != info.soc_version {
    raise @mtc.InvalidInput(
      "OM target \{info.soc_version} differs from requested \{soc}",
    )
  }
  0
}

///|
async fn inspect_om(
  file : String,
  backend : BackendOptions,
  metadata : String?,
  json : Bool,
) -> Int32 {
  let model = @ascend.inspect(file, settings=backend.ascend_options())
  if metadata is Some(target) {
    @fs.write_text(
      target,
      @json.to_json(model.input_metadata()).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if json {
    println(@json.to_json(model).stringify())
  } else {
    if !model.batches.is_empty() {
      println(
        "Batch sizes \{@json.to_json(model.batches).stringify()} (maximum output shapes and buffer sizes)",
      )
    }
    for (label, ports) in [("input", model.inputs), ("output", model.outputs)] {
      for item in ports {
        let name = @json.to_json(item.name).stringify()
        let raw = if item.raw_name == item.name {
          ""
        } else {
          " (OM \{@json.to_json(item.raw_name).stringify()})"
        }
        println(
          "\{label} \{name} \{item.dtype}\{@json.to_json(item.shape).stringify()} \{item.format} \{item.bytes} bytes\{raw}",
        )
      }
    }
  }
  0
}
