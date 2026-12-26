// SPDX-License-Identifier: Apache-2.0

///|
fn om_path(path : String) -> Bool {
  path.to_lower().has_suffix(".om")
}

///|
fn BackendOptions::ascend_options(
  self : BackendOptions,
) -> @ascend.Options raise @mtc.InputError {
  @ascend.options(device?=self.device, raw_names=self.raw_om_names)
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
