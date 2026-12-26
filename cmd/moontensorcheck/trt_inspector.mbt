// SPDX-License-Identifier: Apache-2.0

///|
async fn check_inspector_paths(targets : ArrayView[String?]) -> Unit {
  let seen = Map([])
  for target in targets {
    if target is Some(path) {
      let key = @path.Path(path).resolve().to_string()
      guard !path.is_blank() && !seen.contains(key) && !@fs.exists(path) else {
        raise @mtc.InvalidInput(
          "TensorRT destination already exists or conflicts: \{path}",
        )
      }
      seen[key] = true
    }
  }
}

///|
async fn save_trt_inspection(
  report : Json,
  metadata : String?,
  dump : String?,
  visual : String?,
) -> Unit {
  // Validate the whole view before creating any of the requested outputs.
  let html = visual.map(_ => @trt.visualize(report))
  let created = []
  errdefer (for path in created {
    @fs.remove(path, allow_missing=true)
  })
  if metadata is Some(path) {
    let inputs = @mtc.parse_metadata(report.stringify())
    @fs.write_text(
      path,
      @json.to_json(inputs).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
    created.push(path)
  }
  if dump is Some(path) {
    guard report is Object(fields) && fields.get("inspector") is Some(info) else {
      raise @mtc.InvalidInput("missing TensorRT layer inspector")
    }
    @fs.write_text(path, info.stringify(indent=2) + "\n", create_mode=CreateNew)
    created.push(path)
  }
  if visual is Some(path) && html is Some(text) {
    @fs.write_text(path, text, create_mode=CreateNew)
  }
}

///|
// Accept the layer-only --save-layer-info document or an earlier full report.
// Do not send saved JSON through the engine loader.
async fn read_trt_inspector(path : String, allow_network~ : Bool) -> Json {
  let doc = @json.parse(
    @fs.read_text(path),
    preserve_number_repr=true,
    reject_duplicate_keys=true,
  ) catch {
    e => raise @mtc.InvalidInput("invalid TensorRT inspector JSON: \{e}")
  }
  guard doc is Object(fields) else {
    raise @mtc.InvalidInput("expected a TensorRT inspector object")
  }
  if fields.contains("layers") {
    guard allow_network &&
      !fields.contains("Layers") &&
      !fields.contains("inspector") else {
      raise @mtc.InvalidInput(
        "expected a detailed engine inspector, found network layers",
      )
    }
    doc
  } else if fields.contains("Layers") && !fields.contains("inspector") {
    { "inspector": doc }
  } else if fields.contains("inspector") && !fields.contains("Layers") {
    doc
  } else {
    raise @mtc.InvalidInput("expected one TensorRT inspector in \{path}")
  }
}
