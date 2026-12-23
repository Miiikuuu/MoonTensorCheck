// SPDX-License-Identifier: Apache-2.0

///|
// Only block-style YAML needs the optional parser. SafeLoader refuses
// arbitrary object constructors. Reject duplicate mapping keys as in JSON.
let plugin_yaml_reader =
  #|import json
  #|import sys
  #|import yaml
  #|
  #|class Reader(yaml.SafeLoader):
  #|    def construct_mapping(self, node, deep=False):
  #|        result = super().construct_mapping(node, deep=deep)
  #|        if len(node.value) != len(result):
  #|            raise ValueError("Duplicate YAML key")
  #|        return result
  #|
  #|with open(sys.argv[1], encoding="utf-8") as stream:
  #|    docs = list(yaml.load_all(stream, Loader=Reader))
  #|print(json.dumps(docs, allow_nan=False))

///|
// This adapter is only used on explicit request. The model is embedded
// before invoking hooks. The model itself cannot select any Python file.
let plugin_python_hooks =
  #|import contextlib
  #|import importlib.util
  #|import json
  #|from pathlib import Path
  #|import sys
  #|
  #|import onnx
  #|import onnx_graphsurgeon as gs
  #|
  #|def json_value(value):
  #|    if isinstance(value, bytes):
  #|        return value.decode("utf-8")
  #|    if hasattr(value, "tolist"):
  #|        return value.tolist()
  #|    raise TypeError(f"Unsupported plugin attribute {type(value)}")
  #|
  #|def load(path, index):
  #|    spec = importlib.util.spec_from_file_location(f"mtc_pattern_{index}", path)
  #|    module = importlib.util.module_from_spec(spec)
  #|    sys.modules[spec.name] = module
  #|    sys.path.insert(0, str(Path(path).parent))
  #|    try:
  #|        spec.loader.exec_module(module)
  #|    finally:
  #|        sys.path.pop(0)
  #|    return module
  #|
  #|root = Path(sys.argv[1])
  #|request = json.loads((root / "request.json").read_text(encoding="utf-8"))
  #|source = onnx.load(root / "source.onnx", load_external_data=False)
  #|result = []
  #|graph = None
  #|with contextlib.redirect_stdout(sys.stderr):
  #|    for index, (name, path) in enumerate(request["scripts"].items()):
  #|        plugin = load(path, index)
  #|        if request["mode"] == "match":
  #|            info = plugin.get_plugin_metadata()
  #|            if info["name"] != name:
  #|                raise ValueError(f"Plugin name must match its directory: {name}")
  #|            matches = plugin.get_matching_subgraphs(gs.import_onnx(source)) or []
  #|            result.append({"name": name, "op": info["op"], "instances": list(matches)})
  #|        elif hasattr(plugin, "replace_with_plugin"):
  #|            if graph is None:
  #|                graph = gs.import_onnx(source)
  #|            item = next(p for p in request["config"] if p["name"] == name)
  #|            for match in item["instances"]:
  #|                edges = graph.tensors(check_duplicates=True)
  #|                ok = plugin.replace_with_plugin(
  #|                    graph=graph,
  #|                    input_tensors=[edges[t] for t in match["inputs"]],
  #|                    output_tensors=[edges[t] for t in match["outputs"]],
  #|                    attrs=match.get("attributes") or None,
  #|                    op=item["op"],
  #|                )
  #|                if not ok:
  #|                    raise ValueError(f"Replacement failed for {name}")
  #|            result.append(name)
  #|    if graph is not None:
  #|        updated = gs.export_onnx(graph.cleanup().toposort())
  #|        updated.ir_version = source.ir_version
  #|        onnx.save(updated, root / "changed.onnx")
  #|print(json.dumps(result, default=json_value, allow_nan=False))

///|
async fn plugin_python(code : String, path : String) -> String {
  let python = @env.get_env_var("MTC_PYTHON").unwrap_or("python")
  let result = @process.run(
    python,
    ["-I", "-B", "-c", code, path],
    stdin=Empty,
    stdout=Collect,
    stderr=Collect,
    cancel_handler=@process.hard_cancel(),
  )
  guard result.exit_code == 0 else {
    raise @mtc.InvalidInput(
      "plugin adapter failed: \{@utf8.decode_lossy(result.stderr_binary())}",
    )
  }
  @utf8.decode_lossy(result.stdout_binary())
}

///|
async fn read_plugin_config(path : String) -> Array[@plugin.Replacement] {
  let text = @fs.read_text(path)
  let first = text.trim()
  if first.is_empty() ||
    first.has_prefix("[") ||
    first.has_prefix("{") ||
    path.to_lower().has_suffix(".json") {
    return @plugin.parse_config(text)
  }
  @plugin.parse_config(plugin_python(plugin_yaml_reader, path))
}

///|
async fn python_patterns(
  source : @onnx.Model,
  scripts : Map[String, String],
) -> Array[@plugin.Replacement] {
  if scripts.is_empty() {
    return []
  }
  let dir = @fs.tmpdir(prefix="mtc-plugin")
  defer @fs.remove(dir, recursive=true, allow_missing=true)
  let request : Json = { "mode": "match", "scripts": @json.to_json(scripts) }
  @fs.write_binary(
    dir + "/source.onnx",
    source.serialize(),
    create_mode=CreateNew,
  )
  @fs.write_text(
    dir + "/request.json",
    request.stringify(),
    create_mode=CreateNew,
  )
  @plugin.parse_config(plugin_python(plugin_python_hooks, dir))
}

///|
async fn apply_plugins(
  source : @onnx.Model,
  config : Array[@plugin.Replacement],
  scripts : Map[String, String],
) -> @onnx.Model {
  // Check the whole selection for overlapping instances before calling
  // a custom replacement. Native edits are performed in a single batch.
  let edited = @plugin.replace(source, config)
  let active = Map([])
  for p in config {
    if !p.instances.is_empty() && scripts.get(p.name) is Some(path) {
      active[p.name] = path
    }
  }
  if active.is_empty() {
    return edited
  }
  let dir = @fs.tmpdir(prefix="mtc-plugin")
  defer @fs.remove(dir, recursive=true, allow_missing=true)
  let request : Json = {
    "mode": "replace",
    "scripts": @json.to_json(active),
    "config": @json.to_json(config),
  }
  @fs.write_binary(
    dir + "/source.onnx",
    source.serialize(),
    create_mode=CreateNew,
  )
  @fs.write_text(
    dir + "/request.json",
    request.stringify(),
    create_mode=CreateNew,
  )
  let text = plugin_python(plugin_python_hooks, dir)
  let replaced : Array[String] = @json.from_json(@json.parse(text))
  if replaced.is_empty() {
    return edited
  }
  let changed = @onnx.parse(@fs.read_binary(dir + "/changed.onnx"))
  let remaining = config.filter(p => !replaced.contains(p.name))
  let result = @plugin.replace(changed, remaining).toposort()
  guard result.info().outputs.map(p => p.name) ==
    source.info().outputs.map(p => p.name) else {
    raise @mtc.InvalidInput("a replacement hook changed graph output names")
  }
  result
}
