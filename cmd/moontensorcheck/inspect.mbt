// SPDX-License-Identifier: Apache-2.0

///|
let inspect_usage =
  #|Usage: moontensorcheck inspect data FILE|DIR [-a] [--histogram] [-s] [-n N] [--line-width N] [--json]
  #|       moontensorcheck inspect runtime [--cuda | --trt | --rtx | --ascend] [--json]
  #|       moontensorcheck inspect runtime --providers EP... [--verify [--device N]] [--json]
  #|       moontensorcheck inspect board --ascend --npu-id N [--chip-id N] [--require-healthy] [--json]
  #|       moontensorcheck inspect model MODEL.om [--device N] [--ascend-raw-names] [--json] [--save-input-metadata FILE]
  #|       moontensorcheck inspect model MODEL.om --atc [--soc-version SOC | --npu-id N [--chip-id N]] [--json]
  #|       moontensorcheck inspect model MODEL.engine [--show layers] [--combine-tensor-info FILE] [--save-visual FILE.html] [--json]
  #|       moontensorcheck inspect model LAYERS.json --trt --show layers --combine-tensor-info FILE [--json]
  #|       moontensorcheck inspect model MODEL.onnx|REPORT.json --trt --save-visual FILE.html [--json]
  #|       moontensorcheck inspect tactics REPLAY.json [--json]
  #|       moontensorcheck inspect diff-tactics --good PATH --bad PATH [--json]
  #|       moontensorcheck inspect capability MODEL.onnx [--json]
  #|       moontensorcheck inspect sparsity MODEL.onnx [--require-sparse] [--json]
  #|       moontensorcheck inspect model MODEL.onnx [--graph] [--json] [--save-input-metadata FILE]
  #|       moontensorcheck inspect model --pyt TRUSTED_MODEL.py [--json]
  #|       moontensorcheck inspect model --tf TRUSTED_MODEL.pb [--json]
  #|  Inspect data, input or run directories, and saved accuracy reports.
  #|  -a, --all includes every sample. The default is the first of each series.
  #|  -s, --show-values and -n, --num-items N apply to tensor data only.
  #|  --histogram shows ten bins over finite values. --show-values previews
  #|  the first 16 elements by default. --num-items -1 prints every value.
  #|  --line-width N wraps text previews. -1 keeps one line per tensor.

///|
async fn inspect_command(args : ArrayView[String]) -> Int32 {
  if args is ["board", .. rest] &&
    !rest.contains("-h") &&
    !rest.contains("--help") {
    return inspect_ascend_board(rest)
  }
  if !args.is_empty() && args[0] is ("tactics" | "diff-tactics") {
    return inspect_tactics(args)
  }
  if args is ["runtime", .. flags] && flags.contains("--ascend") {
    guard flags is ["--ascend"] ||
      flags is ["--ascend", "--json"] ||
      flags is ["--json", "--ascend"] else {
      raise @mtc.InvalidInput(inspect_usage)
    }
    let info = @ascend.runtime()
    if flags.contains("--json") {
      println(@json.to_json(info).stringify())
    } else {
      println("AscendCL \{info.soc} devices \{info.device_count}")
    }
    return 0
  }
  if args is ["runtime", .. flags] && flags.contains("--cuda") {
    guard flags is ["--cuda"] ||
      flags is ["--cuda", "--json"] ||
      flags is ["--json", "--cuda"] else {
      raise @mtc.InvalidInput(inspect_usage)
    }
    let info = @cuda.runtime()
    if flags.contains("--json") {
      println(@json.to_json(info).stringify())
    } else {
      println(
        "CUDA runtime \{info.runtime_version} driver API \{info.driver_version} devices \{info.device_count}",
      )
    }
    return 0
  }
  if args is [action, .. tail] &&
    action is ("runtime" | "model") &&
    (
      tail.contains("--rtx") ||
      tail.contains("--tensorrt-rtx") ||
      (action == "model" && tail.length() > 0 && rtx_path(tail[0]))
    ) {
    return rtx_command(action, tail)
  }
  if args is ["capability", .. tail] {
    return inspect_trt("capability", tail)
  }
  if args is ["runtime", .. tail] && tail.contains("--trt") {
    return inspect_trt("runtime", tail)
  }
  if args is ["model", .. tail] &&
    (
      tail.contains("--trt") ||
      tail.contains("--display-as") ||
      tail.contains("--convert-to") ||
      tail.contains("--combine-tensor-info") ||
      (tail.length() > 0 && engine_path(tail[0]))
    ) {
    return inspect_trt("model", tail)
  }
  if args is ["runtime", .. flags] {
    return inspect_ort_runtime(flags)
  }
  if args is ["model", .. tail] {
    return inspect_model(tail)
  }
  if args is ["sparsity", .. tail] &&
    !args.contains("-h") &&
    !args.contains("--help") {
    return inspect_sparsity(tail)
  }
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(inspect_usage)
    return 0
  }
  guard args[0] == "data" else { raise @mtc.InvalidInput(inspect_usage) }
  inspect_data_command(args)
}

///|
fn inspect_ort_runtime(args : ArrayView[String]) -> Int32 raise @mtc.InputError {
  let backend = BackendOptions::new()
  let mut json = false
  let mut verify = false
  for i = 0; i < args.length(); {
    match args[i] {
      "--json" if !json => {
        json = true
        continue i + 1
      }
      "--verify" if !verify => {
        verify = true
        continue i + 1
      }
      "--providers" | "--execution-providers" | "--device" =>
        continue backend.consume(args, i)
      _ => raise @mtc.InvalidInput(inspect_usage)
    }
  }
  guard (!verify || !backend.priority.is_empty()) &&
    (backend.device is None || verify) else {
    raise @mtc.InvalidInput(
      "use --providers with --verify to check registration on a device",
    )
  }
  let settings = backend.options()
  let runtime = @onnxrt.runtime(settings~, verify~)
  let selected = if backend.priority.is_empty() {
    None
  } else {
    Some(settings.resolve_providers(runtime.providers[:]))
  }
  if json {
    let doc = @json.to_json(runtime)
    if selected is Some(names) && doc is Object(fields) {
      fields["selected_providers"] = @json.to_json(names)
      if verify {
        fields["registration_checked"] = @json.to_json(true)
        fields["device_id"] = @json.to_json(backend.device.unwrap_or(0))
      }
    }
    println(doc.stringify())
  } else {
    println("ONNX Runtime \{runtime.version}")
    for provider in runtime.providers {
      println("  \{provider}")
    }
    if selected is Some(names) {
      println("Priority: \{names.join(" > ")}")
      if verify {
        println("Provider registration succeeded")
      }
    }
  }
  0
}
