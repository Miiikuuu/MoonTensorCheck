// SPDX-License-Identifier: Apache-2.0

///|
let inspect_usage =
  #|Usage: moontensorcheck inspect data FILE [--all] [--histogram] [--show-values] [--num-items N] [--json]
  #|       moontensorcheck inspect runtime [--cuda | --trt | --rtx] [--json]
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
  #|  Inspect the first iteration of each runner. --all includes every sample.
  #|  --histogram shows ten bins over finite values. --show-values previews
  #|  the first 16 elements by default. --num-items -1 prints every value.

///|
async fn inspect_command(args : ArrayView[String]) -> Int32 {
  if !args.is_empty() && args[0] is ("tactics" | "diff-tactics") {
    return inspect_tactics(args)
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
      tail.contains("--combine-tensor-info") ||
      (tail.length() > 0 && engine_path(tail[0]))
    ) {
    return inspect_trt("model", tail)
  }
  if args is ["runtime"] || args is ["runtime", "--json"] {
    let runtime = @onnxrt.runtime()
    if args.length() == 2 {
      println(@json.to_json(runtime).stringify())
    } else {
      println("ONNX Runtime \{runtime.version}")
      for provider in runtime.providers {
        println("  \{provider}")
      }
    }
    return 0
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
  let mut path = None
  let mut json = false
  let mut all = false
  let mut show = false
  let mut histogram = false
  let mut limit = None
  for i = 1; i < args.length(); i = i + 1 {
    match args[i] {
      "--json" => json = true
      "--all" => all = true
      "--histogram" => histogram = true
      "--show-values" => show = true
      "--num-items" => {
        limit = Some(integer_option(args, i, limit))
        continue i + 2
      }
      x if x.has_prefix("-") || path is Some(_) =>
        raise @mtc.InvalidInput(inspect_usage)
      x => path = Some(x)
    }
  }
  guard path is Some(file) else { raise @mtc.InvalidInput(inspect_usage) }
  let dataset = load_data(file)
  let num_items = if show && limit is None { Some(16) } else { limit }
  let result = @mtc.inspect_data(dataset, all~, histogram~, num_items?)
  if json {
    println(@json.to_json(result).stringify())
    return 0
  }
  println(
    "\{result.kind} runners=\{result.runner_count} iterations=\{result.iteration_count}",
  )
  for row in result.samples {
    let runner = row.runner
      .map(name => " runner=\{@json.to_json(name).stringify()}")
      .unwrap_or("")
    let runtime = row.runtime.map(s => " runtime=\{s}s").unwrap_or("")
    println("iteration=\{row.iteration}\{runner}\{runtime}")
    for t in row.tensors {
      let name = @json.to_json(t.name).stringify()
      println(
        "  \{name} \{t.dtype}\{@json.to_json(t.shape).stringify()} finite=\{t.finite}/\{t.count} NaN=\{t.nan_count} +Inf=\{t.positive_inf} -Inf=\{t.negative_inf}",
      )
      if t.minimum is Some(lo) && t.maximum is Some(hi) && t.mean is Some(mean) {
        println("    min=\{lo} max=\{hi} mean=\{mean}")
      }
      if t.histogram is Some(counts) {
        println("    histogram=\{@json.to_json(counts).stringify()}")
      }
      if t.values is Some(xs) {
        println("    values=\{@json.to_json(xs).stringify()}")
      }
    }
  }
  0
}
