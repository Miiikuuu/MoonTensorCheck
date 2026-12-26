// SPDX-License-Identifier: Apache-2.0

///|
let lint_usage =
  #|Usage: moontensorcheck check lint MODEL.onnx [--static] [--json] [-o REPORT.json]
  #|Check graph structure and run one generated feed by default. Use --static
  #|to check the graph without loading ONNX Runtime. Accepts --load-inputs,
  #|--data-loader-script FILE.py[:FUNC], generation and run provider options.

///|
async fn lint_model(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(lint_usage)
    return 0
  }
  let mut file = None
  let mut out = None
  let mut json = false
  let mut offline = false
  let mut configured = false
  let backend = BackendOptions::new()
  let generation = Generation::new()
  let mut input_script = None
  let inputs = []
  for i = 0; i < args.length(); i = i + 1 {
    let next = backend.consume(args, i)
    if next != i {
      configured = true
      continue next
    }
    let next = generation.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--static" => offline = true
      "--json" => json = true
      "--data-loader-script" => {
        input_script = Some(input_script_option(args, i, input_script))
        continue i + 2
      }
      "--output" | "-o" if out is None && i + 1 < args.length() => {
        out = Some(args[i + 1])
        continue i + 2
      }
      "--load-inputs" if i + 1 < args.length() => {
        inputs.push(args[i + 1])
        continue i + 2
      }
      arg if file is Some(_) || arg.has_prefix("-") =>
        raise @mtc.InvalidInput("invalid lint argument: \{arg}")
      path => file = Some(path)
    }
  }
  guard file is Some(path) &&
    backend.providers.length() <= 1 &&
    (
      input_script is None ||
      (!offline && inputs.is_empty() && generation.is_empty())
    ) &&
    (inputs.is_empty() || generation.is_empty()) &&
    (!offline || (inputs.is_empty() && generation.is_empty() && !configured)) else {
    raise @mtc.InvalidInput(lint_usage)
  }
  let bytes = @fs.read_binary(path)
  let mut report = @onnx.parse(bytes).lint() catch {
    @mtc.InvalidInput(message) => @onnx.load_failure(message)
  }
  if report.passed && !offline {
    let settings = backend.options()
    ignore(@onnxrt.runtime(settings~))
    let runner = @onnxrt.runner(File(path), settings~)
    runner.activate() catch {
      @mtc.InvalidInput(message) => report = report.runtime_failure(message)
    }
    if runner.is_active() {
      defer runner.deactivate()
      let metadata = runner.input_metadata()
      let feed = FeedSource::create(generation, input_script, metadata, inputs)
      defer feed.close()
      for i = 0; ; i = i + 1 {
        let (sample, more) = feed.next(i)
        @mtc.check_inputs(metadata, sample)
        ignore(runner.infer(sample)) catch {
          @mtc.InvalidInput(message) => {
            if feed is Saved(reader) {
              reader.validate_tail()
            }
            report = report.runtime_failure("iteration \{i}: \{message}")
            break
          }
        }
        if !more {
          break
        }
      }
    }
  }
  if out is Some(destination) {
    @fs.write_text(
      destination,
      @json.to_json(report).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
  }
  if json {
    println(@json.to_json(report).stringify())
  } else {
    for entry in report.lint_entries {
      let nodes = @json.to_json(entry.nodes).stringify()
      println("\{entry.level} [\{entry.source}] \{nodes} \{entry.message}")
    }
    println(
      "passing=\{report.summary.passing.length()} failing=\{report.summary.failing.length()} skipped=\{report.summary.skipped.length()}",
    )
    println(if report.passed { "PASS" } else { "FAIL" })
  }
  if report.passed {
    0
  } else {
    1
  }
}
