// SPDX-License-Identifier: Apache-2.0

///|
let debug_usage =
  #|Usage: moontensorcheck debug repeat --until COUNT|good|bad [options] --check PROGRAM [ARGS...]
  #|       moontensorcheck debug reduce MODEL.onnx -o BAD.onnx [--min-good GOOD.onnx] --check PROGRAM [ARGS...]
  #|       moontensorcheck debug build MODEL.onnx --until COUNT|good|bad [--save-tactics FILE] --check PROGRAM [ARGS...]
  #|       moontensorcheck debug precision MODEL.onnx --fp16 [-o PASS.engine] --check PROGRAM [ARGS...]
  #|  --check is last. Arguments are passed directly, without shell expansion.
  #|  {iteration} is the zero-based iteration. {model} is the temporary model or engine.
  #|  --interactive                 Read p/f verdicts instead of running a command
  #|  --fail-code CODE...           Count only these exit codes as failures
  #|  --ignore-fail-code CODE...    Always accept these exit codes
  #|  --fail-regex PATTERN...       Match combined stdout and stderr
  #|  --timeout-ms N                Cancel a check after N milliseconds (status 124)
  #|  --max-iterations N            Limit repeat attempts (default 100000)
  #|  --show-output | --hide-fail-output   Control child output on stderr
  #|  --artifacts FILE... --art-dir DIR    Sort new files into good and bad
  #|  --iter-info FILE              Write the current iteration for the child
  #|  --load-debug-replay FILE      Reuse prior iteration results
  #|  --save-debug-replay FILE      Persist results and a _skip_current checkpoint
  #|  --mode bisect|linear          Subgraph or precision search (default bisect)
  #|  --direction forward|reverse   Mark eligible layers from the inputs or outputs
  #|  --precision float32|float16   Target precision (default float32)
  #|  build and precision accept TensorRT builder flags. See docs/TENSORRT.md.
  #|  -o FILE                       Save the last build or the rechecked passing engine
  #|  --no-reduce-inputs | --no-reduce-outputs   Fix one graph boundary
  #|  --no-shape-inference          Use only the model's tensor annotations
  #|  --no-onnxruntime-shape-inference  Infer shapes in reduce with Python onnx
  #|  --external-data-dir DIR       Read relative external weights from DIR
  #|  --iter-artifact PATH          Temporary polygraphy_debug.onnx or .engine
  #|  --no-remove-intermediate      Keep a final copy of the candidate
  #|  --json                        Print the iteration summary as JSON

///|
priv struct DebugArgs {
  command : Array[String]
  flags : Map[String, Bool]
  values : Map[String, String]
  fail_codes : Array[Int32]
  ignore_codes : Array[Int32]
  regex : Array[String]
  artifacts : Array[String]
  source : String?
}

///|
fn debug_alias(arg : String) -> String {
  match arg {
    "--check-inference" => "--check"
    "--fail-returncode" => "--fail-code"
    "--ignore-fail-returncode" => "--ignore-fail-code"
    "--artifacts-dir" => "--art-dir"
    "--iteration-info" => "--iter-info"
    "--intermediate-artifact" => "--iter-artifact"
    "--minimal-good" => "--min-good"
    "--output" => "-o"
    "--dir" => "--direction"
    "-p" => "--precision"
    _ => arg
  }
}

///|
fn parse_debug(
  argv : ArrayView[String],
  mode : String,
) -> DebugArgs raise @mtc.InputError {
  let flags = Map([])
  let values = Map([])
  let mut source = None
  let mut command = []
  let fail_codes = []
  let ignore_codes = []
  let regex = []
  let artifacts = []
  for i = 0; i < argv.length(); i = i + 1 {
    let arg = debug_alias(argv[i])
    if arg == "--check" {
      guard i + 1 < argv.length() else {
        raise @mtc.InvalidInput("--check requires a command")
      }
      command = argv[i + 1:].to_owned()
      break
    }
    let allowed = match arg {
      "--until" | "--max-iterations" => mode is ("repeat" | "build")
      "--mode" => mode is ("reduce" | "precision")
      "--no-reduce-inputs"
      | "--no-reduce-outputs"
      | "--no-shape-inference"
      | "--no-onnxruntime-shape-inference"
      | "--min-good" => mode == "reduce"
      "--direction" | "--precision" => mode == "precision"
      "--iter-artifact"
      | "--no-remove-intermediate"
      | "-o"
      | "--external-data-dir" => mode != "repeat"
      "--save-debug-replay" | "--load-debug-replay" => mode != "build"
      _ => true
    }
    if !allowed {
      raise @mtc.InvalidInput("unexpected option: \{arg}")
    }
    match arg {
      "--no-shape-inference" | "--no-onnxruntime-shape-inference" => {
        guard !flags.contains("--no-shape-inference") &&
          !flags.contains("--no-onnxruntime-shape-inference") else {
          raise @mtc.InvalidInput("choose one shape inference mode")
        }
        flags[arg] = true
      }
      "--no-reduce-inputs"
      | "--no-reduce-outputs"
      | "--no-remove-intermediate"
      | "--json"
      | "--interactive"
      | "--show-output"
      | "--hide-fail-output" => flags[arg] = true
      "-o"
      | "--mode"
      | "--direction"
      | "--precision"
      | "--until"
      | "--max-iterations"
      | "--timeout-ms"
      | "--min-good"
      | "--external-data-dir"
      | "--art-dir"
      | "--iter-artifact"
      | "--iter-info"
      | "--load-debug-replay"
      | "--save-debug-replay" => {
        guard !values.contains(arg) &&
          i + 1 < argv.length() &&
          !argv[i + 1].is_blank() &&
          !argv[i + 1].has_prefix("-") else {
          raise @mtc.InvalidInput("duplicate or missing value for \{arg}")
        }
        values[arg] = argv[i + 1]
        continue i + 2
      }
      "--artifacts" | "--fail-code" | "--ignore-fail-code" | "--fail-regex" => {
        let end = list_end(argv, i + 1)
        guard end > i + 1 else {
          raise @mtc.InvalidInput("missing value for \{arg}")
        }
        for value in argv[i + 1:end] {
          match arg {
            "--artifacts" => artifacts.push(value)
            "--fail-regex" => regex.push(value)
            _ => {
              let code = @string.parse_int(value) catch {
                _ => raise @mtc.InvalidInput("expected an integer exit code")
              }
              if arg == "--fail-code" {
                fail_codes.push(code)
              } else {
                ignore_codes.push(code)
              }
            }
          }
        }
        continue end
      }
      path if mode != "repeat" && !path.has_prefix("-") && source is None =>
        source = Some(path)
      _ => raise @mtc.InvalidInput("unexpected debug argument: \{arg}")
    }
  }
  guard command.is_empty() == flags.contains("--interactive") else {
    raise @mtc.InvalidInput("supply --check PROGRAM [ARGS...] or --interactive")
  }
  {
    command,
    flags,
    values,
    fail_codes,
    ignore_codes,
    regex,
    artifacts,
    source,
  }
}

///|
fn DebugArgs::integer(
  self : DebugArgs,
  flag : String,
) -> Int32? raise @mtc.InputError {
  guard self.values.get(flag) is Some(value) else { return None }
  let n = @string.parse_int(value) catch {
    _ => raise @mtc.InvalidInput("invalid integer for \{flag}")
  }
  guard n > 0 else {
    raise @mtc.InvalidInput("expected positive integer for \{flag}")
  }
  Some(n)
}

///|
async fn DebugArgs::session(
  self : DebugArgs,
  candidate : String?,
  reserved~ : ArrayView[String] = [],
) -> @debugger.Session {
  let check = @debugger.check(
    self.command,
    fail_codes=self.fail_codes,
    ignore_codes=self.ignore_codes,
    fail_regex=self.regex,
    timeout_ms?=self.integer("--timeout-ms"),
    show_output=self.flags.contains("--show-output"),
    hide_failure=self.flags.contains("--hide-fail-output"),
  )
  @debugger.session(
    check,
    candidate?,
    reserved~,
    iter_info?=self.values.get("--iter-info"),
    save_replay?=self.values.get("--save-debug-replay"),
    load_replay?=self.values.get("--load-debug-replay"),
    artifacts=self.artifacts,
    art_dir?=self.values.get("--art-dir"),
  )
}

///|
async fn DebugArgs::reduce(self : DebugArgs) -> @debugger.Summary {
  guard self.source is Some(source) && self.values.get("-o") is Some(out) else {
    raise @mtc.InvalidInput("debug reduce requires MODEL.onnx -o BAD.onnx")
  }
  let mode = self.values.get("--mode").unwrap_or("bisect")
  guard mode is ("bisect" | "linear") else {
    raise @mtc.InvalidInput("--mode expects bisect or linear")
  }
  let good = self.values.get("--min-good")
  let candidate = self.values
    .get("--iter-artifact")
    .unwrap_or("polygraphy_debug.onnx")
  let reserved = [out]
  if good is Some(path) {
    reserved.push(path)
  }
  let session = self.session(Some(candidate), reserved~)
  let graph = load_graph(
    source,
    directory?=self.values.get("--external-data-dir"),
  )
  let ports = graph_ports(graph)
  let model = if self.flags.contains("--no-onnxruntime-shape-inference") {
    infer_static_graph(graph)
  } else if !self.flags.contains("--no-shape-inference") &&
    graph.layer_outputs().any(k => !ports.contains(k) || ports[k].shape is None) {
    infer_graph(graph)
  } else {
    graph
  }
  let result = session.reduce(
    model,
    linear=mode == "linear",
    keep_inputs=self.flags.contains("--no-reduce-inputs"),
    keep_outputs=self.flags.contains("--no-reduce-outputs"),
    find_good=good is Some(_),
  )
  let data = result.failing.serialize()
  @fs.write_binary(out, data, create_mode=CreateNew)
  errdefer @fs.remove(out, allow_missing=true)
  if self.flags.contains("--no-remove-intermediate") {
    @fs.write_binary(candidate, data, create_mode=CreateNew)
  }
  if good is Some(path) {
    if result.passing is Some(nearby) {
      @fs.write_binary(path, nearby.serialize(), create_mode=CreateNew)
    } else {
      @stdio.stderr.text.write("no passing candidate found\n")
    }
  }
  if !self.flags.contains("--json") {
    println(
      "saved \{out} nodes=\{result.failing.info().nodes.length()}/\{graph.info().nodes.length()}",
    )
  }
  result.summary
}

///|
async fn debug_command(args : ArrayView[String]) -> Int32 {
  if args.is_empty() ||
    args[0] is ("--help" | "-h") ||
    (args.length() > 1 && args[1] is ("--help" | "-h")) {
    println(debug_usage)
    return 0
  }
  if args[0] is ("build" | "precision") {
    return debug_trt(args[0], args[1:])
  }
  guard args[0] is ("repeat" | "reduce") else {
    raise @mtc.InvalidInput(debug_usage)
  }
  let reduce = args[0] == "reduce"
  let options = parse_debug(args[1:], args[0])
  let summary = if reduce {
    options.reduce()
  } else {
    guard options.values.get("--until") is Some(until) else {
      raise @mtc.InvalidInput("debug repeat requires --until COUNT|good|bad")
    }
    options
    .session(None)
    .repeat(until, limit?=options.integer("--max-iterations"))
  }
  options.display(summary)
  0
}

///|
fn DebugArgs::display(
  self : DebugArgs,
  summary : @debugger.Summary,
  extra~ : Map[String, Json] = {},
) -> Unit {
  if self.flags.contains("--json") {
    let result = @json.to_json(summary)
    if result is Object(fields) {
      for key, value in extra {
        fields[key] = value
      }
    }
    println(result.stringify())
  } else {
    for key, value in extra {
      println("\{key}=\{value.stringify()}")
    }
    println(
      "iterations=\{summary.iterations} passed=\{summary.passed} failed=\{summary.failed} replayed=\{summary.replayed}",
    )
  }
}
