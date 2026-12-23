// SPDX-License-Identifier: Apache-2.0

///|
async fn inspect_sparsity(argv : ArrayView[String]) -> Int32 {
  let (files, args) = graph_files(argv, writable=false)
  let mut source = None
  let mut json = false
  let mut require = false
  for arg in args {
    match arg {
      "--require-sparse" => require = true
      "--json" => json = true
      path if !path.has_prefix("-") && source is None => source = Some(path)
      _ => raise @mtc.InvalidInput(inspect_usage)
    }
  }
  guard source is Some(file) else { raise @mtc.InvalidInput(inspect_usage) }
  let report = load_graph(file, directory?=files.directory).sparsity()
  if json {
    println(@json.to_json(report).stringify())
  } else {
    println("2:4 sparse weights \{report.sparse}/\{report.eligible}")
    for w in report.weights {
      let state = if w.sparse { "sparse" } else { "non-sparse" }
      println(
        "  \{w.name} \{state} axis=\{w.axis} violations=\{w.violations}/\{w.groups}",
      )
    }
    for name, reason in report.skipped {
      println("  \{name} skipped (\{reason})")
    }
  }
  if require && (report.eligible == 0 || report.sparse != report.eligible) {
    1
  } else {
    0
  }
}

///|
async fn edit_weights(
  command : String,
  args : ArrayView[String],
  files : GraphFiles,
) -> Int32 {
  let mut source = None
  let mut target = None
  let mut exclude = None
  let mut seed = None
  let mut limit = None
  let mut verify = false
  let reconstruct = command == "weight-reconstruct"
  for i = 0; i < args.length(); i = i + 1 {
    let flag = args[i]
    match flag {
      "--verify" if command != "weight-strip" => verify = true
      "-o" | "--output" | "--exclude-list" | "--seed" | "--max-bytes" if i + 1 <
        args.length() => {
        let value = args[i + 1]
        guard !value.has_prefix("-") && !value.is_blank() else {
          raise @mtc.InvalidInput("missing value for \{flag}")
        }
        match flag {
          "-o" | "--output" if target is None => target = Some(value)
          "--exclude-list" if !reconstruct && exclude is None =>
            exclude = Some(value)
          "--seed" if reconstruct && seed is None => {
            let n = @string.parse_uint(value) catch {
              _ =>
                raise @mtc.InvalidInput(
                  "seed must be a nonnegative 32-bit integer",
                )
            }
            seed = Some(n)
          }
          "--max-bytes" if reconstruct && limit is None =>
            limit = Some(byte_count(value))
          _ => raise @mtc.InvalidInput("unexpected or duplicate \{flag}")
        }
        continue i + 2
      }
      path if !path.has_prefix("-") && source is None => source = Some(path)
      _ => raise @mtc.InvalidInput("invalid \{command} option: \{flag}")
    }
  }
  guard source is Some(file) && target is Some(path) else {
    raise @mtc.InvalidInput(surgeon_usage)
  }
  let model = load_graph(file, directory?=files.directory)
  let omit = []
  if exclude is Some(exclusions) {
    let names = Map([])
    for w in model.info().initializers {
      names[w.name] = true
    }
    for item in @fs.read_text(exclusions).split("\n") {
      let s = item.trim_end().to_owned()
      if s.is_empty() {
        continue
      }
      guard names.contains(s) else {
        raise @mtc.InvalidInput("unknown initializer in exclude list: \{s}")
      }
      omit.push(s)
    }
  }
  let result = match command {
    "weight-strip" => {
      validate_edit(model, verify=false)
      model.strip_weights(exclude=omit)
    }
    "weight-reconstruct" => model.reconstruct_weights(seed?, max_bytes?=limit)
    _ => model.prune(exclude=omit)
  }
  if command != "weight-strip" {
    validate_edit(result, verify~)
  }
  guard command != "weight-strip" || files.external is None else {
    raise @mtc.InvalidInput("external data is unavailable for stripped weights")
  }
  files.save(path, result, verify~)
  match command {
    "weight-strip" =>
      println("saved \{path} stripped=\{result.stripped_weights().length()}")
    "weight-reconstruct" =>
      println(
        "saved \{path} proxy_weights=\{model.stripped_weights().length()}",
      )
    _ => println("saved \{path} with 2:4 pruning for functional tests")
  }
  0
}
