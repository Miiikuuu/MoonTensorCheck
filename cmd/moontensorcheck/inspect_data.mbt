// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's tools/inspect/subtool/data.py. Summaries
// count every input, even when the display is restricted to the first.

///|
priv enum Inspection {
  Tensors(@mtc.DataSummary)
  Scores(Array[@mtc.AccuracySummary])
}

///|
async fn inspect_file(
  path : String,
  all~ : Bool,
  histogram~ : Bool,
  num_items? : Int32,
  width? : Int32,
) -> Inspection {
  let inspector = @mtc.data_inspector(all~, histogram~, num_items?)
  let directory = @fs.kind(path) == Directory
  let files = iteration_files([path])
  for file in files {
    try {
      guard @fs.kind(file) is Regular else {
        raise @mtc.InvalidInput("expected a regular data file")
      }
      let lower = file.to_lower()
      if lower.has_suffix(".npy") || lower.has_suffix(".npz") {
        inspector.push(Outputs(load(file)))
      } else if index_run_file(file, part=files.length() > 1) is Some(reader) {
        defer reader.close()
        let mut cursor = 0
        while cursor < reader.iteration_count() {
          let batch = reader.read(cursor, max_iterations=128)
          inspector.push(Runs(batch))
          cursor += batch.iteration_count()
        }
      } else {
        match
          @mtc.parse_inspection_bytes(@fs.read_binary(file), feed=directory) {
          Data(data) => inspector.push(data)
          Accuracy(saved) => {
            guard !directory else {
              raise @mtc.InvalidInput(
                "inspect saved accuracy reports as individual files",
              )
            }
            guard !histogram && num_items is None && width is None else {
              raise @mtc.InvalidInput(
                "saved accuracy results contain no tensor values to display",
              )
            }
            return Scores(saved.map(s => @mtc.inspect_accuracy(s, all~)))
          }
        }
      }
    } catch {
      @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{file}: \{msg}")
      e => raise @mtc.InvalidInput("\{file}: \{e}")
    }
  }
  Tensors(inspector.finish())
}

///|
async fn inspect_data_command(args : ArrayView[String]) -> Int32 {
  let mut path = None
  let mut json = false
  let mut all = false
  let mut show = false
  let mut histogram = false
  let mut limit = None
  let mut width = None
  for i = 1; i < args.length(); i = i + 1 {
    match args[i] {
      "--json" => json = true
      "-a" | "--all" => all = true
      "--histogram" => histogram = true
      "-s" | "--show-values" => show = true
      "--line-width" => {
        width = Some(integer_option(args, i, width))
        continue i + 2
      }
      "-n" | "--num-items" => {
        limit = Some(integer_option(args, i, limit))
        continue i + 2
      }
      x if x.has_prefix("-") || path is Some(_) =>
        raise @mtc.InvalidInput(inspect_usage)
      x => path = Some(x)
    }
  }
  guard path is Some(file) else { raise @mtc.InvalidInput(inspect_usage) }
  let num_items = if show && limit is None { Some(16) } else { limit }
  if width is Some(n) && n != -1 && n <= 0 {
    raise @mtc.InvalidInput("--line-width must be positive or -1")
  }
  match inspect_file(file, all~, histogram~, num_items?, width?) {
    Tensors(data) =>
      if json {
        println(@json.to_json(data).stringify())
      } else {
        show_data(data, width.unwrap_or(-1))
      }
    Scores(reports) =>
      if json {
        let doc : Json = {
          "kind": "accuracy",
          "comparisons": @json.to_json(reports),
        }
        println(doc.stringify())
      } else {
        for report in reports {
          show_scores(report)
        }
      }
  }
  0
}

///|
fn show_data(result : @mtc.DataSummary, width : Int32) -> Unit {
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
        show_values(xs, width)
      }
    }
  }
}

///|
// Keep tokens intact even when the requested width is very small.
fn show_values(xs : Array[Double], width : Int32) -> Unit {
  if width < 0 || xs.is_empty() {
    println("    values=\{@json.to_json(xs).stringify()}")
    return
  }
  let line = StringBuilder()
  let prefix = "    values=["
  line.write_string(prefix)
  let mut used = prefix.length()
  for i, x in xs {
    let token = @json.to_json(x).stringify()
    if token.length() + 1 > width - used {
      println(line.to_string())
      line.reset(keep_capacity=true)
      line.write_string("      ")
      used = 6
    }
    line.write_string(token)
    line.write_char(if i + 1 == xs.length() { ']' } else { ',' })
    used += token.length() + 1
  }
  println(line.to_string())
}

///|
fn show_scores(report : @mtc.AccuracySummary) -> Unit {
  println("aggregation=\{report.aggregation} passed=\{report.passed}")
  for pair in report.pairs {
    let a = @json.to_json(pair.reference).stringify()
    let b = @json.to_json(pair.actual).stringify()
    println(
      "\{a} vs. \{b} | \{pair.matched}/\{pair.total} iteration(s) matched | passed=\{pair.passed}",
    )
    for row in pair.iterations {
      println("  iteration=\{row.iteration}")
      for score in row.outputs {
        let name = @json.to_json(score.name).stringify()
        let verdict = if score.passed { "PASSED" } else { "FAILED" }
        let parts = [name, verdict]
        if score.metric is Some(m) {
          let field = match m.metric {
            "cosine" => "cosine_similarity"
            "l2" => "l2_norm"
            metric => metric
          }
          parts.push("\{field}=\{m.value} threshold=\{m.threshold}")
        } else if score.summary is Some(s) {
          parts.push("\{s.check_error_stat} atol=\{s.atol} rtol=\{s.rtol}")
          for stat, (a, r) in s.values {
            parts.push("\{stat}_absdiff=\{a} \{stat}_reldiff=\{r}")
          }
        }
        println("    " + parts.join(" | "))
      }
    }
    if pair.averages is Some(averages) {
      show_averages(averages)
    }
  }
}
