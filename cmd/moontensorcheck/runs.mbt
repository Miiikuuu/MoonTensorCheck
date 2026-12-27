// SPDX-License-Identifier: Apache-2.0

///|
priv enum RunChecks {
  ValidateOnly
  CompareOnly
  ValidateAndCompare
}

///|
priv struct RunOptions {
  sources : Array[String]
  postprocess : Postprocess?
  scripts : OutputScripts
  checks : RunChecks
  pairs : Array[(Int32, Int32)]
  fail_fast : Bool
  check_average : Bool?
  save_accuracy : String?
  recheck : Bool
}

///|
// Python sorts paths by Unicode scalar value. MoonBit String::compare
// compares lengths first and String::lexical_compare uses UTF-16 units.
fn compare_paths(a : String, b : String) -> Int32 {
  let left = a.iter()
  let right = b.iter()
  while left.next() is Some(x) {
    guard right.next() is Some(y) else { return 1 }
    if x != y {
      return x.compare(y)
    }
  }
  if right.next() is Some(_) {
    -1
  } else {
    0
  }
}

///|
async fn iteration_files(
  paths : ArrayView[String],
  arrays~ : Bool = false,
) -> Array[String] {
  let files = []
  for path in paths {
    if @fs.kind(path) == Directory {
      let start = files.length()
      let names = @fs.readdir(path, include_hidden=false).filter(name => {
        if arrays {
          let lower = name.to_lower()
          lower.has_suffix(".json") ||
          lower.has_suffix(".npy") ||
          lower.has_suffix(".npz")
        } else {
          name.has_suffix(".json")
        }
      })
      names.sort_by(compare_paths)
      for name in names {
        files.push("\{path}/\{name}")
      }
      guard start < files.length() else {
        let kind = if arrays { "JSON, NPY or NPZ" } else { "JSON" }
        raise @mtc.InvalidInput("\{path}: no \{kind} iteration files")
      }
    } else {
      files.push(path)
    }
  }
  files
}

///|
async fn[T] read_runs(
  sources : ArrayView[String],
  stream : @mtc.RunStream[T],
  plots? : PlotCapture,
) -> T {
  let files = iteration_files(sources)
  for i, path in files {
    let proceed = try {
      guard @fs.kind(path) == Regular else {
        raise @mtc.InvalidInput("expected a regular run file")
      }
      if index_run_file(path, part=files.length() > 1) is Some(reader) {
        defer reader.close()
        push_indexed(reader, stream, plots?, more=i + 1 < files.length())
      } else {
        let batch = @mtc.parse_runs_bytes(@fs.read_binary(path))
        let more = stream.push(batch, more=i + 1 < files.length())
        if plots is Some(writer) {
          writer.flush(runs=batch)
        }
        more
      }
    } catch {
      @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
      e => raise @mtc.InvalidInput("\{path}: \{e}")
    }
    if !proceed {
      break
    }
  }
  stream.finish()
}

///|
async fn process_runs(options : Options, mode : RunOptions) -> Int32 {
  mode.scripts.warn()
  if mode.checks is ValidateOnly {
    let stream = new_validation_stream(options, mode)
    let report = read_runs(mode.sources, stream, plots?=options.plots)
    return finish_validation(options, report)
  }
  if mode.checks is ValidateAndCompare {
    let stream = new_evaluation_stream(options, mode)
    let result = read_runs(mode.sources, stream, plots?=options.plots)
    return finish_evaluation(options, mode, result)
  }
  let report = if mode.recheck {
    let saved = @mtc.parse_accuracy(@fs.read_text(options.reference)) catch {
      @mtc.InvalidInput(msg) =>
        raise @mtc.InvalidInput("\{options.reference}: \{msg}")
      e => raise @mtc.InvalidInput("\{options.reference}: \{e}")
    }
    recheck_saved(options, mode, saved)
  } else {
    let stream = new_accuracy_stream(options, mode)
    read_runs(mode.sources, stream, plots?=options.plots)
  }
  finish_accuracy(options, mode, report)
}

///|
fn recheck_saved(
  options : Options,
  mode : RunOptions,
  saved : ArrayView[@mtc.SavedAccuracy],
) -> @mtc.AccuracyResults raise @mtc.InputError {
  if mode.scripts.compare is Some(spec) {
    let result = mode.scripts
      .open()
      .reevaluate(saved, check_average?=mode.check_average)
    return @mtc.combine_accuracy([spec.function], [result])
  }
  let names = options.criteria.names
  if names.is_empty() {
    let single = @mtc.reevaluate(
      saved,
      metric?=options.metric,
      threshold?=options.threshold,
      threshold_by_name=options.threshold_by_name,
      check_error_stat?=options.check_error_stat,
      check_error_stat_by_name=options.check_error_stat_by_name,
      atol?=options.atol,
      rtol?=options.rtol,
      atol_by_name=options.atol_by_name,
      rtol_by_name=options.rtol_by_name,
      check_average?=mode.check_average,
    )
    return @mtc.combine_accuracy(["default"], [single])
  }
  let reports = names.map(name => {
    let selected = options.for_criterion(name)
    try {
      if name == "simple" {
        @mtc.reevaluate(
          saved,
          metric="simple",
          check_error_stat?=selected.check_error_stat,
          check_error_stat_by_name=selected.check_error_stat_by_name,
          atol?=selected.atol,
          rtol?=selected.rtol,
          atol_by_name=selected.atol_by_name,
          rtol_by_name=selected.rtol_by_name,
          check_average?=mode.check_average,
        )
      } else {
        @mtc.reevaluate(
          saved,
          metric?=selected.metric,
          threshold?=selected.threshold,
          threshold_by_name=selected.threshold_by_name,
          check_average?=mode.check_average,
        )
      }
    } catch {
      @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{name}: \{msg}")
    }
  })
  @mtc.combine_accuracy(names, reports)
}

///|
fn finish_validation(options : Options, report : @mtc.RunValidation) -> Int32 {
  if options.json {
    println(@json.to_json(report).stringify())
  } else {
    show_run_validation(report)
  }
  if report.passed {
    0
  } else {
    1
  }
}

///|
fn show_run_validation(report : @mtc.RunValidation) -> Unit {
  for sample in report.checks {
    let name = @json.to_json(sample.runner).stringify()
    println(
      "runner \{sample.runner_index} \{name} iteration=\{sample.iteration}",
    )
    show_validation_checks(sample.report)
  }
  show_result(report.first_failure)
}

///|
fn new_validation_stream(
  options : Options,
  mode : RunOptions,
) -> @mtc.RunStream[@mtc.RunValidation] {
  mode.prepare(
    @mtc.validation_stream(
      check_nan=options.check_nan,
      check_inf=options.check_inf,
      fail_fast=mode.fail_fast,
    ),
  )
}

///|
fn new_accuracy_stream(
  options : Options,
  mode : RunOptions,
) -> @mtc.RunStream[@mtc.AccuracyResults] raise @mtc.InputError {
  let comparisons = if mode.pairs.is_empty() { None } else { Some(mode.pairs) }
  mode.prepare(
    @mtc.multi_accuracy_stream(
      options.functions(),
      iteration_functions=mode.scripts.functions(),
      comparisons?,
      fail_fast=mode.fail_fast,
      check_average?=mode.check_average,
    ),
  )
}

///|
fn new_evaluation_stream(
  options : Options,
  mode : RunOptions,
) -> @mtc.RunStream[@mtc.RunEvaluation] raise @mtc.InputError {
  let comparisons = if mode.pairs.is_empty() { None } else { Some(mode.pairs) }
  mode.prepare(
    @mtc.evaluation_stream(
      options.functions(),
      iteration_functions=mode.scripts.functions(),
      comparisons?,
      fail_fast=mode.fail_fast,
      check_average?=mode.check_average,
      check_nan=options.check_nan,
    ),
  )
}

///|
async fn finish_evaluation(
  options : Options,
  mode : RunOptions,
  result : @mtc.RunEvaluation,
) -> Int32 {
  save_scores(mode, result.accuracy)
  if options.json {
    println(@json.to_json(result).stringify())
  } else {
    println("validation")
    show_run_validation(result.validation)
    show_criteria(result.accuracy, true)
    println(if result.passed { "PASS" } else { "FAIL" })
  }
  if result.passed {
    0
  } else {
    1
  }
}

///|
async fn save_scores(mode : RunOptions, group : @mtc.AccuracyResults) -> Unit {
  if mode.save_accuracy is Some(path) {
    @fs.write_text(
      path,
      @mtc.accuracy_json(group.comparisons) + "\n",
      create_mode=CreateNew,
    )
  }
}

///|
fn show_criteria(group : @mtc.AccuracyResults, grouped : Bool) -> Unit {
  for i, report in group.comparisons {
    if grouped {
      println("criterion=\{group.criteria[i]}")
    }
    show_accuracy(report)
  }
}

///|
async fn finish_accuracy(
  options : Options,
  mode : RunOptions,
  group : @mtc.AccuracyResults,
) -> Int32 {
  save_scores(mode, group)
  let grouped = !options.criteria.names.is_empty()
  if options.json {
    let doc = if grouped {
      @json.to_json(group)
    } else {
      @json.to_json(group.comparisons[0])
    }
    println(doc.stringify())
  } else {
    show_criteria(group, grouped)
    if grouped {
      println(if group.passed { "PASS" } else { "FAIL" })
    }
  }
  if group.passed {
    0
  } else {
    1
  }
}

///|
fn show_accuracy(report : @mtc.AccuracyResult) -> Unit {
  for pair in report.pairs {
    let a = @json.to_json(pair.reference).stringify()
    let b = @json.to_json(pair.actual).stringify()
    println(
      "runners \{pair.reference_index} \{a} -> \{pair.actual_index} \{b} matched=\{pair.matched}/\{pair.total}",
    )
    for i, result in pair.iterations {
      if !result.passed {
        println("  iteration=\{i}")
        show_checks(result)
      }
    }
    if pair.averages is Some(outputs) {
      show_averages(outputs)
    }
  }
  if report.stopped_early {
    println("Stopped after first failure")
  }
  show_result(report.first_failure)
}

///|
fn show_averages(outputs : Array[@mtc.Average]) -> Unit {
  for output in outputs {
    let name = @json.to_json(output.name).stringify()
    if output.metric is Some(m) {
      println(
        "  average \{name} \{m.metric}=\{m.value} threshold=\{m.threshold} passed=\{output.passed}",
      )
    } else if output.decision is Some(d) {
      println(
        "  average \{name} \{d.check_error_stat} abs=\{d.abs_diff} rel=\{d.rel_diff} passed=\{output.passed}",
      )
    }
  }
}
