// SPDX-License-Identifier: Apache-2.0

///|
priv struct RunOptions {
  validate : Bool
  pairs : Array[(Int32, Int32)]
  fail_fast : Bool
  check_average : Bool
}

///|
async fn process_runs(options : Options, mode : RunOptions) -> Int32 {
  let runs = @mtc.parse_runs_bytes(@fs.read_binary(options.reference)) catch {
    @mtc.InvalidInput(msg) =>
      raise @mtc.InvalidInput("\{options.reference}: \{msg}")
    e => raise @mtc.InvalidInput("\{options.reference}: \{e}")
  }
  if mode.validate {
    let report = @mtc.validate_runs(
      runs,
      check_nan=options.check_nan,
      check_inf=options.check_inf,
      fail_fast=mode.fail_fast,
    )
    if options.json {
      println(@json.to_json(report).stringify())
    } else {
      for sample in report.checks {
        let name = @json.to_json(sample.runner).stringify()
        println(
          "runner \{sample.runner_index} \{name} iteration=\{sample.iteration}",
        )
        show_validation_checks(sample.report)
      }
      show_result(report.first_failure)
    }
    return if report.passed { 0 } else { 1 }
  }
  let comparisons = if mode.pairs.is_empty() { None } else { Some(mode.pairs) }
  let report = @mtc.compare_accuracy(
    runs,
    compare_func=(a, b) => options.compare_outputs(a, b),
    comparisons?,
    fail_fast=mode.fail_fast,
    check_average=mode.check_average,
  )
  if options.json {
    println(@json.to_json(report).stringify())
  } else {
    show_accuracy(report)
  }
  if report.passed {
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
  }
  if report.stopped_early {
    println("Stopped after first failure")
  }
  show_result(report.first_failure)
}
