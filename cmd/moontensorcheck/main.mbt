// SPDX-License-Identifier: Apache-2.0

///|
async fn load(path : String) -> @mtc.Tensors {
  @mtc.parse(@fs.read_text(path)) catch {
    @mtc.InvalidInput(reason) => raise @mtc.InvalidInput("\{path}: \{reason}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
async fn run(args : ArrayView[String]) -> Int32 {
  guard parse_args(args) is Some(options) else {
    println(usage)
    return 0
  }
  let reference = load(options.reference)
  guard options.actual is Some(path) else {
    let report = @mtc.validate(
      reference,
      check_nan=options.check_nan,
      check_inf=options.check_inf,
    )
    if options.json {
      println(@json.to_json(report).stringify())
    } else {
      show_validation(report)
    }
    return if report.passed { 0 } else { 1 }
  }
  let actual = load(path)
  if options.metric is Some(metric) {
    let result = @mtc.compare_metric(
      reference,
      actual,
      metric~,
      threshold?=options.threshold,
      threshold_by_name=options.threshold_by_name,
    )
    if options.json {
      println(@json.to_json(result).stringify())
    } else {
      show_comparison(result)
    }
    return if result.passed { 0 } else { 1 }
  }
  let report = @mtc.compare_stat(
    reference,
    actual,
    check_error_stat=options.check_error_stat,
    error_quantile?=options.error_quantile,
    check_error_stat_by_name=options.check_error_stat_by_name,
    error_quantile_by_name=options.error_quantile_by_name,
    atol_by_name=options.atol_by_name,
    rtol_by_name=options.rtol_by_name,
    atol?=options.atol,
    rtol?=options.rtol,
    equal_inf=options.equal_inf,
  )
  if options.json {
    println(@json.to_json(report).stringify())
  } else {
    show_comparison(report.comparison())
  }
  if report.passed {
    0
  } else {
    1
  }
}

///|
async fn main {
  let code = run(@env.args()[1:]) catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      2
    }
    e => {
      @stdio.stderr.text.write("error: \{e}\n")
      2
    }
  }
  @env.exit(code)
}
