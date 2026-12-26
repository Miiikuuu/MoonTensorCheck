// SPDX-License-Identifier: Apache-2.0

///|
async fn run(args : ArrayView[String]) -> Int32 {
  if args is ["__run-one", index, workspace, .. tail] {
    return run_one_worker(index, workspace, tail)
  }
  if args is ["plugin", .. tail] {
    return plugin_command(tail)
  }
  if args is ["template", "shard-hints", .. tail] {
    return shard_command(tail, template=true)
  }
  if args is ["multi-device", "shard", .. tail] {
    return shard_command(tail, template=false)
  }
  if args is ["multi-device"] || args is ["multi-device", "--help" | "-h"] {
    println(shard_usage)
    return 0
  }
  if args is ["template", .. tail] {
    return template_command(tail)
  }
  if args is ["debug", .. tail] {
    return debug_command(tail)
  }
  if args is ["surgeon", .. tail] {
    return surgeon(tail)
  }
  if args is ["check", "lint", .. tail] {
    return lint_model(tail)
  }
  if args is ["run", .. tail] {
    return run_models(tail)
  }
  if args is ["inspect", .. tail] {
    return inspect_command(tail)
  }
  if args is ["data", .. tail] {
    return data_command(tail)
  }
  if args is ["convert", .. tail] {
    return convert(tail)
  }
  let parsed = match args {
    ["check", "accuracy", .. tail] => parse_args(tail, recheck=true)
    ["check", ..] =>
      raise @mtc.InvalidInput("expected check accuracy REPORT.json")
    _ => parse_args(args)
  }
  guard parsed is Some(options) else {
    println(usage)
    return 0
  }
  defer options.close()
  if options.plots is Some(plots) {
    plots.check_paths(options.runs.bind(mode => mode.save_accuracy))
  }
  if options.runs is Some(runs) {
    return process_runs(options, runs)
  }
  let reference = load(options.reference)
  guard options.actual is Some(path) else {
    if options.ranking is Some(rank) {
      let output = @mtc.top_k(reference, k?=rank.top_k, axis?=rank.axis)
      println(@json.to_json(output).stringify())
      return 0
    }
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
  if options.ranking is Some(_) || options.metric is Some(_) {
    let result = options.compare_outputs(reference, actual)
    if options.json {
      println(@json.to_json(result).stringify())
    } else {
      show_comparison(result)
    }
    return if result.passed { 0 } else { 1 }
  }
  let report = options.compare_statistics(reference, actual)
  if options.plots is Some(plots) {
    let left = @path.Path(options.reference).basename()
    let right = @path.Path(path).basename()
    plots.flush(files="\{left} → \{right}")
  }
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
fn Options::close(self : Options) -> Unit {
  if self.runs is Some(mode) {
    mode.scripts.close()
  }
  if self.perceptual is Some(scorer) {
    scorer.close()
  }
}

///|
fn Options::compare_outputs(
  options : Options,
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> @mtc.Comparison raise @mtc.InputError {
  if options.ranking is Some(rank) {
    return @mtc.compare_indices(
      reference,
      actual,
      matching?=options.matching,
      top_k?=rank.top_k,
      axis?=rank.axis,
      index_tolerance?=rank.tolerance,
      index_tolerance_by_name=rank.tolerances,
    )
  }
  if options.perceptual is Some(scorer) {
    return scorer.compare(
      reference,
      actual,
      matching?=options.matching,
      threshold?=options.threshold,
      threshold_by_name=options.threshold_by_name,
    )
  }
  if options.metric is Some(metric) {
    return @mtc.compare_metric(
      reference,
      actual,
      matching?=options.matching,
      metric~,
      threshold?=options.threshold,
      threshold_by_name=options.threshold_by_name,
    )
  }
  options.compare_statistics(reference, actual).comparison()
}

///|
fn Options::compare_statistics(
  options : Options,
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> @mtc.Report raise @mtc.InputError {
  @mtc.compare_stat(
    reference,
    actual,
    matching?=options.matching,
    on_output?=options.plots.map(plots => plots.begin()),
    check_error_stat?=options.check_error_stat,
    collect_stats=options.runs is Some(mode) && mode.save_accuracy is Some(_),
    error_quantile?=options.error_quantile,
    check_error_stat_by_name=options.check_error_stat_by_name,
    error_quantile_by_name=options.error_quantile_by_name,
    atol_by_name=options.atol_by_name,
    rtol_by_name=options.rtol_by_name,
    atol?=options.atol,
    rtol?=options.rtol,
    equal_inf=options.equal_inf,
  )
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
