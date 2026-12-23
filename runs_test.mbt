// SPDX-License-Identifier: Apache-2.0

///|
fn sample(
  x : Double,
) -> @moon_tensor_check.IterationResult raise @moon_tensor_check.InputError {
  let outputs = @moon_tensor_check.from_tensors([
    { name: "logits", shape: [2], dtype: "float64", data: [1, x], },
  ])
  { outputs, runtime: Some(0.25), }
}

///|
test "runs round trip with repeated names, timings and postprocessing" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "engine", iterations: [a, b], },
    { name: "engine", iterations: [b, b], },
    { name: "backup", iterations: [a, b], },
  ])
  let parts = runs.split().collect()
  assert_true(parts.length() == 2 && parts[0].iteration_count() == 1)
  let joined = @moon_tensor_check.concat_runs(parts)
  let json = @json.to_json(joined).stringify()
  let loaded = @moon_tensor_check.parse_runs(json)
  assert_true(@json.to_json(loaded).stringify() == json)
  let transformed = @moon_tensor_check.postprocess(loaded, x => {
    @moon_tensor_check.top_k(x, k=1)
  })
  let first = transformed.runners[0].iterations[0]
  assert_true(
    first.runtime == Some(0.25) &&
    first.outputs.get("logits").unwrap().data == [1],
  )
  assert_true(
    loaded.runners[0].iterations[0].outputs.get("logits").unwrap().data ==
    [1, 2],
  )
  let report = @moon_tensor_check.compare_accuracy(loaded)
  assert_true(!report.passed && report.pairs.length() == 2)
  assert_true(
    report.pairs[0].matched == 1 &&
    report.first_pair == Some(0) &&
    report.first_iteration == Some(0),
  )
  let early = @moon_tensor_check.compare_accuracy(loaded, fail_fast=true)
  assert_true(
    early.stopped_early &&
    early.pairs[0].total == 1 &&
    early.pairs[1].total == 0,
  )
  assert_true(
    @moon_tensor_check.compare_accuracy(loaded, comparisons=[(0, 2)]).passed,
  )
  assert_true(
    @moon_tensor_check.compare_accuracy(transformed, compare_func=(x, y) => {
      @moon_tensor_check.compare_indices(x, y)
    }).passed,
  )
}

///|
test "average thresholds use scores and preserve per-sample counts" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "ref", iterations: [a, a], },
    { name: "actual", iterations: [a, b], },
  ])
  let l2 = @moon_tensor_check.compare_accuracy(runs, check_average=true, compare_func=(
    x,
    y,
  ) => @moon_tensor_check.compare_metric(x, y, metric="l2", threshold=0.5))
  assert_true(
    l2.passed && l2.pairs[0].matched == 1 && l2.pairs[0].mismatched == 1,
  )
  assert_true(l2.pairs[0].averages.unwrap()[0].metric.unwrap().value == 0.5)
  let maximum = @moon_tensor_check.compare_accuracy(runs, check_average=true, compare_func=(
    x,
    y,
  ) => {
    @moon_tensor_check.compare_stat(
      x,
      y,
      check_error_stat="max",
      atol_by_name={ "logits": 0.4 },
      rtol=0,
    ).comparison()
  })
  let output = maximum.pairs[0].averages.unwrap()[0]
  assert_true(
    !maximum.passed &&
    output.atol == Some(0.4) &&
    maximum.first_iteration is None,
  )
  let d = output.decision.unwrap()
  assert_true(d.abs_diff == 0.5 && d.rel_diff == 0.25)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.compare_accuracy(runs, check_average=true)
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.compare_accuracy(runs, comparisons=[(1, 1)])
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.compare_accuracy(
        runs,
        fail_fast=true,
        check_average=true,
      )
    }),
  )
}

///|
test "validation retains runner and sample identity" {
  let a = sample(2)
  let b = sample(@double.not_a_number)
  let runs = @moon_tensor_check.from_runs([
    { name: "only", iterations: [a, b, a], },
  ])
  let report = @moon_tensor_check.validate_runs(runs, fail_fast=true)
  assert_true(!report.passed && report.checks.length() == 2)
  assert_true(
    report.checks[1].iteration == 1 && report.checks[1].runner == "only",
  )
  assert_true(@moon_tensor_check.validate_runs(runs, check_nan=false).passed)
  ignore(@test.expect_error(() => @moon_tensor_check.compare_accuracy(runs)))
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.from_runs([
        { name: "bad", iterations: [a], },
        { name: "b", iterations: [b, b], },
      ])
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.from_runs([
        { name: "bad", iterations: [{ ..a, runtime: Some(-1), }], },
      ])
    }),
  )
  let other = @moon_tensor_check.from_runs([{ name: "other", iterations: [a], }])
  ignore(
    @test.expect_error(() => @moon_tensor_check.concat_runs([runs, other])),
  )
}
