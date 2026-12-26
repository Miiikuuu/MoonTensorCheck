// SPDX-License-Identifier: Apache-2.0

///|
test "value checks cover every runner once and do not alter pair scores" {
  let good = sample(2)
  let bad = sample(@double.infinity)
  let runs = @moon_tensor_check.from_runs([
    { name: "same", iterations: [good, good, good], },
    { name: "same", iterations: [good, good, good], },
    { name: "extra", iterations: [good, bad, good], },
  ])
  let funcs = measured_functions([])
  let result = @moon_tensor_check.evaluate_runs(
    runs,
    funcs,
    comparisons=[(0, 1)],
    check_average=true,
  )
  assert_false(result.passed)
  assert_true(result.accuracy.passed && !result.stopped_early)
  assert_eq(result.validation.checks.length(), 9)
  assert_eq(result.validation.first_failure, Some("logits"))
  let failure = result.validation.checks[5]
  assert_eq((failure.runner_index, failure.iteration), (2, 1))
  assert_eq(failure.report.checks[0].inf_count, 1)
  let loose = @moon_tensor_check.evaluate_runs(
    runs,
    funcs,
    comparisons=[(0, 1)],
    check_inf=false,
  )
  assert_true(loose.passed)
  let stream = @moon_tensor_check.evaluation_stream(
    funcs,
    comparisons=[(0, 1)],
    check_average=true,
  )
  for row in runs.split() {
    assert_true(stream.push(row))
  }
  assert_eq(@json.to_json(stream.finish()), @json.to_json(result))
}

///|
test "both checks share postprocessing and stop at a failing sample" {
  let a = sample(1)
  let b = sample(@double.not_a_number)
  let runs = @moon_tensor_check.from_runs([
    { name: "left", iterations: [a, a, a], },
    { name: "unused", iterations: [a, b, a], },
    { name: "right", iterations: [a, a, a], },
  ])
  let calls = []
  let stream = @moon_tensor_check.evaluation_stream(
    measured_functions(calls),
    fail_fast=true,
    comparisons=[(0, 2)],
  ).with_postprocess(value => {
    calls.push("post")
    value
  })
  assert_false(stream.push(runs))
  let report = stream.finish()
  assert_true(!report.passed && report.stopped_early)
  assert_eq(report.validation.checks.length(), 6)
  assert_eq(report.accuracy.comparisons[1].pairs[0].total, 2)
  assert_true(
    calls ==
    [
      "post", "post", "post", "l2", "cosine", "post", "post", "post", "l2", "cosine",
    ],
  )
  ignore(@test.expect_error(() => stream.finish()))
  ignore(@test.expect_error(() => stream.push(runs)))
}

///|
test "stop after a mismatched pair and mark only actual skipped work" {
  let a = sample(1)
  let b = sample(2)
  let data = @moon_tensor_check.from_runs([
    { name: "a", iterations: [a], },
    { name: "b", iterations: [b], },
    { name: "c", iterations: [b], },
  ])
  for more in [false, true] {
    let stream = @moon_tensor_check.evaluation_stream(
      measured_functions([]),
      fail_fast=true,
      comparisons=[(0, 1)],
    )
    assert_false(stream.push(data, more~))
    let output = stream.finish()
    assert_true(output.validation.passed && !output.accuracy.passed)
    assert_eq(output.stopped_early, more)
  }
  let report = @moon_tensor_check.evaluate_runs(
    data,
    measured_functions([]),
    fail_fast=true,
  )
  assert_true(report.stopped_early)
  assert_eq(report.validation.checks.length(), 3)
  assert_eq(report.accuracy.comparisons[0].pairs[1].total, 0)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.evaluation_stream(
        measured_functions([]),
        check_average=true,
        fail_fast=true,
      )
    }),
  )
}
