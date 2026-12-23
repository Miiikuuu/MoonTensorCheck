// SPDX-License-Identifier: Apache-2.0

///|
test "change saved thresholds without mutating original scores" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "a", iterations: [a, a], },
    { name: "b", iterations: [a, b], },
  ])
  let report = @moon_tensor_check.compare_accuracy(runs, compare_func=(x, y) => {
    @moon_tensor_check.compare_metric(x, y, metric="l2", threshold=0.25)
  })
  let saved = @moon_tensor_check.saved_accuracy(report)
  let average = @moon_tensor_check.reevaluate(
    [saved],
    check_average=true,
    threshold=0.5,
  )
  assert_true(
    !report.passed && average.passed && average.pairs[0].mismatched == 1,
  )
  let exported = @moon_tensor_check.accuracy_json([report])
  let native = @json.to_json(report).stringify()
  for doc in [native, exported] {
    let data = @moon_tensor_check.parse_accuracy(doc)
    let changed = @moon_tensor_check.reevaluate(data, metric="l2", threshold_by_name={
      "logits": 1.0,
    })
    assert_true(changed.passed && changed.pairs[0].matched == 2)
    assert_false(@moon_tensor_check.reevaluate(data).passed)
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.reevaluate(data, metric="cosine")
      }),
    )
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.reevaluate(data, threshold_by_name={ "typo": 2.0 })
      }),
    )
  }
}

///|
test "rechecking summaries avoids stale element diagnostics" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "a", iterations: [a, a], },
    { name: "b", iterations: [a, b], },
  ])
  let report = @moon_tensor_check.compare_accuracy(runs, compare_func=(x, y) => {
    @moon_tensor_check.compare_stat(x, y, check_error_stat="mean").comparison()
  })
  let saved = @moon_tensor_check.parse_accuracy(
    @moon_tensor_check.accuracy_json([report]),
  )
  let changed = @moon_tensor_check.reevaluate(saved, atol=0.5)
  let output = changed.pairs[0].iterations[1].checks[0]
  assert_true(
    changed.passed && output.stats is None && output.decision().unwrap().passed,
  )
  let second = @moon_tensor_check.parse_accuracy(
    @json.to_json(changed).stringify(),
  )
  assert_false(
    @moon_tensor_check.reevaluate(second, check_error_stat="max").passed,
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.reevaluate(saved, check_error_stat="median")
    }),
  )
  ignore(
    @test.expect_error(() => @moon_tensor_check.reevaluate(saved, atol=-1.0)),
  )
  let simple = @moon_tensor_check.saved_accuracy(
    @moon_tensor_check.compare_accuracy(runs),
  )
  ignore(@test.expect_error(() => @moon_tensor_check.reevaluate([simple])))
  assert_true(
    @moon_tensor_check.reevaluate([simple], check_error_stat="max", atol=1.0).passed,
  )
}

///|
test "incomplete, duplicate or incompatible saved results never pass silently" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "same", iterations: [a, a], },
    { name: "same", iterations: [b, a], },
  ])
  let short = @moon_tensor_check.compare_accuracy(runs, fail_fast=true)
  ignore(@test.expect_error(() => @moon_tensor_check.saved_accuracy(short)))
  let complete = @moon_tensor_check.compare_accuracy(runs)
  ignore(@test.expect_error(() => @moon_tensor_check.accuracy_json([complete])))
  let duplicate = @moon_tensor_check.saved_accuracy(complete)
  assert_false(
    @moon_tensor_check.reevaluate([duplicate], check_error_stat="max").passed,
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.reevaluate([duplicate, duplicate])
    }),
  )
  ignore(@test.expect_error(() => @moon_tensor_check.parse_accuracy("{}")))
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.parse_accuracy("{\"x\":0,\"x\":1}")
    }),
  )
}
