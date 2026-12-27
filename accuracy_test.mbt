// SPDX-License-Identifier: Apache-2.0

///|
test "inspection reports original bounds and counts omitted rows" {
  let runs = @moon_tensor_check.from_runs([
    { name: "a", iterations: [sample(2), sample(2)], },
    { name: "b", iterations: [sample(2), sample(3)], },
  ])
  let report = @moon_tensor_check.compare_accuracy(runs, check_average=true, compare_func=(
    x,
    y,
  ) => @moon_tensor_check.compare_metric(x, y, metric="l2", threshold=0.5))
  let saved = @moon_tensor_check.saved_accuracy(report)
  let preview = @moon_tensor_check.inspect_accuracy(saved)
  assert_true(preview.passed && preview.pairs[0].passed)
  assert_eq(preview.pairs[0].matched, 1)
  assert_eq(preview.pairs[0].total, 2)
  assert_eq(preview.pairs[0].iterations.length(), 1)
  assert_eq(
    @json.to_json(preview.pairs[0].averages),
    @json.to_json(report.pairs[0].averages),
  )
  let second = @moon_tensor_check.inspect_accuracy(saved, all=true).pairs[0].iterations[1]
  assert_false(second.passed)
  assert_eq(second.outputs[0].metric.unwrap().value, 1.0)
  assert_eq(second.outputs[0].metric.unwrap().threshold, 0.5)
  let pair = saved.pairs[0]
  pair.iterations[1]["logits"] = Verdict(false)
  ignore(@test.expect_error(() => @moon_tensor_check.inspect_accuracy(saved)))
  let individual = @moon_tensor_check.inspect_accuracy(
    { ..saved, aggregation: "per_sample", },
    all=true,
  )
  let bare = individual.pairs[0].iterations[1].outputs[0]
  assert_false(individual.passed || bare.passed)
  assert_true(bare.metric is None && bare.summary is None)
}

///|
test "saved statistics use measured values and elementwise checks use original verdicts" {
  let row : @moon_tensor_check.ErrorSummary = {
    values: { "max": (0.1, 0.9) },
    error_quantile: None,
    check_error_stat: "max",
    atol: 0.2,
    rtol: 0,
    passed: false,
  }
  let saved : @moon_tensor_check.SavedAccuracy = {
    aggregation: "per_sample",
    pairs: [
      {
        reference_index: 0,
        actual_index: 1,
        reference: "ref",
        actual: "engine",
        iterations: [
          {
            "scalar": Errors(row),
            "elementwise": Errors({ ..row, check_error_stat: "elemwise", }),
          },
        ],
      },
    ],
  }
  let pair = @moon_tensor_check.inspect_accuracy(saved).pairs[0]
  let outputs = pair.iterations[0].outputs
  assert_true(outputs[0].passed && outputs[0].summary.unwrap().passed)
  assert_false(outputs[1].passed || pair.passed)
  assert_false(row.passed)
}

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
test "select one saved criterion with complete named thresholds" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "a", iterations: [a, a], },
    { name: "b", iterations: [a, b], },
  ])
  let l2 = @moon_tensor_check.saved_accuracy(
    @moon_tensor_check.compare_accuracy(runs, compare_func=(x, y) => {
      @moon_tensor_check.compare_metric(x, y, metric="l2", threshold=0.1)
    }),
  )
  let simple = @moon_tensor_check.saved_accuracy(
    @moon_tensor_check.compare_accuracy(runs),
  )
  let data = [l2, simple]
  assert_true(l2.output_names() == ["logits"])
  let avg = @moon_tensor_check.reevaluate_with_thresholds(
    data,
    { "logits": MetricLimit("l2", 0.5) },
    check_average=true,
  )
  assert_true(avg.passed && avg.pairs[0].mismatched == 1)
  assert_false(@moon_tensor_check.reevaluate([l2]).passed)
  let bound = @moon_tensor_check.parse_score_threshold({
    "polygraphy_class": "SimpleThreshold",
    "check_error_stat": "max",
    "atol": 1.0,
    "rtol": 0.0,
  })
  assert_true(
    @moon_tensor_check.reevaluate_with_thresholds(data, { "logits": bound }).passed,
  )
  let invalid : Array[Map[String, @moon_tensor_check.ScoreThreshold]] = [
    {},
    { "unknown": MetricLimit("l2", 0.1) },
    { "logits": MetricLimit("l2", -0.1) },
    { "logits": MetricLimit("cosine", 2.0) },
    { "logits": ErrorLimits("elemwise", 0.0, 0.0) },
    { "logits": ErrorLimits("mean", -0.1, 0.0) },
  ]
  for thresholds in invalid {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.reevaluate_with_thresholds(data, thresholds)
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
