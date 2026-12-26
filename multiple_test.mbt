// SPDX-License-Identifier: Apache-2.0

///|
fn measured_functions(
  calls : Array[String],
) -> Array[@moon_tensor_check.CompareFunc] {
  [
    {
      name: "zero residual",
      evaluate: (a, b) => {
        calls.push("l2")
        @moon_tensor_check.compare_metric(a, b, metric="l2", threshold=0)
      },
    },
    {
      name: "positive similarity",
      evaluate: (a, b) => {
        calls.push("cosine")
        @moon_tensor_check.compare_metric(a, b, metric="cosine", threshold=0)
      },
    },
  ]
}

///|
test "all functions see the first failed pair and no later pair" {
  let a = sample(2)
  let b = sample(3)
  let data = @moon_tensor_check.from_runs([
    { name: "a", iterations: [a, b], },
    { name: "b", iterations: [b, b], },
    { name: "c", iterations: [a, b], },
  ])
  let calls = []
  let result = @moon_tensor_check.compare_many(
    data,
    measured_functions(calls),
    fail_fast=true,
  )
  assert_true(calls == ["l2", "cosine"])
  assert_true(!result.passed && result.stopped_early)
  assert_true(result.criteria == ["zero residual", "positive similarity"])
  assert_true(!result.comparisons[0].passed && result.comparisons[1].passed)
  for report in result.comparisons {
    assert_true(report.stopped_early)
    assert_true(report.pairs[0].total == 1 && report.pairs[1].total == 0)
  }
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.parse_accuracy(@json.to_json(result).stringify())
    }),
  )
}

///|
test "multi-criterion stream snapshots callbacks and averages across batches" {
  let a = sample(2)
  let b = sample(3)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a, b, b], },
    { name: "gpu", iterations: [b, a, b], },
  ])
  let calls = []
  let funcs = measured_functions(calls)
  let stream = @moon_tensor_check.multi_accuracy_stream(
    funcs,
    check_average=true,
  )
  funcs.clear()
  for part in data.split() {
    assert_true(stream.push(part))
  }
  let streamed = stream.finish()
  assert_true(calls == ["l2", "cosine", "l2", "cosine", "l2", "cosine"])
  let full = @moon_tensor_check.compare_many(
    data,
    measured_functions([]),
    check_average=true,
  )
  assert_eq(@json.to_json(streamed), @json.to_json(full))
  let native = @moon_tensor_check.parse_accuracy(
    @json.to_json(full).stringify(),
  )
  let poly = @moon_tensor_check.parse_accuracy(
    @moon_tensor_check.accuracy_json(full.comparisons),
  )
  for saved in [native, poly] {
    assert_true(saved.length() == 2)
    assert_false(@moon_tensor_check.reevaluate(saved, metric="l2").passed)
    assert_true(@moon_tensor_check.reevaluate(saved, metric="cosine").passed)
  }
  ignore(@test.expect_error(() => stream.finish()))
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.combine_accuracy(["a"], full.comparisons)
    }),
  )
}

///|
test "validate function names and reject invalid threshold domains before evaluation" {
  let f = measured_functions([])[0]
  for invalid in [[], [f, f], [{ ..f, name: " ", }]] {
    ignore(
      @test.expect_error(() => @moon_tensor_check.multi_accuracy_stream(invalid)),
    )
  }
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.multi_accuracy_stream(
        [f],
        fail_fast=true,
        check_average=true,
      )
    }),
  )
  for
    (kind, limit) in [
      ("cosine", 1.1),
      ("l2", -1.0),
      ("lpips", -1.0),
      ("bad", 0.0),
    ] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.check_metric_bound(kind, limit)
      }),
    )
  }
  @moon_tensor_check.check_metric_bound("psnr", -0.5)
}

///|
test "a broken callback invalidates the whole stream" {
  let a = sample(2)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a], },
    { name: "gpu", iterations: [a], },
  ])
  let funcs = measured_functions([])
  funcs.push({
    name: "custom",
    evaluate: (_, _) => raise @moon_tensor_check.InvalidInput("invalid score"),
  })
  let stream = @moon_tensor_check.multi_accuracy_stream(funcs)
  ignore(@test.expect_error(() => stream.push(data)))
  ignore(@test.expect_error(() => stream.finish()))
  ignore(@test.expect_error(() => stream.push(data)))
}
