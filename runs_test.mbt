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
test "inspection streams keep runner order and count unreported samples" {
  let a = sample(2)
  let b = sample(3)
  let runs = @moon_tensor_check.from_runs([
    { name: "same", iterations: [a, b, a], },
    { name: "same", iterations: [b, a, b], },
  ])
  for all in [false, true] {
    let stream = @moon_tensor_check.inspection_stream(
      all~,
      histogram=true,
      num_items=1,
    )
    for row in runs.split() {
      assert_true(stream.push(row))
    }
    let expected = @moon_tensor_check.inspect_data(
      Runs(runs),
      all~,
      histogram=true,
      num_items=1,
    )
    assert_eq(@json.to_json(stream.finish()), @json.to_json(expected))
    ignore(@test.expect_error(() => stream.push(runs)))
  }
  ignore(
    @test.expect_error(() => @moon_tensor_check.inspection_stream(num_items=-2)),
  )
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

///|
test "stream reuses the batch evaluator with global scores and runner positions" {
  let a = sample(2)
  let b = sample(5)
  let left = @moon_tensor_check.from_runs([
    { name: "same", iterations: [a, a], },
    { name: "same", iterations: [a, a], },
  ])
  let right = @moon_tensor_check.from_runs([
    { name: "same", iterations: [a], },
    { name: "same", iterations: [b], },
  ])
  let stream = @moon_tensor_check.accuracy_stream(check_average=true, compare_func=(
    x,
    y,
  ) => @moon_tensor_check.compare_metric(x, y, metric="l2", threshold=1.0))
  assert_true(stream.push(left, more=true))
  assert_true(stream.push(right))
  let report = stream.finish()
  assert_true(report.passed && report.pairs[0].matched == 2)
  assert_true(report.pairs[0].averages.unwrap()[0].metric.unwrap().value == 1)
  ignore(@test.expect_error(() => stream.finish()))
  ignore(@test.expect_error(() => stream.push(right)))
  let short = @moon_tensor_check.accuracy_stream(fail_fast=true)
  assert_false(short.push(right, more=true))
  ignore(@test.expect_error(() => short.push(left)))
  assert_true(short.finish().stopped_early)
  let last = @moon_tensor_check.accuracy_stream(fail_fast=true)
  assert_false(last.push(right))
  assert_false(last.finish().stopped_early)
}

///|
test "streamed validation rejects layout changes and numbers samples globally" {
  let a = sample(2)
  let b = sample(@double.not_a_number)
  let first = @moon_tensor_check.from_runs([{ name: "r", iterations: [a, a], }])
  let second = @moon_tensor_check.from_runs([{ name: "r", iterations: [b, a], }])
  let stream = @moon_tensor_check.validation_stream(fail_fast=true)
  ignore(@test.expect_error(() => stream.finish()))
  assert_true(stream.push(first))
  assert_false(stream.push(second))
  let result = stream.finish()
  assert_true(
    result.checks.length() == 3 &&
    result.checks[2].iteration == 2 &&
    !result.passed,
  )
  let other = @moon_tensor_check.from_runs([{ name: "s", iterations: [a], }])
  let broken = @moon_tensor_check.validation_stream()
  assert_true(broken.push(first))
  ignore(@test.expect_error(() => broken.push(other)))
  ignore(@test.expect_error(() => broken.finish()))
}

///|
test "stream preprocessing visits each runner once per sample before all criteria" {
  let a = sample(2)
  let b = sample(3)
  let c = sample(-1)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a, b, c], },
    { name: "fp16", iterations: [b, c, c], },
    { name: "int8", iterations: [a, b, c], },
  ])
  let visited = []
  let comparisons = [(0, 1), (1, 2), (0, 2)]
  let stream = @moon_tensor_check.multi_accuracy_stream(
    measured_functions([]),
    comparisons~,
    fail_fast=true,
  ).with_postprocess(tensors => {
    visited.push(tensors.get("logits").unwrap().data[1])
    @moon_tensor_check.top_k(tensors, k=1)
  })
  assert_false(stream.push(data))
  let report = stream.finish()
  assert_true(visited == [2, 3, 2, 3, -1, 3])
  assert_true(report.stopped_early)
  for result in report.comparisons {
    assert_true(result.pairs.map(p => p.total) == [2, 1, 1])
  }
  let post = @moon_tensor_check.postprocess(data, ts => {
    @moon_tensor_check.top_k(ts, k=1)
  })
  let expected = @moon_tensor_check.compare_many(
    post,
    measured_functions([]),
    comparisons~,
    fail_fast=true,
  )
  assert_eq(@json.to_json(report), @json.to_json(expected))
  assert_true(
    data.runners[0].iterations[0].outputs.get("logits").unwrap().data == [1, 2],
  )
  ignore(@test.expect_error(() => stream.push(data)))
}

///|
test "postprocessing can precede validation and preserves more across batches" {
  let a = sample(2)
  let b = sample(@double.not_a_number)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a], },
    { name: "gpu", iterations: [b], },
  ])
  let stream = @moon_tensor_check.validation_stream().with_postprocess(ts => {
    @moon_tensor_check.top_k(ts, k=1)
  })
  assert_true(stream.push(data))
  assert_true(stream.finish().passed)
  let early = @moon_tensor_check.accuracy_stream(fail_fast=true).with_postprocess(ts =>
      ts,
  )
  assert_false(early.push(data, more=true))
  assert_true(early.finish().stopped_early)
  let broken = @moon_tensor_check.validation_stream().with_postprocess(ts => {
    @moon_tensor_check.top_k(ts, k=1, axis=1)
  })
  ignore(@test.expect_error(() => broken.push(data)))
  ignore(@test.expect_error(() => broken.finish()))
}
