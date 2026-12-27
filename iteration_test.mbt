// SPDX-License-Identifier: Apache-2.0

///|
test "iteration callbacks see names and timings after shared transformation" {
  let a = sample(2)
  let b = { ..a, runtime: None, }
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a, a], },
    { name: "device", iterations: [b, b], },
    { name: "other", iterations: [a, a], },
  ])
  let calls = []
  let stream = @moon_tensor_check.evaluation_stream(
    measured_functions(calls),
    iteration_functions=[
      {
        name: "timed",
        evaluate: (left, x, right, y) => {
          calls.push("\{left}->\{right}")
          @moon_tensor_check.from_verdicts({
            "cpu time": x.runtime == Some(0.25),
            "device time": y.runtime is Some(_),
            "equal": @moon_tensor_check.compare(x.outputs, y.outputs).passed,
          })
        },
      },
    ],
    fail_fast=true,
  ).with_iteration_postprocess((name, row) => {
    calls.push(name)
    @moon_tensor_check.top_k(row.outputs, k=1)
  })
  assert_false(stream.push(data))
  let result = stream.finish()
  assert_true(
    result.stopped_early && result.validation.passed && !result.passed,
  )
  assert_true(
    calls == ["cpu", "device", "other", "l2", "cosine", "cpu->device"],
  )
  assert_true(
    result.accuracy.criteria ==
    ["zero residual", "positive similarity", "timed"],
  )
  let pair = result.accuracy.comparisons[2].pairs[0]
  let row = pair.iterations[0]
  assert_eq(row.first_failure, Some("device time"))
  assert_true(
    row.checks.map(c => c.name) == ["cpu time", "device time", "equal"],
  )
  assert_true(
    row.checks.all(c => {
      c.stats is None && c.reference is None && c.actual is None
    }),
  )
  assert_eq(pair.total, 1)
  assert_eq(result.accuracy.comparisons[2].pairs[1].total, 0)
}

///|
test "postprocessed runs retain identity and times and reject empty outputs" {
  let a = sample(2)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a], },
    { name: "device", iterations: [a], },
  ])
  let transformed = @moon_tensor_check.postprocess_iterations(data, (name, row) => {
    if name == "cpu" {
      row.outputs
    } else {
      @moon_tensor_check.top_k(row.outputs, k=1)
    }
  })
  let check : @moon_tensor_check.IterationCompareFunc = {
    name: "class",
    evaluate: (left, x, right, y) => {
      @moon_tensor_check.from_verdicts({
        "runner": left == "cpu" && right == "device",
        "times": x.runtime == y.runtime && y.runtime == Some(0.25),
        "transformed": !@moon_tensor_check.compare(x.outputs, y.outputs).passed,
      })
    },
  }
  let verdict = @moon_tensor_check.compare_many(transformed, [], iteration_functions=[
    check,
  ])
  assert_true(verdict.passed)
  assert_true(@moon_tensor_check.compare_accuracy(data).passed)
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.postprocess_iterations(data, (_, _) => {
        @moon_tensor_check.empty_feed()
      })
    }),
  )
  let stream = @moon_tensor_check.validation_stream().with_iteration_postprocess((
      _,
      _,
    ) => @moon_tensor_check.empty_feed(),
  )
  ignore(@test.expect_error(() => stream.push(data)))
}

///|
test "scored callbacks copy summaries and recompute scalar decisions" {
  let values = { "max": (0.4, 0.5), "mean": (0.1, 0.2) }
  let summary : @moon_tensor_check.ErrorSummary = {
    values,
    error_quantile: None,
    check_error_stat: "mean",
    atol: 0.1,
    rtol: 0.0,
    passed: false,
  }
  let checks = @moon_tensor_check.from_scores({
    "error": Errors(summary),
    "distance": Scalar("l2", 0.6, 0.5),
    "digit": Verdict(true),
    "exact": Errors({ ..summary, check_error_stat: "elemwise", }),
  })
  values["mean"] = (4.0, 5.0)
  assert_eq(checks.first_failure, Some("distance"))
  assert_true(
    checks.checks.map(c => c.name) == ["error", "distance", "digit", "exact"],
  )
  let first = checks.checks[0]
  assert_true(first.decision() is Some({ passed: true, abs_diff: 0.1, .. }))
  assert_true(first.summary is Some({ passed: true, .. }))
  assert_eq(first.atol, Some(0.1))
  assert_true(checks.checks[1].metric is Some({ passed: false, .. }))
  assert_true(checks.checks[3].summary is Some({ passed: false, .. }))
  assert_true(checks.checks[3].decision() is None)
}

///|
test "scored callbacks reject empty, ambiguous and invalid evidence" {
  ignore(@test.expect_error(() => @moon_tensor_check.from_scores({})))
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.from_scores({ " ": Verdict(true) })
    }),
  )
  for
    score in [
      @moon_tensor_check.SavedScore::Scalar("l2", -1.0, 0.0),
      Scalar("l2", 0.5, -1.0),
      Scalar("unsupported", 1.0, 0.0),
      Errors({
        values: {},
        error_quantile: None,
        check_error_stat: "max",
        atol: 0.0,
        rtol: 0.0,
        passed: true,
      }),
    ] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.from_scores({ "score": score })
      }),
    )
  }
}

///|
test "iteration decisions cannot be empty, ambiguous or averaged" {
  ignore(@test.expect_error(() => @moon_tensor_check.from_verdicts({})))
  ignore(
    @test.expect_error(() => @moon_tensor_check.from_verdicts({ "  ": true })),
  )
  let a = sample(2)
  let data = @moon_tensor_check.from_runs([
    { name: "cpu", iterations: [a], },
    { name: "cpu", iterations: [a], },
  ])
  let check : @moon_tensor_check.IterationCompareFunc = {
    name: "zero residual",
    evaluate: (_, _, _, _) => @moon_tensor_check.from_verdicts({ "ok": true }),
  }
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.evaluate_runs(data, measured_functions([]), iteration_functions=[
        check,
      ])
    }),
  )
  ignore(
    @test.expect_error(() => {
      @moon_tensor_check.evaluate_runs(
        data,
        [],
        iteration_functions=[check],
        check_average=true,
      )
    }),
  )
}
