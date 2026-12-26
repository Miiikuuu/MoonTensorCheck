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
