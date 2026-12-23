// SPDX-License-Identifier: Apache-2.0

///|
test "name overrides are independent and exact even after reordering" {
  let a : @moon_tensor_check.Tensor = {
    name: "A",
    shape: [],
    dtype: "float64",
    data: [8],
  }
  let b = { ..a, name: "a", }
  let c = { ..a, name: "other", }
  let reference = @moon_tensor_check.from_tensors([a, b, c])
  let actual = @moon_tensor_check.from_tensors([
    { ..c, data: [9], },
    { ..b, data: [9], },
    { ..a, data: [9], },
  ])
  let report = @moon_tensor_check.compare_named(
    reference,
    actual,
    atol=0.5,
    rtol=0.01,
    atol_by_name={ "A": 1.0 },
    rtol_by_name={ "a": 0.125 },
  )
  assert_true(report.first_failure == Some("other"))
  assert_true(report.checks.map(c => c.status) == ["pass", "pass", "mismatch"])
  assert_true(report.checks[0].rtol == Some(0.01))
  assert_true(report.checks[1].atol == Some(0.5))
  assert_true(report.checks[2].atol is None)
  let strict = @moon_tensor_check.compare_named(
    reference,
    actual,
    atol=2,
    rtol=1,
    atol_by_name={ "a": 0 },
    rtol_by_name={ "a": 0 },
  )
  assert_true(strict.first_failure == Some("a"))
}

///|
test "reject unknown, negative and nonfinite overrides even for missing outputs" {
  let x : @moon_tensor_check.Tensor = {
    name: "x",
    shape: [],
    dtype: "float32",
    data: [1],
  }
  let a = @moon_tensor_check.from_tensors([x])
  let b = @moon_tensor_check.from_tensors([{ ..x, name: "y", }])
  for
    bounds in [
      { "x": -1.0 },
      { "x": @double.infinity },
      { "x": @double.not_a_number },
      { "X": 0.0 },
    ] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.compare_named(a, b, atol_by_name=bounds)
      }),
    )
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.compare_named(a, b, rtol_by_name=bounds)
      }),
    )
  }
  let missing = @moon_tensor_check.compare_named(a, b, atol_by_name={ "x": 0.0 })
  assert_true(missing.checks[0].status == "missing")
}

///|
test "validation checks NaN by default and check_inf requires all values to be finite" {
  let inputs = @moon_tensor_check.parse(
    (
      #|{"tensors":[{"name":"empty","dtype":"float32","shape":[0],"data":[]},
      #|{"name":"i","dtype":"float16","shape":[2],"data":["Inf","-Inf"]},
      #|{"name":"n","dtype":"float64","shape":[],"data":["NaN"]}]}
    ),
  )
  let report : @moon_tensor_check.ValidationReport = @moon_tensor_check.validate(
    inputs,
  )
  assert_true(report.first_failure == Some("n"))
  assert_true(report.checks[0].count == 0 && report.checks[0].invalid == 0)
  assert_true(report.checks[1].inf_count == 2 && report.checks[1].invalid == 0)
  assert_true(report.checks[2].samples[0].index == [])
  let inf = @moon_tensor_check.validate(inputs, check_nan=false, check_inf=true)
  assert_true(inf.first_failure == Some("i"))
  assert_true(inf.checks.map(c => c.invalid) == [0, 2, 1])
  assert_true(@moon_tensor_check.validate(inputs, check_nan=false).passed)
}

///|
test "validation limits samples without truncating counts or coordinates" {
  let inputs = @moon_tensor_check.from_tensors([
    {
      name: "x",
      dtype: "float32",
      shape: [3, 4],
      data: ReadOnlyArray::makei(12, i => {
        if i % 2 == 0 {
          @double.infinity
        } else {
          @double.not_a_number
        }
      }),
    },
  ])
  let c = @moon_tensor_check.validate(inputs, check_inf=true).checks[0]
  assert_true(c.nan_count == 6 && c.inf_count == 6 && c.invalid == 12)
  assert_true(c.samples.length() == 10 && c.samples[9].index == [2, 1])
}

///|
test "a lone NaN fails the finiteness check even without the dedicated NaN check" {
  let inputs = @moon_tensor_check.from_tensors([
    { name: "loss", dtype: "float64", shape: [], data: [@double.not_a_number], },
  ])
  for
    (check_nan, check_inf, passed) in [
      (false, false, true),
      (true, false, false),
      (false, true, false),
      (true, true, false),
    ] {
    let report = @moon_tensor_check.validate(inputs, check_nan~, check_inf~)
    let check = report.checks[0]
    assert_true(report.passed == passed)
    assert_true(check.nan_count == 1 && check.inf_count == 0)
    if passed {
      assert_true(report.first_failure is None && check.invalid == 0)
      assert_true(check.samples.is_empty())
    } else {
      assert_true(report.first_failure == Some("loss") && check.invalid == 1)
      assert_true(
        check.samples.length() == 1 && check.samples[0].value.is_nan(),
      )
    }
  }
}
