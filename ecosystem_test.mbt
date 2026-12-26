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
test "validation separates the largest finite values from signed infinities and NaNs" {
  let values : ReadOnlyArray[Double] = [
    @double.max_value,
    -@double.max_value,
    0.0,
    -0.0,
    1UL.reinterpret_as_double(),
    -1UL.reinterpret_as_double(),
    @double.infinity,
    -@double.infinity,
    @double.not_a_number,
    -@double.not_a_number,
  ]
  let tensors = @moon_tensor_check.from_tensors([
    { name: "x", dtype: "float64", shape: [2, 5], data: values, },
  ])
  for check_nan in [false, true] {
    for check_inf in [false, true] {
      let report = @moon_tensor_check.validate(tensors, check_nan~, check_inf~)
      let row = report.checks[0]
      assert_eq((row.inf_count, row.nan_count), (2, 2))
      let expected = if check_inf {
        [[1, 1], [1, 2], [1, 3], [1, 4]]
      } else if check_nan {
        [[1, 3], [1, 4]]
      } else {
        []
      }
      assert_eq(report.passed, expected.is_empty())
      assert_eq(row.invalid, expected.length())
      assert_eq(row.samples.map(s => s.index), expected)
    }
  }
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

///|
test "named statistics use independent fallbacks in reference order" {
  let spike : @moon_tensor_check.Tensor = {
    name: "spike",
    dtype: "float64",
    shape: [4],
    data: [1, 1, 1, 1],
  }
  let mixed = { ..spike, name: "mixed", shape: [2], data: [1, 100], }
  let reference = @moon_tensor_check.from_tensors([spike, mixed])
  let actual = @moon_tensor_check.from_tensors([
    { ..mixed, data: [1.5, 102], },
    { ..spike, data: [1, 1, 1, 5], },
  ])
  let report = @moon_tensor_check.compare_stat(
    reference,
    actual,
    check_error_stat_by_name={ "spike": "quantile" },
    error_quantile_by_name={ "spike": 0.75 },
    atol=0.5,
    rtol=0.02,
    atol_by_name={ "spike": 1.0 },
  )
  assert_true(report.passed)
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.decision.unwrap().abs_diff == 1 && stats.mismatches == 1)
  assert_true(report.checks[1].stats.unwrap().decision is None)
  let fallback = @moon_tensor_check.compare_stat(
    reference,
    actual,
    check_error_stat="quantile",
    error_quantile=1.0,
    error_quantile_by_name={ "spike": 0.0 },
    atol=0.5,
    rtol=0.02,
  )
  assert_true(fallback.first_failure == Some("mixed"))
  let d = fallback.checks.map(c => c.stats.unwrap().decision.unwrap())
  assert_true(d[0].abs_diff == 0 && d[0].error_quantile == Some(0.0))
  assert_true(d[1].abs_diff == 2 && d[1].error_quantile == Some(1.0))
}

///|
test "invalid named statistics fail before matching the candidate" {
  let x : @moon_tensor_check.Tensor = {
    name: "x",
    dtype: "float32",
    shape: [],
    data: [1],
  }
  let reference = @moon_tensor_check.from_tensors([x])
  let other = @moon_tensor_check.from_tensors([{ ..x, name: "X", }])
  for
    (name, mode, q) in [
      ("X", "quantile", 0.5),
      ("x", "invalid", 0.5),
      ("x", "median", 0.5),
      ("x", "quantile", -1.0),
      ("x", "quantile", 1.01),
      ("x", "quantile", @double.not_a_number),
      ("x", "quantile", @double.infinity),
    ] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.compare_stat(
          reference,
          other,
          check_error_stat="quantile",
          check_error_stat_by_name=Map([(name, mode)]),
          error_quantile_by_name=Map([(name, q)]),
        )
      }),
    )
  }
  let result = @moon_tensor_check.compare_stat(
    reference,
    other,
    check_error_stat_by_name={ "x": "quantile" },
    error_quantile=0.5,
  )
  assert_true(result.checks.map(c => c.status) == ["missing", "unexpected"])
}
