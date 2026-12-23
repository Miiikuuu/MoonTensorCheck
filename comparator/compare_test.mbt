// SPDX-License-Identifier: Apache-2.0

///|
fn one(
  shape : ReadOnlyArray[Int32],
  data : ReadOnlyArray[Double],
) -> @comparator.Tensors raise @comparator.InputError {
  @comparator.from_tensors([{ name: "x", shape, dtype: "float64", data, }])
}

///|
test "rank zero and empty tensors have distinct statistics" {
  let scalar = one([], [2])
  let other = one([], [3])
  let report = @comparator.compare(scalar, other)
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.count == 1 && stats.max_abs_index == Some([]))
  assert_true(stats.samples[0].index == [])
  let empty = one([2, 0, 3], [])
  let ok = @comparator.compare(empty, empty)
  assert_true(ok.passed)
  let no_data = ok.checks[0].stats.unwrap()
  assert_true(no_data.count == 0 && no_data.mismatch_ratio == 0.0)
  assert_true(no_data.max_abs_diff is None && no_data.max_abs_index is None)
}

///|
test "inclusive absolute OR relative bounds with reference as denominator" {
  let baseline = one([4], [0, -8, 1, 1])
  let actual = one([4], [0.125, -9, 1.2, 1.125])
  let report = @comparator.compare(baseline, actual, atol=0.125, rtol=0.125)
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.mismatches == 1 && stats.mismatch_ratio == 0.25)
  assert_true(stats.samples[0].index == [2])
  assert_true(
    stats.max_abs_diff == Some(1.0) && stats.max_abs_index == Some([1]),
  )
  let a = one([], [7])
  let b = one([], [8])
  assert_false(@comparator.compare(a, b, atol=0, rtol=0.125).passed)
  assert_true(@comparator.compare(b, a, atol=0, rtol=0.125).passed)
}

///|
test "zero denominator uses epsilon but tiny nonzero values retain their scale" {
  let baseline = one([2], [0, 1.0e-300])
  let actual = one([2], [2.220446049250313e-16, 3.0e-300])
  let stats = @comparator.compare(baseline, actual, atol=0, rtol=1).checks[0].stats.unwrap()
  assert_true(stats.mismatches == 1 && stats.samples[0].index == [1])
}

///|
test "NaN always fails, equal signed infinities require opt-in" {
  let baseline = one([5], [
    @double.not_a_number, @double.infinity, @double.neg_infinity, 0, @double.infinity,
  ])
  let actual = one([5], [
    @double.not_a_number, @double.infinity, @double.neg_infinity, @double.infinity,
    @double.neg_infinity,
  ])
  let strict = @comparator.compare(baseline, actual).checks[0].stats.unwrap()
  assert_true(
    strict.mismatches == 5 && strict.nan_pairs == 1 && strict.inf_pairs == 4,
  )
  let relaxed = @comparator.compare(baseline, actual, equal_inf=true).checks[0].stats.unwrap()
  assert_true(relaxed.mismatches == 3)
  assert_true(relaxed.samples.map(x => x.index) == [[0], [3], [4]])
  let nan = one([], [@double.not_a_number])
  assert_true(
    @comparator.compare(nan, nan).checks[0].stats.unwrap().max_abs_diff is None,
  )
}

///|
test "bounded samples never truncate counts or the maximum index" {
  let baseline = one([2, 2, 3], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
  let actual = one([2, 2, 3], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 9])
  let stats = @comparator.compare(baseline, actual).checks[0].stats.unwrap()
  assert_true(stats.mismatches == 12 && stats.samples.length() == 10)
  assert_true(stats.samples[9].index == [1, 1, 0])
  assert_true(stats.max_abs_index == Some([1, 1, 2]))
}

///|
test "reject invalid tolerances" {
  let baseline = one([], [0])
  for tol in [-1.0, @double.infinity, @double.not_a_number] {
    ignore(
      @test.expect_error(() => @comparator.compare(baseline, baseline, atol=tol)),
    )
    ignore(
      @test.expect_error(() => @comparator.compare(baseline, baseline, rtol=tol)),
    )
  }
}

///|
test "max fails when different bounds pass different elements" {
  let baseline = one([2], [1, 100])
  let actual = one([2], [1.5, 102])
  let legacy = @comparator.compare(baseline, actual, atol=0.5, rtol=0.02)
  assert_true(legacy.passed && legacy.checks[0].stats.unwrap().decision is None)
  let report = @comparator.compare_stat(
    baseline,
    actual,
    check_error_stat="max",
    atol=0.5,
    rtol=0.02,
  )
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.mismatches == 0 && !report.passed)
  assert_true(stats.decision.unwrap().abs_diff == 2.0)
  assert_true(stats.decision.unwrap().rel_diff == 0.5)
}

///|
test "median and interpolated quantiles include equality and retain samples" {
  let baseline = one([4], [1, 1, 1, 1])
  let actual = one([4], [5, 1, 3, 2])
  for
    (mode, q, expected) in [
      ("median", None, 1.5),
      ("quantile", Some(0.0), 0.0),
      ("quantile", Some(0.75), 2.5),
      ("quantile", Some(1.0), 4.0),
    ] {
    let report = @comparator.compare_stat(
      baseline,
      actual,
      check_error_stat=mode,
      error_quantile?=q,
      atol=0,
      rtol=0,
      atol_by_name={ "x": expected },
    )
    let stats = report.checks[0].stats.unwrap()
    let d = stats.decision.unwrap()
    assert_true(
      report.passed &&
      d.passed &&
      d.abs_diff == expected &&
      d.error_quantile == q,
    )
    if expected < 4 {
      assert_true(stats.samples[0].index == [0])
    }
  }
}

///|
test "mean uses float32 rounding at the tolerance boundary" {
  let baseline = one([3], [1, 1, 1])
  let actual = one([3], [1, 1, 2])
  let report = @comparator.compare_stat(
    baseline,
    actual,
    check_error_stat="mean",
    atol=1.0 / 3.0,
    rtol=0,
  )
  assert_false(report.passed)
  assert_true(
    report.checks[0].stats.unwrap().decision.unwrap().abs_diff ==
    0.3333333432674408,
  )
}

///|
test "empty tensors follow mode-specific conventions" {
  let x = one([0], [])
  for mode in ["mean", "median", "quantile", "max"] {
    let result = @comparator.compare_stat(x, x, check_error_stat=mode)
    let stats = result.checks[0].stats.unwrap()
    assert_true(stats.max_abs_diff is None && stats.mismatches == 0)
    let d = stats.decision.unwrap()
    match mode {
      "mean" => assert_true(d.abs_diff.is_nan() && !result.passed)
      "quantile" => assert_true(d.abs_diff.is_inf() && !result.passed)
      _ => assert_true(d.abs_diff == 0 && result.passed)
    }
  }
}

///|
test "NaN propagates in scalar max but diagnostic maxima skip it" {
  let x = one([2], [1, @double.not_a_number])
  let report = @comparator.compare_stat(x, x, check_error_stat="max")
  let stats = report.checks[0].stats.unwrap()
  assert_false(report.passed)
  assert_true(
    stats.max_abs_diff == Some(0.0) && stats.decision.unwrap().abs_diff.is_nan(),
  )
}

///|
test "refuse invalid modes and quantiles" {
  let x = one([], [1])
  for
    (name, q) in [
      ("invalid", None),
      ("mean", Some(0.5)),
      ("quantile", Some(-0.1)),
      ("quantile", Some(1.1)),
      ("quantile", Some(@double.not_a_number)),
    ] {
    ignore(
      @test.expect_error(() => {
        @comparator.compare_stat(x, x, check_error_stat=name, error_quantile?=q)
      }),
    )
  }
}
