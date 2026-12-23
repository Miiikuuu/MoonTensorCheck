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
