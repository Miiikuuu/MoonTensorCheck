// SPDX-License-Identifier: Apache-2.0

///|
test "scalar maxima propagate only the NaN channel and still report diagnostic maxima" {
  let baseline = one([2], [1, @double.infinity])
  let actual = one([2], [2, 3])
  let report = @comparator.compare_stat(
    baseline,
    actual,
    check_error_stat="max",
  )
  let stats = report.checks[0].stats.unwrap()
  let d = stats.decision.unwrap()
  assert_true(d.abs_diff.is_inf() && d.rel_diff.is_nan() && !d.passed)
  assert_true(
    stats.max_abs_index == Some([1]) && stats.max_rel_diff == Some(1.0),
  )
  let other = @comparator.compare_stat(actual, baseline, check_error_stat="max")
  let reverse = other.checks[0].stats.unwrap().decision.unwrap()
  assert_true(reverse.abs_diff.is_inf() && reverse.rel_diff.is_inf())
  let overflow = @comparator.compare_stat(
    one([], [-1.0e308]),
    one([], [1.0e308]),
    check_error_stat="max",
  )
  let both = overflow.checks[0].stats.unwrap().decision.unwrap()
  assert_true(both.abs_diff.is_inf() && both.rel_diff.is_inf())
}

///|
// Polygraphy 0.53.6 / NumPy 2.5.5, mean_absdiff against a zero baseline.
// The first value exceeds the float32 exact integer range. A large term
// every 257 elements makes the summation order observable. Sizes straddle
// the lane, pairwise and buffered-cast boundaries on every backend.
test "float32 mean matches Polygraphy for uneven reductions and partial buffers" {
  for
    (size, expected) in [
      (7, 2396746.75),
      (8, 2097153.75),
      (9, 1864136.625),
      (127, 132106.0625),
      (128, 131073.96875),
      (129, 130057.90625),
      (8191, 65545.953125),
      (8192, 65537.96875),
      (8193, 65529.96875),
      (16385, 65533.96875),
      (100000, 65433.09765625),
    ] {
    let baseline = one([size], ReadOnlyArray::makei(size, _ => 0.0))
    let actual = one(
      [size],
      ReadOnlyArray::makei(size, i => {
        if i % 257 == 0 {
          16777217.0
        } else {
          ((i * 31 + 7) % 127).to_double() / 32.0
        }
      }),
    )
    let report = @comparator.compare_stat(
      baseline,
      actual,
      check_error_stat="mean",
      atol=expected,
      rtol=0,
    )
    let value = report.checks[0].stats.unwrap().decision.unwrap().abs_diff
    assert_true(
      value == expected,
      msg="size=\{size} got=\{value} expected=\{expected}",
    )
    assert_true(report.passed)
    let below = @comparator.compare_stat(
      baseline,
      actual,
      check_error_stat="mean",
      atol=expected - 0.0000001,
      rtol=0,
    )
    assert_false(below.passed)
  }
}
