// SPDX-License-Identifier: Apache-2.0

///|
test "L2 and cosine use opposite inclusive bounds and named thresholds" {
  let a = one([2], [0, 0])
  let b = one([2], [3, 4])
  let exact = @comparator.compare_metric(a, b, metric="l2", threshold=5)
  assert_true(exact.passed && exact.checks[0].metric.unwrap().value == 5)
  let name = exact.checks[0].name
  let tighter = @comparator.compare_metric(
    a,
    b,
    metric="l2",
    threshold=5,
    threshold_by_name=Map([(name, 4.999)]),
  )
  assert_true(!tighter.passed && tighter.first_failure == Some(name))
  let orthogonal = @comparator.compare_metric(
    a,
    b,
    metric="cosine",
    threshold=0,
  )
  assert_true(
    orthogonal.passed && orthogonal.checks[0].metric.unwrap().value == 0,
  )
  let opposite = @comparator.compare_metric(
    b,
    one([2], [-3, -4]),
    metric="cosine",
    threshold=-1,
  )
  assert_true(opposite.passed && opposite.checks[0].metric.unwrap().value == -1)
}

///|
test "PSNR uses the reference peak and SNR uses reference power" {
  let a = one([2], [0, 2])
  let b = one([2], [1, 1])
  let p = @comparator.compare_metric(a, b, metric="psnr", threshold=6)
  let s = @comparator.compare_metric(a, b, metric="snr", threshold=6)
  assert_true(
    p.passed &&
    (p.checks[0].metric.unwrap().value - 6.020599913279624).abs() < 1.0e-13,
  )
  assert_true(
    !s.passed &&
    (s.checks[0].metric.unwrap().value - 3.010299956639812).abs() < 1.0e-13,
  )
  let nonpositive = @comparator.compare_metric(
    one([], [-2]),
    one([], [-1]),
    metric="psnr",
    threshold=0,
  )
  assert_true(
    nonpositive.passed && nonpositive.checks[0].metric.unwrap().value == 0,
  )
  let none = @comparator.compare_metric(
    one([], [0]),
    one([], [1]),
    metric="snr",
  )
  assert_true(none.checks[0].metric.unwrap().value == -@double.infinity)
}

///|
test "scores for perfect, empty, invalid and incompatible pairs" {
  let empty = one([0], [])
  let x = one([], [0])
  let nan = one([], [@double.not_a_number])
  for metric in ["l2", "cosine", "psnr", "snr"] {
    let identical = @comparator.compare_metric(x, x, metric~)
    assert_true(identical.passed && identical.checks[0].stats is None)
    let no_data = @comparator.compare_metric(empty, empty, metric~)
    let value = no_data.checks[0].metric.unwrap().value
    if metric is ("psnr" | "snr") {
      assert_true(identical.checks[0].metric.unwrap().value == @double.infinity)
      assert_true(value.is_nan() && !no_data.passed)
    } else {
      assert_true(no_data.passed)
    }
    let invalid = @comparator.compare_metric(nan, nan, metric~)
    assert_true(
      !invalid.passed && invalid.checks[0].metric.unwrap().value.is_nan(),
    )
    let shape = @comparator.compare_metric(x, empty, metric~)
    assert_true(
      shape.checks[0].status == "shape_mismatch" &&
      shape.checks[0].metric is None,
    )
  }
}
