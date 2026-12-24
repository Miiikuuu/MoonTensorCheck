// SPDX-License-Identifier: Apache-2.0

///|
fn rank_test_tensor(n : Int32, value : (Int32) -> Double) -> Tensor {
  {
    name: "x",
    shape: [n],
    dtype: "float64",
    data: ReadOnlyArray::makei(n, value),
  }
}

///|
test "bounded statistics preserve adjacent ranks across gaps and IEEE endpoints" {
  let n = ORDER_LIMIT + 2
  let reference = rank_test_tensor(n, _ => 1.0)
  let two_bins = rank_test_tensor(n, i => if i % 2 == 0 { 3.0 } else { 33.0 })
  let tolerance = Tolerance::new(atol=0, rtol=0, equal_inf=false)
  let (_, summary) = measure(
    reference,
    two_bins,
    tolerance,
    Quantile(0.5),
    true,
  )
  let values = summary.unwrap().values
  for mode in ["median", "mean", "quantile"] {
    assert_true(values[mode] == (17.0, 17.0))
  }
  assert_true(values["max"] == (32.0, 32.0))
  let unbounded = rank_test_tensor(n, i => {
    if i == 0 {
      @double.infinity
    } else {
      3.0
    }
  })
  let (q, _) = measure(reference, unbounded, tolerance, Quantile(1.0), false)
  assert_true(q.decision.unwrap().abs_diff.is_nan())
  let (m, _) = measure(unbounded, reference, tolerance, Median, false)
  assert_eq(m.decision.unwrap().abs_diff, 2.0)
  assert_true(m.decision.unwrap().rel_diff.is_nan())
  let (zero, _) = measure(reference, reference, tolerance, Median, false)
  assert_true(zero.decision.unwrap().passed)
  let signed_nan = rank_test_tensor(n, i => {
    if i == n - 1 {
      -@double.not_a_number
    } else {
      3.0
    }
  })
  let (invalid, _) = measure(reference, signed_nan, tolerance, Median, false)
  assert_true(invalid.decision.unwrap().abs_diff.is_nan())
  assert_true(invalid.decision.unwrap().rel_diff.is_nan())
  assert_eq(invalid.nan_pairs, 1)
  assert_true(invalid.max_abs_diff == Some(2.0))
}

///|
test "bounded selection refines identical prefixes down to the last bit" {
  let n = ORDER_LIMIT + 1
  let reference = rank_test_tensor(n, _ => 0.0)
  let above = 1.0.reinterpret_as_uint64() + 1UL
  let tiny = rank_test_tensor(n, i => {
    if i < n / 2 {
      1.0
    } else {
      above.reinterpret_as_double()
    }
  })
  let tolerance = Tolerance::new(atol=0, rtol=0, equal_inf=false)
  let (m, _) = measure(reference, tiny, tolerance, Median, false)
  assert_eq(m.decision.unwrap().abs_diff, above.reinterpret_as_double())
  let (q, _) = measure(reference, tiny, tolerance, Quantile(0.0), false)
  assert_eq(q.decision.unwrap().abs_diff, 1.0)
  let (lo, _) = measure(tiny, tiny, tolerance, Quantile(1.0), false)
  assert_eq(lo.decision.unwrap().rel_diff, 0.0)
}

///|
test "bounded selection agrees with sorted absolute and relative errors" {
  for n in [ORDER_LIMIT - 1, ORDER_LIMIT, ORDER_LIMIT + 1, ORDER_LIMIT + 10] {
    let reference = rank_test_tensor(n, i => (i * 29 % 31 - 15).to_double())
    let observed = rank_test_tensor(n, i => {
      (i * 101 % 52489 - 22221).to_double() / 16384.0
    })
    let tolerance = Tolerance::new(atol=0, rtol=0, equal_inf=false)
    let absolute = Array(capacity=n)
    let relative = Array(capacity=n)
    for i, x in reference.data {
      let d = tolerance.evaluate(x, observed.data[i])
      absolute.push(d.absolute)
      relative.push(d.relative)
    }
    absolute.sort()
    relative.sort()
    for mode in [Median, Quantile(0.001), Quantile(0.79), Quantile(1.0)] {
      let (stats, _) = measure(reference, observed, tolerance, mode, false)
      let (k, second) = mode.ranks(n)
      let j = if second { k + 1 } else { k }
      let decision = stats.decision.unwrap()
      assert_eq(
        decision.abs_diff,
        mode.interpolate(n, absolute[k], absolute[j]),
      )
      assert_eq(
        decision.rel_diff,
        mode.interpolate(n, relative[k], relative[j]),
      )
    }
  }
}
