// SPDX-License-Identifier: Apache-2.0

///|
test "one replayable error view per aligned output" {
  let reference = one([2, 3], [1, 2, 3, 4, 5, 6])
  let actual = @comparator.from_tensors([
    { name: "y:0", shape: [3, 2], data: [1, 4, 2, 8, 3, 6], dtype: "float32", },
  ])
  let views : Array[@comparator.ErrorView] = []
  let report = @comparator.compare_stat(
    reference,
    actual,
    matching=@comparator.matching(
      names=Explicit({ "x": "y:0" }),
      check_shapes=false,
    ),
    check_error_stat="median",
    atol_by_name={ "x": 1.0 },
    rtol=0.0,
    on_output=v => views.push(v),
  )
  assert_true(report.passed)
  assert_eq(views.length(), 1)
  let view = views[0]
  assert_eq(view.name, "x")
  assert_eq(view.actual_name, "y:0")
  assert_true(view.shape == [2, 3])
  assert_true(view.passed && view.statistic == "median")
  assert_true(view.count == 6 && view.mismatches == 1)
  assert_true(view.atol == 1.0 && view.rtol == 0.0)
  // A caller may edit a report after receiving a view.
  report.checks[0].alignment.unwrap().permutation.unwrap().clear()
  for _ in 0..<2 {
    let seen = []
    let failures = []
    view.each(point => {
      seen.push(point.actual)
      if !point.passed {
        failures.push(point)
      }
    })
    assert_true(seen == [1, 2, 3, 4, 8, 6])
    assert_eq(failures.length(), 1)
    let spike = failures[0]
    assert_true(spike.index == 4 && spike.reference == 5.0)
    assert_true(spike.abs_diff == 3.0 && spike.rel_diff == 0.6)
  }
}

///|
test "empty, missing and incompatible shapes yield no element errors" {
  let empty = one([2, 0], [])
  let calls = []
  for
    other in [
      empty,
      one([], [3]),
      @comparator.from_tensors([
        { name: "missing", shape: [], dtype: "int32", data: [1], },
      ]),
    ] {
    ignore(
      @comparator.compare_stat(empty, other, on_output=v => {
        calls.push(v.count)
        v.each(e => calls.push(e.index))
      }),
    )
  }
  assert_true(calls == [0])
}

///|
test "view uses the comparator rules for signed infinity, zero and NaN" {
  let a = one([4], [0, @double.infinity, @double.neg_infinity, 1])
  let b = one([4], [1, @double.infinity, @double.infinity, @double.not_a_number])
  let points = []
  let report = @comparator.compare_stat(a, b, equal_inf=true, on_output=v => {
    v.each(p => points.push(p))
  })
  assert_eq(points.length(), 4)
  assert_eq(points[0].rel_diff, 4503599627370496.0)
  assert_true(points[1].passed && points[1].abs_diff == 0)
  assert_true(points[2].abs_diff.is_inf() && points[2].rel_diff.is_nan())
  assert_true(points[3].abs_diff.is_nan() && !points[3].passed)
  assert_eq(report.checks[0].stats.unwrap().mismatches, 3)
}
