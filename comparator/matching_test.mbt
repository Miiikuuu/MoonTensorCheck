// SPDX-License-Identifier: Apache-2.0

///|
fn sample_output(
  name : String,
  shape~ : ReadOnlyArray[Int32] = [2],
  data~ : ReadOnlyArray[Double] = [4.0, 7.0],
) -> @comparator.Tensor {
  { name, shape, dtype: "float64", data, }
}

///|
test "strict names stay strict and explicit mappings form a one-to-one relation" {
  let left = @comparator.from_tensors([sample_output("a"), sample_output("b")])
  let right = @comparator.from_tensors([sample_output("v"), sample_output("b")])
  let strict = @comparator.compare(left, right)
  assert_false(strict.passed)
  assert_eq(strict.checks[0].status, "missing")
  assert_eq(strict.checks[2].status, "unexpected")
  let matching = @comparator.matching(names=Explicit({ "a": "v" }))
  let good = @comparator.compare_named(left, right, matching~, atol_by_name={
    "a": 0.0,
  })
  assert_true(good.passed)
  let alignment = good.checks[0].alignment.unwrap()
  assert_eq(alignment.actual_name, "v")
  assert_eq(alignment.matched_by, "explicit")
  assert_eq(alignment.shape_action, "exact")
  assert_true(good.checks[1].alignment is None)
  for names in [{ "a": "b" }, { "a": "unknown" }, { "unknown": "v" }] {
    ignore(
      @test.expect_error(() => {
        @comparator.compare(
          left,
          right,
          matching=@comparator.matching(names=Explicit(names)),
        )
      }),
    )
  }
}

///|
test "heuristic matching reserves exact names and never reuses a candidate" {
  let matching = @comparator.matching(names=Polygraphy)
  let left = @comparator.from_tensors([
    sample_output("core"),
    sample_output("HEAD"),
    sample_output("z"),
  ])
  let right = @comparator.from_tensors([
    sample_output("head.1"),
    sample_output("prefix_CORE"),
    sample_output("x"),
  ])
  let report = @comparator.compare(left, right, matching~)
  assert_true(report.passed)
  assert_eq(report.checks[0].alignment.unwrap().actual_name, "prefix_CORE")
  assert_eq(report.checks[1].alignment.unwrap().matched_by, "substring")
  assert_eq(report.checks[2].alignment.unwrap().matched_by, "position")
  let repeated = @comparator.from_tensors([
    sample_output("s0"),
    sample_output("s1"),
  ])
  let candidate = @comparator.from_tensors([sample_output("s")])
  let collision = @comparator.compare(repeated, candidate, matching~)
  assert_false(collision.passed)
  assert_eq(collision.checks[1].status, "missing")
  let reserved = @comparator.compare(
    @comparator.from_tensors([sample_output("s0"), sample_output("s")]),
    candidate,
    matching~,
  )
  assert_eq(reserved.checks[0].status, "missing")
  assert_eq(reserved.checks[1].status, "pass")
}

///|
test "transpose validates raw tensors and preserves values across repeated extents" {
  let original = sample_output("x", shape=[2, 3, 2], data=[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
  ])
  let transposed = original.transpose([0, 2, 1])
  assert_true(transposed.shape == [2, 2, 3])
  assert_true(transposed.data == [0, 2, 4, 1, 3, 5, 6, 8, 10, 7, 9, 11])
  let matching = @comparator.matching(check_shapes=false)
  let report = @comparator.compare(
    @comparator.from_tensors([transposed]),
    @comparator.from_tensors([original]),
    matching~,
  )
  let check = report.checks[0]
  assert_true(report.passed)
  assert_true(check.actual.unwrap().shape == [2, 3, 2])
  assert_eq(check.alignment.unwrap().shape_action, "transpose")
  assert_true(check.alignment.unwrap().permutation == Some([0, 2, 1]))
  assert_true(original.shape == [2, 3, 2])
  for axes in [[0, 1], [0, 1, 1], [-1, 0, 1], [3, 0, 1]] {
    ignore(
      @test.expect_error(() => {
        original.transpose(ReadOnlyArray::from_array(axes))
      }),
    )
  }
  let bad = sample_output("bad", shape=[3])
  ignore(@test.expect_error(() => bad.transpose([0])))
  let empty = sample_output("e", shape=[0, 2147483647, 2147483647], data=[])
  assert_true(empty.transpose([1, 2, 0]).shape == [2147483647, 2147483647, 0])
}

///|
test "equal counts can reshape across ranks but incompatible counts stay failures" {
  let left = one([2, 2], [0, 1, 2, 3])
  let flat = one([4], [0, 1, 2, 3])
  let wrong = one([5], [0, 1, 2, 3, 4])
  let matching = @comparator.matching(check_shapes=false)
  assert_false(@comparator.compare(left, flat).passed)
  let relaxed = @comparator.compare(left, flat, matching~)
  assert_true(relaxed.passed)
  assert_eq(relaxed.checks[0].alignment.unwrap().shape_action, "reshape")
  assert_true(
    @comparator.compare(one([], [2]), one([1, 1], [2]), matching~).passed,
  )
  assert_true(
    @comparator.compare(one([0, 1], []), one([3, 0], []), matching~).passed,
  )
  let mismatch = @comparator.compare(left, wrong, matching~)
  assert_false(mismatch.passed)
  assert_eq(mismatch.checks[0].status, "shape_mismatch")
  assert_true(mismatch.checks[0].stats is None)
}

///|
test "LPIPS scorer receives aligned values and never sees unequal volumes" {
  let left = one([2, 2], [0, 1, 2, 3])
  let right = @comparator.from_tensors([
    sample_output("out_x", shape=[4], data=[0, 1, 2, 3]),
  ])
  let matching = @comparator.matching(names=Polygraphy, check_shapes=false)
  let mut calls = 0
  fn score(a : @comparator.Tensor, b : @comparator.Tensor) -> Double {
    calls += 1
    if a.shape == b.shape && a.data == b.data {
      0.0
    } else {
      1.0
    }
  }
  assert_true(
    @comparator.compare_lpips(left, right, matching~, score=(a, b) => {
      score(a, b)
    }).passed,
  )
  assert_false(
    @comparator.compare_lpips(left, one([1], [1]), matching~, score=(a, b) => {
      score(a, b)
    }).passed,
  )
  assert_eq(calls, 1)
}
