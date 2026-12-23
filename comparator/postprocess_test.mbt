// SPDX-License-Identifier: Apache-2.0

///|
test "top-k is stable, clamps k and leaves the input untouched" {
  let t : @comparator.Tensor = {
    name: "scores",
    shape: [2, 4],
    dtype: "float64",
    data: [
      1, 4, 4, 2, @double.not_a_number, 0, @double.infinity, @double.not_a_number,
    ],
  }
  let input = @comparator.from_tensors([
    t,
    { ..t, name: "identity", shape: [], data: [1], },
  ])
  let result = @comparator.top_k(input, k=0, k_by_name={ "scores": 7 })
  let output = result.get("scores").unwrap()
  assert_true(output.dtype == "int32" && output.shape == [2, 4])
  assert_true(output.data == [1, 2, 3, 0, 2, 1, 0, 3])
  assert_true(result.get("identity").unwrap().dtype == "float64")
  assert_true(input.get("scores").unwrap().data[0] == 1)
  assert_true(result.tensors().map(x => x.name) == ["scores", "identity"])
}

///|
test "top-k supports strided axes and huge empty dimensions" {
  let t = one([2, 3], [1, 4, 4, 2, 4, 0])
  let result = @comparator.top_k(t, k=1, axis=-2).tensors()[0]
  assert_true(result.shape == [1, 3] && result.data == [1, 0, 0])
  let empty = @comparator.top_k(one([0, 2147483647, 10], []), axis=1)
  assert_true(empty.tensors()[0].shape == [0, 10, 10])
  ignore(@test.expect_error(() => @comparator.top_k(t, axis=-3)))
  ignore(@test.expect_error(() => @comparator.top_k(t, k=-1)))
  ignore(
    @test.expect_error(() => @comparator.top_k(t, k_by_name={ "typo": 0 })),
  )
  ignore(
    @test.expect_error(() => @comparator.top_k(t, axis_by_name={ "typo": 0 })),
  )
  ignore(@test.expect_error(() => @comparator.top_k(one([], [1]))))
}

///|
test "rank tolerances apply independently to each final-axis row" {
  let reference = one([2, 3], [0, 1, 2, 2, 1, 0])
  let actual = one([2, 3], [1, 0, 7, 1, 0, 2])
  let r = @comparator.compare_indices(reference, actual, index_tolerance=1)
  let stats = r.checks[0].indices.unwrap()
  assert_true(!r.passed && stats.checked == 4 && stats.mismatches == 1)
  assert_true(
    stats.samples[0].index == [1, 0] &&
    stats.samples[0].observed_rank == Some(2),
  )
  let loose = @comparator.compare_indices(reference, actual, index_tolerance=3)
  assert_true(loose.passed && loose.checks[0].indices.unwrap().checked == 0)
  let missing = @comparator.compare_indices(reference, actual).checks[0].indices.unwrap()
  assert_true(missing.samples[2].observed_rank is None)
}

///|
test "indices compare original shapes before clamping and prefer same position for duplicates" {
  let r = @comparator.compare_indices(
    one([3], [1, 2, 3]),
    one([2], [1, 2]),
    top_k=2,
  )
  assert_true(
    !r.passed &&
    r.checks[0].status == "shape_mismatch" &&
    r.checks[0].indices is None,
  )
  let a = one([4], [1, 0, 1, 2])
  let b = one([4], [1, -0.0, 1, 0])
  assert_true(@comparator.compare_indices(a, b, index_tolerance=1).passed)
  let c = one([4], [1, 0, 2, 1])
  let d = @comparator.compare_indices(a, c, index_tolerance=1)
  assert_true(
    !d.passed &&
    d.checks[0].indices.unwrap().samples[0].observed_rank == Some(0),
  )
  for
    value in [
      0.5, 2147483648.0, -2147483649.0, @double.infinity, @double.not_a_number,
    ] {
    ignore(
      @test.expect_error(() => {
        @comparator.from_tensors([
          { name: "bad", dtype: "int32", shape: [], data: [value], },
        ])
      }),
    )
  }
}
