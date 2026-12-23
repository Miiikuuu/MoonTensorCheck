// SPDX-License-Identifier: Apache-2.0

///|
test "validate named tensors before indexing" {
  let x : @comparator.Tensor = {
    name: "x",
    shape: [2],
    dtype: "float32",
    data: [1.0, 2.0],
  }
  for
    inputs in [
      [],
      [x, x],
      [{ ..x, name: " ", }],
      [{ ..x, dtype: "complex64", }],
      [{ ..x, shape: [-1], }],
      [{ ..x, shape: [3], }],
    ] {
    ignore(@test.expect_error(() => @comparator.from_tensors(inputs)))
  }
}

///|
test "mutating the caller's list cannot alter the validated name index" {
  let x : @comparator.Tensor = {
    name: "x",
    shape: [],
    dtype: "float64",
    data: [2.0],
  }
  let entries = [x]
  let baseline = @comparator.from_tensors(entries)
  entries[0] = { ..x, name: "other", }
  let report = @comparator.compare(baseline, @comparator.from_tensors(entries))
  assert_true(report.checks.map(c => c.name) == ["x", "other"])
  assert_true(report.checks.map(c => c.status) == ["missing", "unexpected"])
}

///|
test "a zero dimension suppresses overflow but never masks a negative dimension" {
  let x : @comparator.Tensor = {
    name: "empty",
    shape: [65536, 65536, 0],
    dtype: "float32",
    data: [],
  }
  let baseline = @comparator.from_tensors([x])
  assert_true(@comparator.compare(baseline, baseline).passed)
  ignore(
    @test.expect_error(() => {
      @comparator.from_tensors([{ ..x, shape: [0, -1], }])
    }),
  )
}
