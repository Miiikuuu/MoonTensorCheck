// SPDX-License-Identifier: Apache-2.0

///|
fn tensor(name : String, matrix : @mutable.Matrix[Double]) -> @mtc.Tensor {
  {
    name,
    shape: [matrix.row(), matrix.col()],
    dtype: "float64",
    data: ReadOnlyArray::from_array(matrix.to_array()),
  }
}

///|
test "Cholesky factor and reconstruction match independent references" {
  let a = @mutable.Matrix::from_2d_array([
    [4.0, 12.0, -16.0],
    [12.0, 37.0, -43.0],
    [-16.0, -43.0, 98.0],
  ])
  let reference = @mtc.from_tensors([
    {
      name: "lower",
      shape: [3, 3],
      dtype: "float64",
      data: [2.0, 0.0, 0.0, 6.0, 1.0, 0.0, -8.0, 5.0, 3.0],
    },
    tensor("reconstructed", a),
  ])
  let lower = a.cholesky_decomposition().unwrap()
  let actual = @mtc.from_tensors([
    tensor("lower", lower),
    tensor("reconstructed", lower.mul(lower.transpose())),
  ])
  let report = @mtc.compare(reference, actual, atol=1.0e-12, rtol=0.0)
  assert_true(report.passed)
  assert_eq(report.checks.length(), 2)
  // Storing L as a column-major buffer preserves its shape and diagonal.
  let swapped = @mtc.from_tensors([
    tensor("lower", lower.transpose()),
    tensor("reconstructed", lower.mul(lower.transpose())),
  ])
  let failure = @mtc.compare(reference, swapped, atol=1.0e-12, rtol=0.0)
  assert_false(failure.passed)
  assert_eq(failure.first_failure, Some("lower"))
  assert_eq(failure.checks[0].stats.unwrap().mismatches, 6)
  assert_eq(failure.checks[1].status, "pass")
}

///|
test "the product of a matrix and its inverse is the identity" {
  let a = @mutable.Matrix::from_2d_array([[4.0, 7.0], [2.0, 6.0]])
  let reference = @mtc.from_tensors([
    {
      name: "product",
      shape: [2, 2],
      dtype: "float64",
      data: [1.0, 0.0, 0.0, 1.0],
    },
  ])
  let product = a.mul(a.inverse().unwrap())
  let actual = @mtc.from_tensors([tensor("product", product)])
  assert_true(@mtc.compare(reference, actual, atol=1.0e-12, rtol=0.0).passed)
}
