// SPDX-License-Identifier: Apache-2.0

///|
test "CUDA sizes use packed byte limits before device allocation" {
  assert_eq(checked_size([], F32), 4)
  assert_eq(checked_size([4, 2], I64), 64)
  assert_eq(checked_size([0, 1024], F16), 0)
  assert_eq(checked_size([@int.MAX_VALUE, 2, 0], F64), 0)
  assert_eq(checked_size([@int.MAX_VALUE], U8), @int.MAX_VALUE)
  ignore(@test.expect_error(() => checked_size([2, -3], F16)))
  ignore(@test.expect_error(() => checked_size([@int.MAX_VALUE], U16)))
  ignore(@test.expect_error(() => checked_size([1_000_000, 1_000_000], U8)))
}
