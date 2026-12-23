// SPDX-License-Identifier: Apache-2.0

///|
test "a check combines return codes and output filters" {
  let default = @debug.check(["program"])
  assert_true(default.passed(0, "any"))
  assert_false(default.passed(17, ""))
  let filter = @debug.check(["program"], fail_codes=[17, 42], fail_regex=[
    "mismatch [0-9]+", "NaN",
  ])
  assert_true(filter.passed(0, "mismatch 10"))
  assert_true(filter.passed(17, "mismatch none"))
  assert_false(filter.passed(17, "error mismatch 10"))
  assert_false(filter.passed(42, "NaN in output"))
  let ignore = @debug.check(["program"], ignore_codes=[3], fail_regex=["bad"])
  assert_true(ignore.passed(3, "bad"))
  assert_false(ignore.passed(0, "bad"))
  assert_true(ignore.passed(1, "ok"))
}

///|
test "reject ambiguous or malformed checks before starting a process" {
  ignore(@test.expect_error(() => @debug.check(["cmd"], fail_regex=["["])))
  ignore(@test.expect_error(() => @debug.check(["cmd"], timeout_ms=0)))
  ignore(@test.expect_error(() => @debug.check(["cmd", "\u0000"])))
  ignore(@test.expect_error(() => @debug.check([], fail_codes=[17])))
  ignore(
    @test.expect_error(() => {
      @debug.check(["cmd"], show_output=true, hide_failure=true)
    }),
  )
  ignore(
    @test.expect_error(() => {
      @debug.check(["cmd"], fail_codes=[1], ignore_codes=[2])
    }),
  )
}
