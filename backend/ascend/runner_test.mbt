// SPDX-License-Identifier: Apache-2.0

///|
test "OM arguments are checked before runtime discovery" {
  ignore(@test.expect_error(() => @ascend.options(device=-1)))
  ignore(@test.expect_error(() => @ascend.options(library="bad\u{0000}path")))
  ignore(@test.expect_error(() => @ascend.runner(" ")))
  ignore(@test.expect_error(() => @ascend.inspect("bad\u{0000}file")))
}

///|
test "a missing AscendCL library does not activate or poison a runner" {
  let path = "./__mtc_nonexistent_ascend_library__"
  let settings = @ascend.options(library=path)
  let runner = @ascend.runner("test.om", settings~)
  assert_eq(runner.name(), "ascend")
  for _ in 0..<2 {
    ignore(@test.expect_error(() => runner.activate()))
    assert_false(runner.is_active())
    runner.deactivate()
  }
  ignore(@test.expect_error(() => @ascend.runtime(library=path)))
}
