// SPDX-License-Identifier: Apache-2.0

///|
test "config and model validation precede loading the runtime" {
  ignore(@test.expect_error(() => @onnxrt.options(provider="unknown")))
  ignore(@test.expect_error(() => @onnxrt.options(optimization="maybe")))
  ignore(@test.expect_error(() => @onnxrt.options(device=1)))
  ignore(@test.expect_error(() => @onnxrt.options(provider="cuda", device=-1)))
  ignore(@test.expect_error(() => @onnxrt.options(threads=-1)))
  ignore(@test.expect_error(() => @onnxrt.inspect(Memory(b""))))
  ignore(@test.expect_error(() => @onnxrt.inspect(File(""))))
  ignore(@test.expect_error(() => @onnxrt.inspect(File("a\u{0000}b"))))
}

///|
test "a missing library fails on activation and leaves the runner reusable" {
  let settings = @onnxrt.options(library="./__mtc_nonexistent_library__")
  let r = @onnxrt.runner(Memory(b"abc"), settings~)
  for _ in 0..<3 {
    ignore(@test.expect_error(() => r.activate()))
    assert_false(r.is_active())
    r.deactivate()
  }
}
