// SPDX-License-Identifier: Apache-2.0

///|
test "profiles check rank and ordering and default selectors to opt" {
  let exact = @trt.shape_range([1, 2])
  assert_true(exact.min == exact.max)
  let batch = @trt.shape_range([4, 2], min=[1, 2], max=[64, 2])
  ignore(@trt.config(profiles=[{ "x": batch }, { "x": exact }]))
  ignore(@test.expect_error(() => @trt.shape_range([1, 2], min=[1])))
  ignore(@test.expect_error(() => @trt.shape_range([4], max=[2])))
  ignore(@test.expect_error(() => @trt.config(profiles=[{ " ": exact }])))
}

///|
test "builder checks are independent of the installed SDK" {
  ignore(@test.expect_error(() => @trt.config(fp16=true, strongly_typed=true)))
  ignore(@test.expect_error(() => @trt.config(optimization_level=6)))
  ignore(@test.expect_error(() => @trt.config(workspace=-1L)))
  ignore(@test.expect_error(() => @trt.config(precisions={ "add": "float32" })))
  ignore(@test.expect_error(() => @trt.options(device=-1)))
  ignore(@test.expect_error(() => @trt.options(profile=-1)))
  ignore(@test.expect_error(() => @trt.options(plugins=["test\u0000"])))
  ignore(@test.expect_error(() => @trt.options(python_plugins=["p.py"])))
  ignore(@test.expect_error(() => @trt.options(timeout_ms=0)))
  ignore(
    @test.expect_error(() => {
      @trt.options(allow_python=true, python_plugins=["a.py", "a.py"])
    }),
  )
  ignore(@trt.options(allow_python=true, python_plugins=["a.py", "b.py"]))
  ignore(
    @trt.config(
      precisions={ "add": "float32" },
      precision_constraints="prefer",
      fp16=true,
    ),
  )
}

///|
test "module loading is lazy and activation failure unwinds the runner" {
  let settings = @trt.options(library="/missing/mtc/no-such-module.so")
  let runner = @trt.runner(File("model.engine"), settings~)
  assert_false(runner.is_active())
  for _ in 0..<2 {
    ignore(@test.expect_error(() => runner.activate()))
    assert_false(runner.is_active())
  }
  ignore(@test.expect_error(() => @trt.inspect(Memory(b""), settings~)))
  ignore(@test.expect_error(() => @trt.build(File(""), settings~)))
}
