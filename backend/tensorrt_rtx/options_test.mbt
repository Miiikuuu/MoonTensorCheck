// SPDX-License-Identifier: Apache-2.0

///|
test "TensorRT-RTX options validate without opening a device or loading Python" {
  let config = @tensorrt_rtx.config(compute_capabilities=[(8, 9), (12, 0)])
  let runner = @tensorrt_rtx.runner(Onnx("local.onnx"), builder=config)
  assert_false(runner.is_active())
  assert_eq(runner.name(), "rtx")
  let memory = @tensorrt_rtx.runner(Memory(b"delayed"), builder=config)
  assert_false(memory.is_active())
  ignore(@test.expect_error(() => @tensorrt_rtx.runner(Memory(b""))))
  ignore(@test.expect_error(() => @tensorrt_rtx.build_bytes(b"")))
  ignore(
    @test.expect_error(() => {
      @tensorrt_rtx.inspect(
        Memory(b"model"),
        settings=@tensorrt_rtx.options(profile=1),
      )
    }),
  )
  ignore(
    @test.expect_error(() => {
      @tensorrt_rtx.config(use_gpu=true, compute_capabilities=[(8, 9)])
    }),
  )
  for caps in [[(0, 1)], [(1, 10)], [(8, 9), (8, 9)]] {
    ignore(
      @test.expect_error(() => @tensorrt_rtx.config(compute_capabilities=caps)),
    )
  }
  ignore(@test.expect_error(() => @tensorrt_rtx.config(workspace=0L)))
  ignore(@test.expect_error(() => @tensorrt_rtx.options(profile=-1)))
  ignore(
    @test.expect_error(() => @tensorrt_rtx.options(specialization="always")),
  )
  ignore(
    @test.expect_error(() => {
      @tensorrt_rtx.options(load_cache="x", save_cache="x")
    }),
  )
  ignore(
    @test.expect_error(() => {
      @tensorrt_rtx.runner(Engine("x.rtx"), builder=config)
    }),
  )
  ignore(@test.expect_error(() => @tensorrt_rtx.runner(Engine(""))))
}
