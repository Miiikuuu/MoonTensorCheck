// SPDX-License-Identifier: Apache-2.0

///|
test "generate editable scripts with no runtime or model installed" {
  let graph = @template.onnx_gs("a b.onnx", cleanup=true)
  assert_true(graph.contains("def transform("))
  let network = @template.trt_network()
  assert_true(network.contains("def load_network()"))
  let config = @template.trt_config(@trt.config(fp16=true))
  assert_true(config.contains("def load_config(builder, network)"))
  assert_false(config.contains("import polygraphy"))
  ignore(@test.expect_error(() => @template.onnx_gs("a", destination="a")))
  ignore(@test.expect_error(() => @template.trt_network(plugins=[""])))
  ignore(
    @test.expect_error(() => {
      @template.trt_config(@trt.config(), calibration_cache="file")
    }),
  )
  ignore(
    @test.expect_error(() => {
      @template.trt_config(@trt.config(collect_tactics=true))
    }),
  )
}
