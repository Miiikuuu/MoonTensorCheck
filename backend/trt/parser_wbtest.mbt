// SPDX-License-Identifier: Apache-2.0

///|
test "explicit parser mask is normalized and compatible builds add native instance normalization" {
  let parser = onnx_parser_options(flags=[
    "enable_plugin_override", "ENABLE_PLUGIN_OVERRIDE",
  ])
  assert_true(parser.flags is ["ENABLE_PLUGIN_OVERRIDE"])
  let compatible = config(parser~, version_compatible=true).parser.unwrap()
  assert_true(
    compatible.flags is ["ENABLE_PLUGIN_OVERRIDE", "NATIVE_INSTANCENORM"],
  )
  assert_true(parser.flags is ["ENABLE_PLUGIN_OVERRIDE"])
  let controls = builder_controls(hardware_compatibility_level="ampere_plus")
  let prepared = parser.for_build(controls~)
  assert_true(
    prepared.flags is ["ENABLE_PLUGIN_OVERRIDE", "NATIVE_INSTANCENORM"],
  )
  assert_true(
    config(controls~, parser=prepared).parser.unwrap().flags.length() == 2,
  )
  let report : Json = { "onnx_parser": @json.to_json(prepared) }
  verify_parser(report, Some(prepared))
  verify_parser({}, None)
  ignore(@test.expect_error(() => verify_parser(report, Some(parser))))
  ignore(@test.expect_error(() => verify_parser({}, Some(prepared))))
}

///|
test "explicit NONE keeps the requested mask unless version compatibility is active" {
  let controls = builder_controls(hardware_compatibility_level="none")
  let parser = onnx_parser_options(flags=["ENABLE_PLUGIN_OVERRIDE"])
  let normal = config(parser~, controls~).parser.unwrap()
  assert_true(normal.flags == parser.flags)
  let portable = config(parser~, controls~, version_compatible=true).parser.unwrap()
  assert_true(
    portable.flags is ["ENABLE_PLUGIN_OVERRIDE", "NATIVE_INSTANCENORM"],
  )
  let plugin = onnx_parser_options(
    flags=["ENABLE_PLUGIN_OVERRIDE"],
    plugin_instancenorm=true,
  )
  let enabled = config(parser=plugin, controls~).parser.unwrap()
  assert_true(enabled.plugin_instancenorm && enabled.flags == parser.flags)
}

///|
test "incompatible plugins and unknown parser flags fail without loading an SDK" {
  let parser = onnx_parser_options(plugin_instancenorm=true)
  ignore(config(parser~))
  ignore(@test.expect_error(() => config(parser~, version_compatible=true)))
  ignore(
    @test.expect_error(() => {
      config(
        parser~,
        controls=builder_controls(
          hardware_compatibility_level="same_compute_capability",
        ),
      )
    }),
  )
  ignore(@test.expect_error(() => onnx_parser_options(flags=["unknown"])))
  ignore(
    @test.expect_error(() => {
      onnx_parser_options(flags=["REPORT_CAPABILITY_DLA"])
    }),
  )
}
