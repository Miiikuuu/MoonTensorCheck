// SPDX-License-Identifier: Apache-2.0

///|
test "debug marking is distinct from selected network outputs" {
  let names = ["conv:0", "bias"]
  let options = diagnostics(
    mark_debug=names,
    unfused=true,
    decomposable_attentions=true,
  )
  names[0] = "changed"
  assert_true(options.mark_debug == ["conv:0", "bias"])
  assert_true(options.unfused && options.decomposable_attentions)
  ignore(config(diagnostics=options, outputs=select_outputs(names=["last"])))
  verify_diagnostics(
    {
      "diagnostics": {
        "mark_debug": ["conv:0", "bias"],
        "unfused": true,
        "decomposable_attentions": true,
        "attention_inputs": [],
      },
    },
    Some(options),
  )
  ignore(@test.expect_error(() => verify_diagnostics({}, Some(options))))
  ignore(@test.expect_error(() => diagnostics()))
  ignore(@test.expect_error(() => diagnostics(mark_debug=["a", "a"])))
  ignore(@test.expect_error(() => diagnostics(mark_debug=[" "])))
  ignore(@test.expect_error(() => diagnostics(mark_debug=["x\u0000"])))
}

///|
test "capture requires an acknowledged byte limit when explicit" {
  assert_false(capture_enabled({}, None))
  assert_true(capture_limit(None) == 8388608)
  let opts = Some(options(debug_tensor_limit=32))
  assert_true(capture_enabled({ "debug_tensor_limit": 32 }, opts))
  ignore(
    @test.expect_error(() => capture_enabled({ "debug_tensor_limit": 1 }, opts)),
  )
  ignore(@test.expect_error(() => options(debug_tensor_limit=-1)))
  assert_false(
    capture_enabled(
      { "debug_tensor_limit": 0 },
      Some(options(debug_tensor_limit=0)),
    ),
  )
}
