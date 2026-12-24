// SPDX-License-Identifier: Apache-2.0

///|
test "network output selection validates and snapshots its arguments" {
  let names = ["scores", "best*"]
  let outputs = select_outputs(names~, exclude=["best3"])
  names[0] = "changed"
  assert_false(outputs.all)
  assert_true(outputs.names == ["scores", "best*"])
  assert_true(outputs.exclude == ["best3"])
  assert_true(select_outputs(names=["*"]).all)
  assert_true(select_outputs(names=["mark", "all"]).all)
  assert_false(select_outputs(names=["a", "*"]).all)
  let types = select_outputs(layer_types=["topk", "Activation"])
  assert_true(types.layer_types == ["TOPK", "ACTIVATION"])
  ignore(config(outputs=types))
  ignore(@test.expect_error(() => select_outputs()))
  ignore(@test.expect_error(() => select_outputs(names=[""])))
  ignore(@test.expect_error(() => select_outputs(exclude=["bad\u0000"])))
  ignore(
    @test.expect_error(() => select_outputs(names=["s"], layer_types=["TOPK"])),
  )
}

///|
test "reject modules that ignore output selection requests" {
  let choice = Some(select_outputs(names=["scores"]))
  verify_selection({}, None)
  verify_selection({ "selected_outputs": ["scores"] }, choice)
  let invalid : Array[Json] = [
    {},
    { "selected_outputs": [] },
    { "selected_outputs": [1] },
  ]
  for response in invalid {
    ignore(@test.expect_error(() => verify_selection(response, choice)))
  }
}
