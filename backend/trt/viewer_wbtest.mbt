// SPDX-License-Identifier: Apache-2.0

///|
test "raw and wrapped inspector views match without mutating the source" {
  let inspector : Json = {
    "Layers": [
      {
        "Name": "</script>__TITLE__",
        "LayerType": "Reformat",
        "Inputs": [{ "Name": "x", "Dimensions": [1, 4] }],
        "Outputs": [{ "Name": "y", "Datatype": "Half", "Format": "HWC8" }],
        "TacticValue": "0x11",
      },
    ],
    "Bindings": ["x", "y"],
  }
  let before = inspector.stringify()
  let page = visualize(inspector)
  assert_true(page == visualize({ "inspector": inspector }))
  assert_true(page.contains("Half HWC8"))
  assert_true(page.contains("0x11"))
  assert_true(page.contains("\\u003c/script>__TITLE__"))
  assert_true(!page.contains("</script>__TITLE__"))
  assert_eq(inspector.stringify(), before)
}

///|
test "saved inspection must have an unambiguous type" {
  for
    doc in [
      Json::null(),
      { "Layers": [], "layers": [] },
      { "inspector": {}, "layers": [] },
      { "inspector": {}, "Layers": [] },
      { "Layers": ["name only"] },
    ] {
    ignore(@test.expect_error(() => visualize(doc)))
  }
}
