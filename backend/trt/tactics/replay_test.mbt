// SPDX-License-Identifier: Apache-2.0

///|
fn sample(id : String, stride~ : Int32 = 1) -> String {
  (
    $|{"replay":{"relu":{"implementation":9223372036854775807,"tactic":\{id},"inputs":[{"dtype":"DataType.FLOAT","strides":[\{stride}],"vectorized_dim":-1,"components_per_element":1,"polygraphy_class":"TensorInfo"}],"outputs":[],"polygraphy_class":"Algorithm"}},"polygraphy_class":"TacticReplayData"}
  )
}

///|
test "numbers above the exact double range remain distinct" {
  let a = @tactics.parse(sample("9007199254740992"))
  let b = @tactics.parse(sample("9007199254740993"))
  let c = @tactics.parse(sample("9007199254740992", stride=2))
  let d = @tactics.difference([a], [a, b, b, c])
  assert_eq(d["relu"].length(), 2)
  assert_eq(d["relu"][0].tactic.value, 9007199254740993L)
  let text = @json.to_json(b).stringify()
  assert_true(text.contains("9223372036854775807"))
  let copy = @tactics.parse(text)
  assert_true(copy.replay["relu"] == b.replay["relu"])
  ignore(@tactics.parse(sample("-9223372036854775808")))
}

///|
test "malformed, fractional and overflowing identifiers are rejected" {
  for token in ["1.5", "null", "true", "\"1\"", "9223372036854775808"] {
    ignore(@test.expect_error(() => @tactics.parse(sample(token))))
  }
  ignore(@test.expect_error(() => @tactics.parse("{}")))
}
