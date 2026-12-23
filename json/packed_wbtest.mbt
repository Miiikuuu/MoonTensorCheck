// SPDX-License-Identifier: Apache-2.0

///|
test "direct and core Base64 agree for lengths around every padding boundary" {
  for n in 1..<520 {
    let bytes = Bytes::makei(n, i => ((i * 251 + n * 173) % 256).to_byte())
    let code = @base64.encode(bytes)
    let encoded = @utf8.encode(code)
    assert_true(unpack(code[:], code.length()) == Some(bytes))
    assert_true(unpack(encoded[:], encoded.length()) == Some(bytes))
  }
  for
    bad in [
      "YQ==YQ==", "QQ=A", "a===", "//////==", "YWF=", "ÄÄ==", "A==A", "....", "AA A",
      "AA?A", "A\\AA", "A!AA", "AAA中",
    ] {
    let encoded = @utf8.encode(bad)
    assert_true(unpack(bad[:], bad.length()) is None)
    assert_true(unpack(encoded[:], encoded.length()) is None)
  }
}

///|
test "packed runs retain payload order and reject ambiguous metadata" {
  let left = @comparator.from_tensors([
    {
      name: "x",
      shape: [1027],
      dtype: "float64",
      data: ReadOnlyArray::makei(1027, i => i.to_double()),
    },
    { name: "array", shape: [], dtype: "int32", data: [7], },
  ])
  let right = @comparator.from_tensors([
    { name: "array", shape: [], dtype: "int32", data: [8], },
    {
      name: "x",
      shape: [1027],
      dtype: "float64",
      data: ReadOnlyArray::makei(1027, i => i.to_double() + 1),
    },
  ])
  let runs = @comparator.from_runs([
    { name: "A", iterations: [{ outputs: left, runtime: None, }], },
    { name: "B", iterations: [{ outputs: right, runtime: Some(0.1), }], },
  ])
  let text = polygraphy_json(runs)
  let bytes = @utf8.encode(text)
  assert_true(packed_runs(text) is Some(_))
  assert_true(packed_bytes(bytes) is Some(_))
  for result in [parse_runs_bytes(bytes), parse_runs(text)] {
    let first = result.runners[0].iterations[0]
    let second = result.runners[1].iterations[0]
    assert_true(first.outputs.get("x").unwrap().data[1026] == 1026.0)
    assert_true(second.outputs.get("array").unwrap().data[0] == 8.0)
    assert_true(second.outputs.get("x").unwrap().data[1026] == 1027.0)
    assert_true(second.runtime == Some(0.1) && first.runtime is None)
  }
  let escaped = text.replace(old="\"array\":", new="\"arr\\u0061y\":")
  assert_true(packed_runs(escaped) is None)
  assert_true(parse_runs(escaped).runners.length() == 2)
  let broken = text.replace(
    old="\"array\":\"",
    new="\"array\":\"\", \"ignored\":\"",
  )
  assert_true(
    packed_runs(broken) is None && packed_bytes(@utf8.encode(broken)) is None,
  )
  let rejected = parse_runs(broken) catch { _ => return }
  fail("invalid arrays passed for \{rejected.runners.length()} runners")
}
