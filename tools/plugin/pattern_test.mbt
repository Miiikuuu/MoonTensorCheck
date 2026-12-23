// SPDX-License-Identifier: Apache-2.0

///|
// A tiny Identity with one input and one output.
let model_bytes = b"\x08\x09\x3a\x3f\x0a\x10\x0a\x01\x78\x12\x01\x79\x22\x08\x49\x64\x65\x6e\x74\x69\x74\x79\x12\x01\x78\x5a\x13\x0a\x01\x78\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x02\x62\x13\x0a\x01\x79\x12\x0e\x0a\x0c\x08\x01\x12\x08\x0a\x02\x08\x01\x0a\x02\x08\x02\x42\x04\x0a\x00\x10\x11"

///|
let rule =
  #|{
  #|  "name":"my_plugin","op":"Custom","domain":"custom","opset":3,
  #|  "nodes":[{"op":"Identity","inputs":["X"],"outputs":["Y"]}],
  #|  "inputs":["X"],"outputs":["Y"],
  #|  "attributes":{"id":9007199254740993,"scale":1.0}
  #|}

///|
test "match, exchange config, import an opset and replace" {
  let model = @onnx.parse(model_bytes)
  let matches = @plugin.find(model, [@plugin.pattern(rule)])
  assert_eq(matches.length(), 1)
  assert_eq(matches[0].instances.length(), 1)
  let config = @plugin.encode_config(matches)
  assert_true(config.contains("9007199254740993"))
  let result = @plugin.replace(model, @plugin.parse_config(config))
  assert_eq(result.info().opsets[1].version, 3)
  let node = result.info().nodes[0]
  assert_eq(node.op, "Custom")
  assert_eq(node.domain, "custom")
  assert_eq(node.inputs[0], "x")
  assert_eq(node.outputs[0], "y")
  assert_true(node.attributes.any(a => a.name == "scale" && a.kind == "float"))
  assert_true(
    node.attributes.any(a => {
      a.name == "id" && a.value.stringify() == "9007199254740993"
    }),
  )
  assert_eq(model.serialize(), model_bytes)
}

///|
test "invalid rules, duplicate documents and dependency conflicts" {
  for
    (key, value) in [
      ("\"X\"", "\"\""),
      ("my_plugin", ".."),
      ("Identity", ""),
      ("nodes", "bad"),
      (
        "\"inputs\":[\"X\"],\"outputs\":[\"Y\"],", "\"inputs\":[\"Z\"],\"outputs\":[\"Y\"],",
      ),
      ("\"scale\":1.0", "\"scale\":[]"),
    ] {
    ignore(
      @test.expect_error(() => @plugin.pattern(rule.replace(old=key, new=value))),
    )
  }
  let model = @onnx.parse(model_bytes)
  let matches = @plugin.find(model, [@plugin.pattern(rule)])
  let first = matches[0]
  let second = { ..first, name: "alt", }
  let text = @plugin.encode_config([first, second])
  let all = @plugin.parse_config(text)
  assert_eq(all.length(), 2)
  ignore(@test.expect_error(() => @plugin.replace(model, all)))
  ignore(@test.expect_error(() => @plugin.encode_config([first, first])))
  assert_eq(@plugin.parse_config("").length(), 0)
}

///|
test "a rule predicate must not collapse neighboring int64 values" {
  let model = @onnx.parse(model_bytes)
  let installed = @plugin.replace(
    model,
    @plugin.find(model, [@plugin.pattern(rule)]),
  )
  let select =
    #|{"name":"selector","op":"Identity","inputs":["x"],"outputs":["y"],
    #|"nodes":[{"op":"Custom","domain":"custom","inputs":["x"],"outputs":["y"],
    #|"attributes":{"id":9007199254740993}}]}
  let other = select.replace(old="9007199254740993", new="9007199254740992")
  assert_eq(
    @plugin.find(installed, [@plugin.pattern(select)])[0].instances.length(),
    1,
  )
  assert_eq(
    @plugin.find(installed, [@plugin.pattern(other)])[0].instances.length(),
    0,
  )
}

///|
test "bounded search skips failures, keeps the baseline on ties and checks verdict order" {
  let first = @plugin.find(@onnx.parse(model_bytes), [@plugin.pattern(rule)])[0]
  let candidates = [
    first,
    { ..first, name: "second", },
    { ..first, name: "third", },
  ]
  let search = @plugin.search(candidates, baseline_ms=10)
  ignore(@test.expect_error(() => search.record(Some(9))))
  assert_eq(search.next().unwrap().length(), 1)
  ignore(@test.expect_error(() => search.next()))
  assert_false(search.record(None))
  assert_eq(search.next().unwrap()[0].name, "second")
  assert_true(search.record(Some(6)))
  assert_eq(search.next().unwrap().length(), 2)
  assert_false(search.record(Some(6)))
  assert_true(search.next() is None)
  assert_eq(search.count(), 4)
  assert_eq(search.selected()[0].name, "second")
  assert_eq(search.improvement(), 0.4)
  let all = @plugin.search(
    candidates,
    baseline_ms=10,
    mode="exhaustive",
    threshold=0,
  )
  while all.next() is Some(items) {
    ignore(all.record(Some(10.0 - items.length().to_double())))
  }
  assert_eq(all.count(), 8)
  assert_eq(all.best_ms(), 7.0)
  let limited = @plugin.search(
    candidates,
    baseline_ms=10,
    mode="exhaustive",
    max_combinations=2,
  )
  ignore(limited.next())
  assert_false(limited.record(Some(11)))
  assert_true(limited.next() is None)
  assert_eq(limited.selected().length(), 0)
  let early = @plugin.search(
    candidates,
    baseline_ms=10,
    mode="exhaustive",
    threshold=0.1,
  )
  ignore(early.next())
  assert_true(early.record(Some(8)))
  assert_true(early.next() is None)
}

///|
test "floating point attributes keep their type in JSON and YAML" {
  let input =
    #|{"name":"a","op":"P","instances":[{"inputs":["x"],"outputs":["y"],
    #|"attributes":{"epsilon":1e-8,"values":[1.2E10,1.0]}}]}
  let yaml = @plugin.encode_config(@plugin.parse_config(input))
  assert_true(yaml.contains("1.0e-8"))
  assert_true(yaml.contains("1.2e+10"))
  assert_true(yaml.contains("1.0"))
}

///|
test "two occurrences in one rule can be measured and replayed independently" {
  let choices = @plugin.parse_config(
    (
      #|{"name":"copies","op":"Identity","instances":[
      #|{"inputs":["x"],"outputs":["h"]},{"inputs":["h"],"outputs":["y"]}]}
    ),
  )
  let scan = @plugin.search(
    choices,
    baseline_ms=5,
    mode="exhaustive",
    threshold=0,
  )
  let first = scan.next().unwrap()[0]
  assert_eq(first.instances[0].outputs[0], "h")
  assert_false(scan.record(None))
  let second = scan.next().unwrap()[0]
  assert_eq(second.instances[0].outputs[0], "y")
  assert_true(scan.record(Some(4)))
  let both = scan.next().unwrap()
  assert_eq(both.length(), 1)
  assert_eq(both[0].instances.length(), 2)
  assert_false(scan.record(Some(4.5)))
  assert_true(scan.next() is None)
  assert_eq(scan.count(), 4)
  assert_eq(scan.selected()[0].instances.length(), 1)
  assert_eq(scan.selected()[0].instances[0].outputs[0], "y")
}
