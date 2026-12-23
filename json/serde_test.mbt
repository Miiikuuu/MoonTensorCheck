// SPDX-License-Identifier: Apache-2.0

///|
fn one(shape : String, data : String) -> @comparator.Tensors raise {
  @json.parse(
    "{\"tensors\":[{\"name\":\"x\",\"shape\":\{shape},\"dtype\":\"float64\",\"data\":\{data}}]}",
  )
}

///|
test "reject invalid documents, duplicate keys, blank names and duplicate names" {
  let x =
    #|{"name":"x","shape":[],"dtype":"float32","data":[1]}
  let invalid = [
    "not json",
    "{}",
    "{\"tensors\":[]}",
    "{\"tensors\":[],\"tensors\":[\{x}]}",
    "{\"tensors\":[\{x},\{x}]}",
    "{\"tensors\":[\{x.replace(old="\"x\"",new="\" \"")}]}",
    "{\"tensors\":[\{x.replace(old="float32",new="complex64")}]}",
    "{\"tensors\":[{\"name\":\"x\",\"shape\":[],\"data\":[1]}]}",
  ]
  for doc in invalid {
    ignore(@test.expect_error(() => @json.parse(doc)))
  }
}

///|
test "validate dimensions and flat data before comparison" {
  for
    (shape, data) in [
      ("[2,3]", "[1,2]"),
      ("[]", "[]"),
      ("[-1,0]", "[]"),
      ("[1.5]", "[0]"),
      ("[2147483648]", "[]"),
      ("[65536,65536]", "[]"),
      ("[1]", "[[1]]"),
      ("[1]", "[null]"),
      ("[1]", "[true]"),
      ("[1]", "[\"1\"]"),
      ("[1]", "[1e999]"),
    ] {
    ignore(@test.expect_error(() => one(shape, data)))
  }
}

///|
test "preserve IEEE special strings across equivalent spellings" {
  let baseline = one("[5]", "[\"Inf\",\"+Inf\",\"-Inf\",\"NaN\",2]")
  let actual = one("[5]", "[\"Infinity\",\"Inf\",\"-Infinity\",\"NaN\",2]")
  let report = @comparator.compare(baseline, actual, equal_inf=true)
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.inf_pairs == 3 && stats.nan_pairs == 1)
  assert_true(stats.mismatches == 1 && stats.samples[0].index == [3])
  assert_true(stats.max_abs_diff == Some(0.0))
}

///|
test "bad data identifies both tensor and flat index" {
  let error = @test.expect_error(() => one("[2]", "[1,\"bad\"]"))
  guard error is @comparator.InvalidInput(message) else {
    fail("expected input error")
  }
  assert_true(message.contains("x: invalid data[1]"))
}

///|
test "large documents retain strict JSON grammar and data indices" {
  let padding = " ".repeat(4096)
  for
    item in [
      "+1", ".5", "1.", "3E", "3E+", "1_2", "0x01", "02", "-00", "1e999", "", "null",
      "false", "3 4", "3, ", ",4", "[1]", "NaN", "\"+Infinity\"",
    ] {
    ignore(@test.expect_error(() => one("[2]", "[1,\{padding}\{item}]")))
  }
  let invalid = @test.expect_error(() => one("[2]", "[1,\{padding}\"error\"]"))
  guard invalid is @comparator.InvalidInput(message) else {
    fail("expected indexed input error")
  }
  assert_true(message.contains("x: invalid data[1]"))
  for
    fields in [
      "\"data\":[1],\"data\":[2]", "\"data\":[1],\"da\\u0074a\":[2]", "\"data\":[1],\"meta\":{\"key\":1,\"key\":2}",
      "\"data\":[1] trailing", "\"meta\":{\"data\":[1]}", "\"meta\":{\"data\":[1]},\"data\":null",
    ] {
    let text = "\{padding}{\"tensors\":[{\"name\":\"x\",\"dtype\":\"float64\",\"shape\":[],\{fields}}]}"
    ignore(@test.expect_error(() => @json.parse(text)))
  }
}

///|
test "metadata and escapes cannot redirect a data buffer to another tensor" {
  let extra =
    #|{"meta":{"data":[42]},"tensors":[
    #|  {"name":"a","shape":[],"dtype":"float32","data":[1]},
    #|  {"name":"b","shape":[],"dtype":"float32","da\u0074a":[2]}]}
  let escaped =
    #|{"note":"\"data\":[66]","tensors":[
    #|  {"name":"a","shape":[],"dtype":"float32","data":[1]},
    #|  {"name":"b","shape":[],"dtype":"float32","data":[2]}]}
  for text in [extra, escaped] {
    let regular = @json.parse(text)
    let large = @json.parse(" ".repeat(4096) + text)
    assert_true(@comparator.compare(regular, large, atol=0, rtol=0).passed)
  }
}
