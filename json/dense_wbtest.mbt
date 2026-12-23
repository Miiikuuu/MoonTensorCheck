// SPDX-License-Identifier: Apache-2.0

///|
fn check_decimal(token : String) -> Unit raise {
  guard @core_json.parse(token) is Number(expected, ..) else {
    fail("expected a JSON number")
  }
  let got = decimal_value(token)
  assert_true(
    got.reinterpret_as_uint64() == expected.reinterpret_as_uint64(),
    msg="\{token}: \{got} instead of \{expected}",
  )
}

///|
test "dense numbers agree bit for bit with core JSON at binary64 boundaries" {
  for
    token in [
      "0", "-0", "-0.0", "-0e+9", "0.000000000000000001", "0.999999999999999999",
      "9007199254740991", "9007199254740992", "9007199254740993", "9999999999999999999",
      "18446744073709551615", "18446744073709551616", "1.7976931348623157e308", "5e-324",
      "-1e-500", "-2.2250738585072014e-308", "1.0000000000000002", "0.1000000000000000055511151231257827021181583404541015625",
    ] {
    check_decimal(token)
  }
  // Probe rounding boundaries for each scale and signs on each backend.
  for bits in 53..<=63 {
    for delta in -12..<=12 {
      let digits = ((1UL << bits) + delta.to_int64().reinterpret_as_uint64()).to_string()
      for p in 1..<digits.length() {
        let token = "\{digits[:p]}.\{digits[p:]}"
        check_decimal(if delta < 0 { "-" + token } else { token })
      }
    }
  }
  for p in 0..<=30 {
    check_decimal("1E-\{p}")
    check_decimal("-9007199254740993e-\{p}")
    check_decimal("9999999999999999999e-\{p}")
    check_decimal("1.0000000000000002e+\{p}")
  }
  check_decimal("1.2345678901234567e-08")
  check_decimal("-4.1234567890123456E-011")
  check_decimal("-0.00e+010")
  check_decimal("1.2e-0008")
}

///|
test "dense buffers preserve order, special values, empty arrays and metadata" {
  let text =
    #|{"tensors":[
    #|  {"data" : [ -0, 1.25, -2E+12, 1e-5 ],
    #|   "name":"🧪层","dtype":"float64","shape":[2, 2]},
    #|  {"dtype":"float16","shape":[0],"data":[   ],"name":"empty"},
    #|  {"name":"other","shape":[6],"dtype":"float32",
    #|   "data":["NaN","Inf","+Inf","Infinity","-Inf","-Infinity"]}
    #|]}
  let result = dense_tensors(text).unwrap()
  let standard = document(text).tensors.map(raw => raw.decode())
  assert_true(result.length() == standard.length())
  for i, t in result {
    let expected = standard[i]
    assert_true(
      t.name == expected.name &&
      t.shape == expected.shape &&
      t.dtype == expected.dtype,
    )
    assert_true(t.data.length() == expected.data.length())
    for j, value in t.data {
      assert_true(
        value.reinterpret_as_uint64() ==
        expected.data[j].reinterpret_as_uint64(),
      )
    }
  }
}

///|
test "escaped tensor names use dense buffers but escaped keys and unrelated arrays fall back" {
  let text =
    #|{"tensors":[{"name":"\u5c42\"data\":[42]","shape":[1],"dtype":"float32","data":[9]}]}
  let t = dense_tensors(text).unwrap()[0]
  assert_true(t.name == "层\"data\":[42]" && t.data == [9])
  let escaped =
    #|{"tensors":[{"name":"x","shape":[],"dtype":"float64","da\u0074a":[2]}]}
  let extra =
    #|{"meta":{"data":[1]},"tensors":[{"name":"x","shape":[],"dtype":"float64","data":[2]}]}
  assert_true(dense_tensors(escaped) is None)
  assert_true(dense_tensors(extra) is None)
}
