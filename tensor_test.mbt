///|
fn one(shape : String, data : String) -> @moon_tensor_check.Tensors raise {
  @moon_tensor_check.parse(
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
    "{\"tensors\":[\{x.replace(old="float32",new="int8")}]}",
    "{\"tensors\":[{\"name\":\"x\",\"shape\":[],\"data\":[1]}]}",
  ]
  for doc in invalid {
    ignore(@test.expect_error(() => @moon_tensor_check.parse(doc)))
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
test "rank zero and empty tensors have distinct statistics" {
  let scalar = one("[]", "[2]")
  let other = one("[]", "[3]")
  let report = @moon_tensor_check.compare(scalar, other)
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.count == 1 && stats.max_abs_index == Some([]))
  assert_true(stats.samples[0].index == [])
  let empty = one("[2,0,3]", "[]")
  let ok = @moon_tensor_check.compare(empty, empty)
  assert_true(ok.passed)
  let no_data = ok.checks[0].stats.unwrap()
  assert_true(no_data.count == 0 && no_data.mismatch_ratio == 0.0)
  assert_true(no_data.max_abs_diff is None && no_data.max_abs_index is None)
}

///|
test "exact name matching, reference order, structural failures and dtype metadata" {
  let baseline = @moon_tensor_check.parse(
    (
      #|{"tensors":[
      #|  {"name":"z","shape":[1],"dtype":"float32","data":[3]},
      #|  {"name":"a","shape":[1,1],"dtype":"float32","data":[4]},
      #|  {"name":"b","shape":[1],"dtype":"float32","data":[5]}]}
    ),
  )
  let actual = @moon_tensor_check.parse(
    (
      #|{"tensors":[
      #|  {"name":"B","shape":[1],"dtype":"float32","data":[5]},
      #|  {"name":"a","shape":[1],"dtype":"float32","data":[4]},
      #|  {"name":"z","shape":[1],"dtype":"bfloat16","data":[3]}]}
    ),
  )
  let report = @moon_tensor_check.compare(baseline, actual)
  assert_false(report.passed)
  assert_true(report.first_failure == Some("a"))
  assert_true(report.checks.map(c => c.name) == ["z", "a", "b", "B"])
  assert_true(
    report.checks.map(c => c.status) ==
    ["pass", "shape_mismatch", "missing", "unexpected"],
  )
  assert_true(report.checks[1].stats is None)
  // A caller can edit its report without corrupting future comparisons.
  report.checks[0].reference.unwrap().shape[0] = 2
  assert_true(@moon_tensor_check.compare(baseline, baseline).passed)
  assert_true(
    @moon_tensor_check.compare(baseline, actual).checks[0].status == "pass",
  )
}

///|
test "inclusive absolute OR relative bounds with reference as denominator" {
  let baseline = one("[4]", "[0,-8,1,1]")
  let actual = one("[4]", "[0.125,-9,1.2,1.125]")
  let report = @moon_tensor_check.compare(
    baseline,
    actual,
    atol=0.125,
    rtol=0.125,
  )
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.mismatches == 1 && stats.mismatch_ratio == 0.25)
  assert_true(stats.samples[0].index == [2])
  assert_true(
    stats.max_abs_diff == Some(1.0) && stats.max_abs_index == Some([1]),
  )
  let a = one("[]", "[7]")
  let b = one("[]", "[8]")
  assert_false(@moon_tensor_check.compare(a, b, atol=0, rtol=0.125).passed)
  assert_true(@moon_tensor_check.compare(b, a, atol=0, rtol=0.125).passed)
}

///|
test "zero denominator uses epsilon but tiny nonzero values retain their scale" {
  let baseline = one("[2]", "[0,1e-300]")
  let actual = one("[2]", "[2.220446049250313e-16,3e-300]")
  let stats = @moon_tensor_check.compare(baseline, actual, atol=0, rtol=1).checks[0].stats.unwrap()
  assert_true(stats.mismatches == 1 && stats.samples[0].index == [1])
}

///|
test "NaN always fails, equal signed infinities require opt-in" {
  let baseline = one("[5]", "[\"NaN\",\"Inf\",\"-Inf\",0,\"Inf\"]")
  let actual = one("[5]", "[\"NaN\",\"+Inf\",\"-Infinity\",\"Inf\",\"-Inf\"]")
  let strict = @moon_tensor_check.compare(baseline, actual).checks[0].stats.unwrap()
  assert_true(
    strict.mismatches == 5 && strict.nan_pairs == 1 && strict.inf_pairs == 4,
  )
  let relaxed = @moon_tensor_check.compare(baseline, actual, equal_inf=true).checks[0].stats.unwrap()
  assert_true(relaxed.mismatches == 3)
  assert_true(relaxed.samples.map(x => x.index) == [[0], [3], [4]])
  let nan = one("[]", "[\"NaN\"]")
  assert_true(
    @moon_tensor_check.compare(nan, nan).checks[0].stats.unwrap().max_abs_diff
    is None,
  )
}

///|
test "bounded samples never truncate counts or the maximum index" {
  let baseline = one("[2,2,3]", "[0,0,0,0,0,0,0,0,0,0,0,0]")
  let actual = one("[2,2,3]", "[1,1,1,1,1,1,1,1,1,1,1,9]")
  let stats = @moon_tensor_check.compare(baseline, actual).checks[0].stats.unwrap()
  assert_true(stats.mismatches == 12 && stats.samples.length() == 10)
  assert_true(stats.samples[9].index == [1, 1, 0])
  assert_true(stats.max_abs_index == Some([1, 1, 2]))
}

///|
test "reject invalid tolerances" {
  let baseline = one("[]", "[0]")
  for tol in [-1.0, @double.infinity, @double.not_a_number] {
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.compare(baseline, baseline, atol=tol)
      }),
    )
    ignore(
      @test.expect_error(() => {
        @moon_tensor_check.compare(baseline, baseline, rtol=tol)
      }),
    )
  }
}
