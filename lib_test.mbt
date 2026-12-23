// SPDX-License-Identifier: Apache-2.0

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
test "in-memory and JSON tensors share the root API and report types" {
  let x : @moon_tensor_check.Tensor = {
    name: "logits",
    shape: [1, 2],
    dtype: "float32",
    data: [1.0, 2.0],
  }
  let baseline : @moon_tensor_check.Tensors = @moon_tensor_check.from_tensors([
    x,
  ])
  let actual = @moon_tensor_check.parse(
    (
      #|{"tensors":[{"name":"logits","shape":[1,2],"dtype":"float16","data":[1,2.5]}]}
    ),
  )
  let report : @moon_tensor_check.Report = @moon_tensor_check.compare(
    baseline, actual,
  )
  let check : @moon_tensor_check.Check = report.checks[0]
  let info : @moon_tensor_check.TensorInfo = check.reference.unwrap()
  let stats : @moon_tensor_check.Stats = check.stats.unwrap()
  let sample : @moon_tensor_check.Sample = stats.samples[0]
  assert_true(info.shape == [1, 2] && info.dtype == "float32")
  assert_true(report.first_failure == Some("logits") && sample.index == [0, 1])
  assert_true(sample.abs_diff == 0.5 && stats.mismatch_ratio == 0.5)
}

///|
test "preserve the root InvalidInput constructor for all entry points" {
  let inputs = @moon_tensor_check.from_tensors([
    { name: "x", shape: [], dtype: "float64", data: [1.0], },
  ])
  let errors : Array[@moon_tensor_check.InputError] = [
    @test.expect_error(() => @moon_tensor_check.parse("{\"tensors\":[]}")),
    @test.expect_error(() => @moon_tensor_check.from_tensors([])),
    @test.expect_error(() => {
      @moon_tensor_check.compare(inputs, inputs, atol=-1.0)
    }),
  ]
  for error in errors {
    let @moon_tensor_check.InvalidInput(message) = error
    assert_false(message.is_blank())
  }
}

///|
test "default comparison accepts identical tensors and rejects different scalar values" {
  let x : @moon_tensor_check.Tensor = {
    name: "x",
    shape: [],
    dtype: "float64",
    data: [2.0],
  }
  let baseline = @moon_tensor_check.from_tensors([x])
  let actual = @moon_tensor_check.from_tensors([{ ..x, data: [2.1], }])
  let ok = @moon_tensor_check.compare(baseline, baseline)
  assert_true(ok.passed && ok.first_failure is None)
  assert_true(ok.atol == 1.0e-5 && ok.rtol == 1.0e-5 && !ok.equal_inf)
  assert_false(@moon_tensor_check.compare(baseline, actual).passed)
  assert_true(@moon_tensor_check.compare(baseline, actual, atol=0.2).passed)
}
