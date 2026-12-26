// SPDX-License-Identifier: Apache-2.0

///|
// The CPU sanitizer script supplies the test runtime. A default moon test
// never activates a local device even when the machine has a CANN install.
test "packed OM sessions keep outputs and reject invalid feeds" {
  guard @env.get_env_var("MTC_ASCEND_TEST_RUNTIME") is Some(library) else {
    return
  }
  let settings = @ascend.options(library~, device=1)
  let runtime = @ascend.runtime(library~)
  assert_eq(runtime.soc, "TestNPU")
  assert_eq(runtime.device_count, 2)
  let session = @ascend.open_packed("test.om", settings~)
  defer session.close()
  assert_eq(session.info().outputs[0].name, "y")
  assert_eq(session.info().outputs[0].raw_name, "add:0:y")
  let x = @mtc.PackedTensor::from_tensor({
    name: "x",
    dtype: "float32",
    shape: [2, 2],
    data: [-1.0, 0.0, 2.5, -4.0],
  })
  let wrong_type = @mtc.PackedTensor::new(
    x.data,
    name="x",
    shape=[2, 2],
    dtype=I32,
  )
  let wrong_shape = @mtc.PackedTensor::new(
    x.data,
    name="x",
    shape=[4],
    dtype=F32,
  )
  for feed in [[], [x, x], [wrong_type], [wrong_shape]] {
    ignore(@test.expect_error(() => session.infer(feed[:])))
  }
  let (a, time) = session.infer([x])
  assert_true(time >= 0.0)
  let zeros = @mtc.PackedTensor::new(
    Bytes::make(16, 0),
    name="x",
    shape=[2, 2],
    dtype=F32,
  )
  let (b, _) = session.infer([zeros])
  session.close()
  assert_true(a[0].unpack().data == [0.125, 0.125, 2.625, 0.125])
  assert_true(a[1].unpack().data == [0.25, 2.75])
  assert_true(b[1].unpack().data == [0.25, 0.25])
  ignore(@test.expect_error(() => session.infer([x])))
}

///|
test "lazy OM runner reactivation and raw output names" {
  guard @env.get_env_var("MTC_ASCEND_TEST_RUNTIME") is Some(library) else {
    return
  }
  let settings = @ascend.options(library~, raw_names=true)
  let runner = @ascend.runner("sample.om", name="NPU", settings~)
  let feed = @mtc.from_tensors([
    { name: "x", dtype: "float32", shape: [2, 2], data: [1.0, -2.0, 3.0, 4.0], },
  ])
  for _ in 0..<2 {
    let (result, time) = runner.with_session(active => {
      let result = active.infer(feed)
      (result, active.last_inference_time())
    })
    assert_true(result.outputs.get("sum:0:sum").unwrap().data == [1.25, 7.25])
    assert_true(time is Some(_))
    assert_false(runner.is_active())
  }
}
