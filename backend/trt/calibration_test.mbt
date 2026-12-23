// SPDX-License-Identifier: Apache-2.0

///|
test "calibration preserves index types, canonical order and immutable snapshots" {
  let x : @mtc.Tensor = {
    name: "x",
    dtype: "float16",
    shape: [2],
    data: [1.0, 2.0],
  }
  let ids : @mtc.Tensor = {
    name: "ids",
    dtype: "int32",
    shape: [2],
    data: [1.0, 3.0],
  }
  let feed = @trt.CalibrationFeed::new()
  feed.push(@mtc.from_tensors([x, ids]))
  let first = @trt.calibration(feed~)
  feed.push(@mtc.from_tensors([ids, x]))
  let packed = @trt.calibration(feed~).buffers().to_array()
  assert_eq(first.buffers().count(), 2)
  assert_eq(packed.length(), 4)
  assert_eq(packed[0], @mtc.tensor_bytes({ ..x, dtype: "float32", }))
  assert_eq(packed[1], @mtc.tensor_bytes(ids))
  assert_eq(packed[0], packed[2])
  assert_eq(packed[1], packed[3])
  ignore(@test.expect_error(() => @trt.config(calibration=first)))
  ignore(@trt.config(calibration=first, int8=true))
}

///|
test "reject invalid calibration sources and prevent partial batches" {
  let feed = @trt.CalibrationFeed::new()
  let x : @mtc.Tensor = {
    name: "x",
    dtype: "float32",
    shape: [1],
    data: [1.0],
  }
  ignore(@test.expect_error(() => @trt.calibration(feed~)))
  ignore(@test.expect_error(() => @trt.calibration(cache=b"unrelated")))
  ignore(@test.expect_error(() => feed.push(@mtc.empty_feed())))
  feed.push(@mtc.from_tensors([x]))
  for
    bad in [
      { ..x, shape: [], },
      { ..x, name: "other", },
      { ..x, data: [1.0e300], },
      { ..x, data: [0.0 / 0.0], },
      { ..x, shape: [0], data: [], },
    ] {
    ignore(@test.expect_error(() => feed.push(@mtc.from_tensors([bad]))))
  }
  ignore(@test.expect_error(() => @trt.calibration(feed~, cache=b"TRT-")))
  ignore(@test.expect_error(() => @trt.calibration(feed~, quantile=0.5)))
  ignore(@test.expect_error(() => @trt.calibration(feed~, algorithm="none")))
  ignore(
    @test.expect_error(() => {
      @trt.calibration(
        feed~,
        algorithm="IInt8LegacyCalibrator",
        regression_cutoff=1.1,
      )
    }),
  )
  assert_eq(@trt.calibration(feed~).buffers().count(), 1)
}
