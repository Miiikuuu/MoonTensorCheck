// SPDX-License-Identifier: Apache-2.0

///|
// The native sanitizer suite opts in with its own delayed CPU runtime.
// No default test tries to open a user's installed CUDA driver.
test "CUDA view and ticket contracts with a test runtime" {
  guard @env.get_env_var("MTC_CUDA_TEST_RUNTIME") is Some(library) else {
    ignore(
      @test.expect_error(() => {
        @cuda.open(library="/missing/mtc-test-runtime.so")
      }),
    )
    return
  }
  let device = @cuda.open(library~)
  defer device.close()
  let other = @cuda.open(library~)
  defer other.close()
  let foreign = other.stream()
  defer foreign.close()
  ignore(@test.expect_error(() => device.stream(pinned_limit=-1)))
  let stream = device.stream(pinned_limit=8)
  defer stream.close()
  let array = device.array([4], dtype=U8)
  defer array.close()
  let data = @mtc.PackedTensor::new(b"abcd", name="x", dtype=U8, shape=[4])
  let bad_dtype = @mtc.PackedTensor::new(b"abcd", name="x", dtype=I8, shape=[4])
  let bad_shape = @mtc.PackedTensor::new(b"abcd", name="x", dtype=U8, shape=[
    2, 2,
  ])
  ignore(@test.expect_error(() => array.copy_from(bad_dtype)))
  ignore(@test.expect_error(() => stream.upload(array, bad_shape)))
  ignore(@test.expect_error(() => foreign.upload(array, data)))
  ignore(@test.expect_error(() => array.view(shape=[1], dtype=I16, offset=1)))
  ignore(@test.expect_error(() => array.view(shape=[2], offset=3)))
  ignore(@test.expect_error(() => array.view(shape=[0], offset=-1)))
  ignore(@test.expect_error(() => array.copy_to(name="")))
  ignore(@test.expect_error(() => stream.download(array.view(), name=" ")))
  let view = array.view(shape=[2], offset=2)
  let address = array.pointer()
  array.copy_from(data)
  array.resize([4])
  ignore(@test.expect_error(() => array.resize([-1])))
  assert_eq(view.copy_to().data, b"cd")
  let upload = stream.upload(array, data)
  let download = stream.download(view)
  assert_eq(stream.pinned_bytes(), 6UL)
  array.resize([2])
  assert_eq(array.pointer(), address)
  assert_eq(array.capacity(), 4)
  ignore(@test.expect_error(() => array.view(shape=[3])))
  ignore(@test.expect_error(() => view.copy_to()))
  ignore(@test.expect_error(() => view.pointer()))
  array.resize([16])
  assert_eq(array.capacity(), 16)
  device.close()
  ignore(@test.expect_error(() => device.raw(1)))
  stream.synchronize()
  assert_eq(download.wait().data, b"cd")
  upload.wait()
  ignore(@test.expect_error(() => download.wait()))
  ignore(@test.expect_error(() => upload.wait()))
  assert_eq(stream.pinned_bytes(), 6UL)
  stream.close()
  assert_eq(stream.pinned_bytes(), 0UL)
  ignore(@test.expect_error(() => stream.pointer()))
  ignore(@test.expect_error(() => stream.synchronize()))
  let final_view = array.view()
  array.close()
  ignore(@test.expect_error(() => final_view.copy_to()))
  ignore(@test.expect_error(() => array.resize([1])))
}
