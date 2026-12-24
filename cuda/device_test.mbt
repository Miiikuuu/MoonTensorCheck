// SPDX-License-Identifier: Apache-2.0

///|
test "invalid CUDA device and runtime choices fail without opening a GPU" {
  ignore(@test.expect_error(() => @cuda.open(device=-1)))
  ignore(@test.expect_error(() => @cuda.runtime(library="")))
  ignore(@test.expect_error(() => @cuda.open(library="cuda\u0000.so")))
  ignore(
    @test.expect_error(() => {
      @cuda.runtime(library="/missing/libcudart-mtc-test.so")
    }),
  )
}
