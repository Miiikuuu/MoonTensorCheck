// SPDX-License-Identifier: Apache-2.0

///|
test "I/O type and format choices are copied and canonicalized" {
  let types = { "image:0": "HALF", "logits": "fp32" }
  let formats : Map[String, ReadOnlyArray[String]] = {
    "image:0": ["HWC8", "linear", "LINEAR"],
  }
  let io = io_constraints(datatypes=types, formats~)
  types["image:0"] = "bfloat16"
  formats["image:0"] = ["hwc"]
  assert_true(io.datatypes["image:0"] == "float16")
  assert_true(io.datatypes["logits"] == "float32")
  assert_true(io.formats["image:0"] == ["hwc8", "linear"])
  ignore(config(io~))
  let all = io_constraints(all_datatypes="bf16", all_formats=["LINEAR"])
  assert_true(all.all_datatypes == Some("bfloat16"))
  assert_true(all.all_formats == ["linear"])
}

///|
test "I/O configuration rejects ambiguous or empty choices" {
  ignore(@test.expect_error(() => io_constraints()))
  ignore(@test.expect_error(() => io_constraints(all_datatypes="float64")))
  ignore(@test.expect_error(() => io_constraints(all_formats=["nchw"])))
  ignore(@test.expect_error(() => io_constraints(datatypes={ "": "bool" })))
  ignore(
    @test.expect_error(() => io_constraints(formats={ "bad\u0000": ["linear"] })),
  )
  ignore(@test.expect_error(() => io_constraints(formats={ "x": [] })))
  ignore(
    @test.expect_error(() => {
      io_constraints(formats={ "x": ["linear"] }, all_formats=["chw2"])
    }),
  )
  ignore(
    @test.expect_error(() => {
      io_constraints(datatypes={ "a": "int32" }, all_datatypes="int64")
    }),
  )
  verify_io({}, None)
  let io = Some(io_constraints(all_formats=["linear"]))
  verify_io(
    { "io_constraints": { "datatypes": {}, "formats": { "x": ["linear"] } } },
    io,
  )
  ignore(@test.expect_error(() => verify_io({}, io)))
}
