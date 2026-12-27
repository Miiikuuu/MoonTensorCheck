// SPDX-License-Identifier: Apache-2.0

///|
test "builder control defaults, explicit zero and empty sources are distinct" {
  assert_true(config().controls is None)
  let defaulted = builder_controls()
  assert_true(defaulted.tactic_sources is None)
  assert_true(defaulted.max_aux_streams is None)
  let single = builder_controls(max_aux_streams=0, tactic_sources=[])
  assert_true(single.max_aux_streams == Some(0))
  assert_true(single.tactic_sources is Some([]))
  let controls = builder_controls(
    max_aux_streams=2,
    tiling_optimization_level="fast",
    hardware_compatibility_level="same_compute_capability",
    tactic_sources=["JIT_CONVOLUTIONS", "jit_convolutions"],
    error_on_timing_cache_miss=true,
    disable_compilation_cache=true,
  )
  assert_true(controls.tactic_sources is Some(["JIT_CONVOLUTIONS"]))
  assert_true(controls.tiling_optimization_level == Some("FAST"))
  assert_true(
    controls.hardware_compatibility_level == Some("SAME_COMPUTE_CAPABILITY"),
  )
  let c = config(controls~)
  verify_controls({ "controls": @json.to_json(controls) }, c.controls)
  ignore(@test.expect_error(() => verify_controls({}, c.controls)))
  ignore(
    @test.expect_error(() => {
      verify_controls({ "controls": @json.to_json(single) }, c.controls)
    }),
  )
  verify_controls({}, None)
}

///|
test "invalid builder controls fail before loading the SDK" {
  ignore(@test.expect_error(() => builder_controls(max_aux_streams=-1)))
  ignore(@test.expect_error(() => builder_controls(tactic_sources=["UNKNOWN"])))
  ignore(
    @test.expect_error(() => {
      builder_controls(tiling_optimization_level="unknown")
    }),
  )
  ignore(
    @test.expect_error(() => {
      builder_controls(hardware_compatibility_level="unknown")
    }),
  )
  ignore(
    @test.expect_error(() => {
      builder_controls(hardware_compatibility_level="ampere_plus", fp8=true)
    }),
  )
  ignore(
    @test.expect_error(() => {
      builder_controls(hardware_compatibility_level="ampere_plus", tactic_sources=[
        "cudnn",
      ])
    }),
  )
  ignore(
    @test.expect_error(() => {
      config(strongly_typed=true, controls=builder_controls(fp8=true))
    }),
  )
  ignore(
    @test.expect_error(() => {
      config(controls=builder_controls(exclude_lean_runtime=true))
    }),
  )
  ignore(
    @test.expect_error(() => {
      config(
        collect_tactics=true,
        controls=builder_controls(error_on_timing_cache_miss=true),
      )
    }),
  )
  ignore(
    @test.expect_error(() => {
      config(
        collect_tactics=true,
        controls=builder_controls(disable_compilation_cache=true),
      )
    }),
  )
  ignore(
    config(
      version_compatible=true,
      controls=builder_controls(exclude_lean_runtime=true),
    ),
  )
}
