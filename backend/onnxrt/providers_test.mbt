// SPDX-License-Identifier: Apache-2.0

///|
test "priority is snapshotted and matches advertised names before substrings" {
  let names = ["tensorrt", "UdA", "cpuexec"]
  let settings = @onnxrt.options(providers=names, device=1)
  names[0] = "cpu"
  let advertised = [
    "CPUExecutionProvider", "CUDAExecutionProvider", "TensorrtExecutionProvider",
  ]
  assert_true(
    settings.resolve_providers(advertised) ==
    [
      "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider",
    ],
  )
  let exact = @onnxrt.options(providers=["CustomExecutionProvider"])
  assert_true(
    exact.resolve_providers([
      "MyCustomExecutionProvider", "CustomExecutionProvider",
    ]) ==
    ["CustomExecutionProvider"],
  )
  let partial = @onnxrt.options(providers=["exec"])
  assert_true(partial.resolve_providers(advertised) == ["CPUExecutionProvider"])
  let cann = @onnxrt.options(
    provider="cann",
    device=2,
    allow_cpu_fallback=false,
  )
  assert_true(
    cann.resolve_providers(["CANNExecutionProvider", "CPUExecutionProvider"]) ==
    ["CANNExecutionProvider"],
  )
}

///|
test "missing, duplicate and contradictory providers fail before inference" {
  for names in [[], ["  "], ["CPU", "cpu"], ["bad\u0000name"]] {
    ignore(@test.expect_error(() => @onnxrt.options(providers=names)))
  }
  ignore(
    @test.expect_error(() => @onnxrt.options(provider="cpu", providers=["cuda"])),
  )
  ignore(
    @test.expect_error(() => {
      @onnxrt.options(providers=["cuda", "cpu"], allow_cpu_fallback=false)
    }),
  )
  ignore(
    @test.expect_error(() => {
      @onnxrt.options(providers=["CPUExecutionProvider"], device=1)
    }),
  )
  let advertised = ["CPUExecutionProvider"]
  let single = @onnxrt.options(provider="cpu")
  ignore(
    @test.expect_error(() => {
      single.resolve_providers(["OtherCPUExecutionProvider"])
    }),
  )
  for names in [["cuda", "cpu"], ["cpu", "cpuexecutionprovider"], ["cann"]] {
    let settings = @onnxrt.options(providers=names)
    ignore(@test.expect_error(() => settings.resolve_providers(advertised)))
  }
  let strict = @onnxrt.options(providers=["cpuexec"], allow_cpu_fallback=false)
  ignore(@test.expect_error(() => strict.resolve_providers(advertised)))
}

///|
test "both short and ORT graph optimization levels work offline" {
  for
    level in [
      "disabled", "basic", "extended", "all", "ORT_DISABLE_ALL", "ORT_ENABLE_BASIC",
      "ORT_ENABLE_EXTENDED", "ORT_ENABLE_ALL",
    ] {
    ignore(@onnxrt.options(optimization=level, library="./not_loaded"))
  }
  ignore(
    @test.expect_error(() => @onnxrt.options(optimization="ORT_ENABLE_FAST")),
  )
}
