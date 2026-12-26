// SPDX-License-Identifier: Apache-2.0

///|
test "physical boards identify A2, A3 and both 950 targets" {
  for
    sample in [
      ("910B4", "unrelated", "Ascend910B4"),
      ("Ascend910B4", "", "Ascend910B4"),
      ("Ascend910", "9381", "Ascend910_9381"),
      ("Ascend910", "9382", "Ascend910_9382"),
      ("Ascend950PR", "9579", "Ascend950PR_9579"),
      ("Ascend950DT", "9581", "Ascend950DT_9581"),
    ] {
    let (chip, name, soc) = sample
    let info = board_info(
      5,
      Some(1),
      "NPU ID : 5\r\nChip ID : 1\r\nChip Name : \{chip}\nNPU Name : \{name}",
      "\tNPU ID : 5\nHealth Status : OK\nError Code : 00000000",
    )
    assert_eq(info.soc, soc)
    assert_true(info.healthy)
  }
}

///|
test "health checks retain a nonzero fault and reject incomplete identifiers" {
  let pr = "NPU Name : 9579\nChip Name : Ascend950PR"
  for status in ["Critical", "Warning", "Alarm", "UNKNOWN", "OK"] {
    let info = board_info(
      0,
      None,
      pr,
      "Health Status : \{status}\nError Code : 8F19800C",
    )
    assert_false(info.healthy)
    assert_eq(info.error_code, Some("8F19800C"))
  }
  for status in ["Critical", "Alarm", "Warning", "UNKNOWN"] {
    assert_false(board_info(0, None, pr, "Health Status : \{status}").healthy)
  }
  for
    invalid in [
      "",
      "Chip Name : Ascend950DT",
      "Chip Name : Ascend910\nNPU Name : N/A",
      "Chip Name : Ascend910\nNPU Name : 9579",
      "Chip Name : Ascend950PR\nNPU Name : 9579/extra",
      pr + "\nChip Name : Ascend950DT",
      pr + "\nNPU ID : 8",
      pr + "\nChip ID : 1",
    ] {
    ignore(
      @test.expect_error(() => {
        board_info(0, Some(0), invalid, "Health Status : OK")
      }),
    )
  }
  for
    invalid in [
      "", "Health Status : OK\nHealth Status : Critical", "NPU ID : 8\nHealth Status : OK",
    ] {
    ignore(@test.expect_error(() => board_info(0, None, pr, invalid)))
  }
}

///|
test "OM inspection only trusts the embedded ATC system record" {
  let line = "system   info: atc_version[9.2.1], soc_version[Ascend950PR_9579], framework_type[Onnx]."
  let result = parse_compilation(
    "Original Atc command line: --soc_version=other\n" +
    line +
    "\r\nresource info: memory_size[2560 B].",
  )
  assert_eq(result.atc_version, "9.2.1")
  assert_eq(result.soc_version, "Ascend950PR_9579")
  assert_eq(result.framework_type, "Onnx")
  for
    text in [
      "Original Atc command line: --soc_version=Ascend910B4",
      "system info: soc_version[Ascend910B4].",
      line + "\n" + line,
      line + ", soc_version[Ascend910B4]",
      line + ", atc_version[invalid/path]",
    ] {
    ignore(@test.expect_error(() => parse_compilation(text)))
  }
}
