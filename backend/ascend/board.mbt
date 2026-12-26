// SPDX-License-Identifier: Apache-2.0

///|
/// Host-side npu-smi information. npu_id and chip_id select a physical
/// board and chip. They are independent of the logical AscendCL device.
#derive(ToJson)
pub struct BoardInfo {
  npu_id : Int32
  chip_id : Int32?
  soc : String
  health : String
  error_code : String?
  healthy : Bool
}

///|
// Only keep the fields needed for compilation and diagnostics. Board
// output can also contain serial numbers, addresses and other identifiers.
fn smi_fields(text : String) -> Map[String, String] raise @mtc.InputError {
  let fields = Map([])
  for line in text.split("\n") {
    guard line.split_once(":") is Some((label, value)) else { continue }
    let key = label.trim().to_owned()
    guard key
      is ("Chip Name"
      | "NPU Name"
      | "NPU ID"
      | "Chip ID"
      | "Health Status"
      | "Error Code") else {
      continue
    }
    guard !fields.contains(key) else {
      raise @mtc.InvalidInput("ambiguous npu-smi field \{key}, select one chip")
    }
    fields[key] = value.trim().to_owned()
  }
  fields
}

///|
fn soc_from_board(fields : Map[String, String]) -> String raise @mtc.InputError {
  guard fields.get("Chip Name") is Some(raw) else {
    raise @mtc.InvalidInput("npu-smi did not return Chip Name")
  }
  let chip = if raw.has_prefix("Ascend") { raw } else { "Ascend" + raw }
  // A3 and 950 use Chip Name_NPU Name. A2 already includes the variant
  // in its chip name. Never infer a product from the board's numeric ID.
  if chip is ("Ascend910" | "Ascend950PR" | "Ascend950DT") {
    let prefix = if chip == "Ascend910" { "93" } else { "95" }
    guard fields.get("NPU Name") is Some(name) &&
      name.has_prefix(prefix) &&
      name.length() >= 4 &&
      name.iter().all(c => c is ('0'..<='9' | 'a'..<='z' | 'A'..<='Z')) else {
      raise @mtc.InvalidInput(
        "expected a specific NPU Name for \{chip}, use --soc-version for offline compilation",
      )
    }
    return chip + "_" + name
  }
  guard chip.has_prefix("Ascend910B") &&
    chip.length() > "Ascend910B".length() &&
    chip.iter().all(c => c is ('0'..<='9' | 'a'..<='z' | 'A'..<='Z')) else {
    raise @mtc.InvalidInput(
      "unrecognized npu-smi Chip Name, use --soc-version for offline compilation",
    )
  }
  chip
}

///|
fn board_info(
  npu_id : Int32,
  chip_id : Int32?,
  board : String,
  status : String,
) -> BoardInfo raise @mtc.InputError {
  let names = smi_fields(board)
  let state = smi_fields(status)
  for fields in [names, state] {
    if fields.get("NPU ID") is Some(id) && id != npu_id.to_string() {
      raise @mtc.InvalidInput("npu-smi returned a different NPU ID")
    }
    if chip_id is Some(chip) &&
      fields.get("Chip ID") is Some(id) &&
      id != chip.to_string() {
      raise @mtc.InvalidInput("npu-smi returned a different Chip ID")
    }
  }
  let soc = soc_from_board(names)
  guard state.get("Health Status") is Some(health) &&
    !health.is_empty() &&
    health.iter().all(c => c is ('A'..<='Z' | 'a'..<='z')) else {
    raise @mtc.InvalidInput("missing or invalid npu-smi Health Status")
  }
  let error_code = match state.get("Error Code") {
    None | Some("" | "NA" | "N/A" | "0" | "00000000" | "0x00000000") => None
    Some(code) => {
      guard code.length() <= 128 &&
        code
        .iter()
        .all(c => {
          c is ('A'..<='F' | 'a'..<='f' | '0'..<='9' | 'x' | 'X' | ' ' | ',')
        }) else {
        raise @mtc.InvalidInput("invalid npu-smi Error Code")
      }
      Some(code)
    }
  }
  let healthy = health == "OK" && error_code is None
  { npu_id, chip_id, soc, health, error_code, healthy, }
}

///|
/// Read the ATC target and reported health without initializing AscendCL.
/// The optional executable defaults to MTC_NPU_SMI or npu-smi on PATH.
pub async fn board(
  npu_id : Int32,
  chip_id? : Int32,
  program? : String,
) -> BoardInfo {
  guard npu_id >= 0 && chip_id.unwrap_or(0) >= 0 else {
    raise @mtc.InvalidInput("NPU and chip IDs must be non-negative")
  }
  let program = program.unwrap_or(
    @env.get_env_var("MTC_NPU_SMI").unwrap_or("npu-smi"),
  )
  async fn query(kind : String) -> String {
    let args = ["info", "-t", kind, "-i", npu_id.to_string()]
    if chip_id is Some(id) {
      args.push("-c")
      args.push(id.to_string())
    }
    host_query(program, args[:], "npu-smi \{kind}", "MTC_NPU_SMI", 10000)
  }
  let names = query("board")
  board_info(npu_id, chip_id, names, query("health"))
}
