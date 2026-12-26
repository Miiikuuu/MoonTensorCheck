// SPDX-License-Identifier: Apache-2.0

///|
// Both commands print sensitive fields alongside their public metadata.
// Keep the process output private and return only explicitly parsed values.
async fn host_query(
  program : String,
  args : ArrayView[String],
  label : String,
  setting : String,
  timeout_ms : Int32,
) -> String {
  guard !program.is_blank() && !program.contains("\u{0000}") else {
    raise @mtc.InvalidInput("invalid executable for \{setting}")
  }
  let result = @async.with_timeout(
    timeout_ms,
    () => {
      @process.run(
        program,
        args,
        extra_env={ "LC_ALL": "C" },
        stdin=Empty,
        stdout=Collect,
        stderr=Discard,
        cancel_handler=@process.hard_cancel(),
      )
    },
    error=@mtc.InvalidInput("\{label} timed out"),
  ) catch {
    @mtc.InvalidInput(message) => raise @mtc.InvalidInput(message)
    _ => raise @mtc.InvalidInput("cannot run \{label}, check \{setting}")
  }
  guard result.exit_code == 0 else {
    raise @mtc.InvalidInput("\{label} exited with code \{result.exit_code}")
  }
  @utf8.decode_lossy(result.stdout_binary())
}

///|
/// Build metadata embedded in a standalone OM file.
#derive(ToJson)
pub struct CompilationInfo {
  atc_version : String
  soc_version : String
  framework_type : String
}

///|
// ATC also prints the original command line. It may contain paths or a
// different requested target. Only use the independent system info record.
fn parse_compilation(text : String) -> CompilationInfo raise @mtc.InputError {
  let fields = Map([])
  let mut seen = false
  for line in text.split("\n") {
    guard line.split_once(":") is Some((label, body)) &&
      label.trim().strip_prefix("system") is Some(suffix) &&
      suffix.trim() == "info" else {
      continue
    }
    guard !seen else {
      raise @mtc.InvalidInput("multiple ATC system info records")
    }
    seen = true
    for entry in body.split(",") {
      guard entry.trim().split_once("[") is Some((key, rest)) &&
        key is ("atc_version" | "soc_version" | "framework_type") else {
        continue
      }
      let name = key.to_owned()
      guard !fields.contains(name) &&
        rest.trim_end(chars=".").strip_suffix("]") is Some(value) &&
        !value.is_empty() &&
        value.length() <= 128 &&
        value
        .iter()
        .all(c => {
          c is ('a'..<='z' | 'A'..<='Z' | '0'..<='9' | '.' | '_' | '-' | '+')
        }) else {
        raise @mtc.InvalidInput("invalid ATC system info field \{name}")
      }
      fields[name] = value.to_owned()
    }
  }
  guard fields.get("atc_version") is Some(atc_version) &&
    fields.get("soc_version") is Some(soc_version) &&
    fields.get("framework_type") is Some(framework_type) else {
    raise @mtc.InvalidInput("ATC returned incomplete OM system info")
  }
  { atc_version, soc_version, framework_type, }
}

///|
/// Read a trusted OM file's target with ATC mode 6 without opening a device.
/// The optional executable defaults to MTC_ATC or atc on PATH.
pub async fn inspect_compilation(
  path : String,
  program? : String,
) -> CompilationInfo {
  guard !path.is_blank() && !path.contains("\u{0000}") else {
    raise @mtc.InvalidInput("expected an OM model path")
  }
  let tool = program.unwrap_or(@env.get_env_var("MTC_ATC").unwrap_or("atc"))
  let output = host_query(
    tool,
    ["--mode=6", "--om=\{path}"],
    "ATC mode 6",
    "MTC_ATC",
    60000,
  )
  parse_compilation(output)
}
