// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy CheckCmdArgs in tools/debug/subtool/iterative_debug_args.py.
// Execute an argument vector directly and classify the process result in MoonBit.

///|
/// A command and its success criteria. An empty argument list requests
/// an interactive verdict. Commands never pass through an implicit shell.
struct Check {
  command : Array[String]
  fail_codes : Array[Int32]
  ignore_codes : Array[Int32]
  patterns : Array[@string.Regex]
  show_output : Bool
  hide_failure : Bool
  timeout_ms : Int32?
}

///|
/// Compile failure expressions and validate the command configuration.
/// An explicit code list and a pattern must both match to count as failure.
pub fn check(
  command : ArrayView[String],
  fail_codes~ : ArrayView[Int32] = [],
  ignore_codes~ : ArrayView[Int32] = [],
  fail_regex~ : ArrayView[String] = [],
  show_output~ : Bool = false,
  hide_failure~ : Bool = false,
  timeout_ms? : Int32,
) -> Check raise @mtc.InputError {
  guard fail_codes.is_empty() || ignore_codes.is_empty() else {
    raise @mtc.InvalidInput("cannot combine failure and ignored code lists")
  }
  guard !show_output || !hide_failure else {
    raise @mtc.InvalidInput("conflicting debug output options")
  }
  if timeout_ms is Some(ms) && ms <= 0 {
    raise @mtc.InvalidInput("timeout must be positive")
  }
  if command.is_empty() {
    guard fail_codes.is_empty() &&
      ignore_codes.is_empty() &&
      fail_regex.is_empty() &&
      timeout_ms is None &&
      !show_output &&
      !hide_failure else {
      raise @mtc.InvalidInput("command options require --check")
    }
  } else if command[0].is_blank() || command.any(s => s.contains("\u0000")) {
    raise @mtc.InvalidInput("invalid check command")
  }
  let patterns = []
  for expr in fail_regex {
    let regex = @string.Regex(expr) catch {
      _ => raise @mtc.InvalidInput("invalid failure expression: \{expr}")
    }
    patterns.push(regex)
  }
  {
    command: command.to_owned(),
    fail_codes: fail_codes.to_owned(),
    ignore_codes: ignore_codes.to_owned(),
    patterns,
    show_output,
    hide_failure,
    timeout_ms,
  }
}

///|
/// Classify termination status with Polygraphy precedence. Ignored return
/// codes pass even when output matches a failure expression.
pub fn Check::passed(self : Check, code : Int32, output : String) -> Bool {
  if self.ignore_codes.contains(code) {
    return true
  }
  if !self.fail_codes.is_empty() && !self.fail_codes.contains(code) {
    return true
  }
  if !self.patterns.is_empty() {
    return !self.patterns.any(regex => regex.execute(output) is Some(_))
  }
  self.fail_codes.is_empty() && code == 0
}

///|
async fn prompt(index : Int32, path : String?) -> Bool {
  let name = path.unwrap_or("iteration \{index}")
  @stdio.stderr.text.write("Did \{name} [p]ass or [f]ail? ")
  while @stdio.stdin.read_until(b"\n", include_delimiter=false) is Some(line) {
    match @utf8.decode_lossy(line).trim().to_owned().to_lower() {
      "p" | "pass" => return true
      "f" | "fail" => return false
      _ => @stdio.stderr.text.write("Enter p or f. ")
    }
  }
  raise @mtc.InvalidInput("no interactive verdict received")
}

///|
async fn Check::execute(
  self : Check,
  index : Int32,
  path : String?,
) -> (Bool, Int32?) {
  if self.command.is_empty() {
    return (prompt(index, path), None)
  }
  let env = { "MTC_ITERATION": index.to_string() }
  if path is Some(p) {
    env["MTC_MODEL"] = p
  }
  let args = self.command[1:].map(s => {
    match s {
      "{iteration}" => index.to_string()
      "{model}" => path.unwrap_or(s)
      _ => s
    }
  })
  let capture = !self.hide_failure || !self.patterns.is_empty()
  async fn invoke() -> @process.ProcessResult {
    @process.run(
      self.command[0],
      args,
      extra_env=env,
      stdin=Empty,
      stdout=if capture { Collect } else { Discard },
      stderr=if capture { Collect } else { Discard },
      cancel_handler=@process.hard_cancel(),
    )
  }
  let result = if self.timeout_ms is Some(ms) {
    @async.with_timeout_opt(ms, invoke)
  } else {
    Some(invoke())
  }
  let (code, output) = match result {
    Some(status) if capture =>
      (
        status.exit_code,
        @utf8.decode_lossy(status.stdout_binary()) +
        @utf8.decode_lossy(status.stderr_binary()),
      )
    Some(status) => (status.exit_code, "")
    None => (124, "check timed out")
  }
  let passed = self.passed(code, output)
  if !output.is_empty() && (self.show_output || (!passed && !self.hide_failure)) {
    @stdio.stderr.text.write("\{output}\n")
  }
  (passed, Some(code))
}
