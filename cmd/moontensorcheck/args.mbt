// SPDX-License-Identifier: Apache-2.0

///|
let usage =
  #|Usage: moontensorcheck REFERENCE.json ACTUAL.json [options]
  #|  --atol N      Absolute tolerance (default 1e-5)
  #|  --rtol N      Relative tolerance (default 1e-5)
  #|  --equal-inf   Accept infinities with the same sign
  #|  --json        Write the full report as JSON
  #|  -h, --help    Show this message
  #|Exit codes: 0 pass, 1 comparison failed, 2 invalid arguments or input.

///|
priv struct Options {
  reference : String
  actual : String
  atol : Double?
  rtol : Double?
  equal_inf : Bool
  json : Bool
}

///|
/// Parse user arguments without the executable name. None requests help.
fn parse_args(args : ArrayView[String]) -> Options? raise @mtc.InputError {
  let paths = []
  let mut atol = None
  let mut rtol = None
  let mut equal_inf = false
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    let arg = args[i]
    match arg {
      "--help" | "-h" => return None
      "--atol" | "--rtol" => {
        guard i + 1 < args.length() else {
          raise @mtc.InvalidInput("\{arg} needs a number")
        }
        let value = @string.parse_double(args[i + 1]) catch {
          _ =>
            raise @mtc.InvalidInput("invalid number for \{arg}: \{args[i + 1]}")
        }
        guard value.is_finite() && value >= 0 else {
          raise @mtc.InvalidInput("\{arg} must be finite and non-negative")
        }
        if arg == "--atol" {
          atol = Some(value)
        } else {
          rtol = Some(value)
        }
        continue i + 2
      }
      "--equal-inf" => equal_inf = true
      "--json" => json = true
      _ if arg.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown option: \{arg}")
      _ => paths.push(arg)
    }
  }
  guard paths.length() == 2 else { raise @mtc.InvalidInput(usage) }
  Some({ reference: paths[0], actual: paths[1], atol, rtol, equal_inf, json, })
}
