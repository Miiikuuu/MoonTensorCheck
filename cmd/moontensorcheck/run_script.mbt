// SPDX-License-Identifier: Apache-2.0

///|
// Remove only the generation request. Preserve runner order, repeated
// switches, literal paths and the original spelling of each remaining token.
fn run_script_args(
  args : ArrayView[String],
) -> (Array[String], String?) raise @mtc.InputError {
  let argv = []
  let mut target = None
  for i = 0; i < args.length(); i = i + 1 {
    if args[i] is ("--gen" | "--gen-script") {
      guard target is None &&
        i + 1 < args.length() &&
        !args[i + 1].is_blank() &&
        (args[i + 1] == "-" || !args[i + 1].has_prefix("-")) else {
        raise @mtc.InvalidInput("use --gen-script once with a file path or -")
      }
      target = Some(args[i + 1])
      continue i + 2
    }
    argv.push(args[i])
  }
  (argv, target)
}
