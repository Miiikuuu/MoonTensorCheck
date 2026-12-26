// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's tools/run/run.py and tools/script.py.
// The MoonBit backend keeps a single implementation of inference and scoring.

///|
/// Generate an importable Python replay script from the arguments following
/// run. The CLI validates the plan separately. Use MTC_CLI or a binary on
/// PATH at replay time. Relative paths use the replay working directory.
pub fn run_script(
  arguments : ArrayView[String],
) -> String raise @mtc.InputError {
  guard !arguments.is_empty() else {
    raise @mtc.InvalidInput("expected run arguments")
  }
  for arg in arguments {
    guard !arg.contains("\u0000") && !(arg is ("--gen" | "--gen-script")) else {
      raise @mtc.InvalidInput("invalid or recursive script arguments")
    }
  }
  let imports =
    #|import os
    #|import subprocess
    #|import sys
  let program =
    #|def command(executable=None):
    #|    """Return a fresh argument list. Paths are relative to the run directory."""
    #|    cli = executable or os.environ.get("MTC_CLI") or "moontensorcheck"
    #|    return [os.fspath(cli), "run", *SETTINGS["arguments"]]
    #|
    #|
    #|def run(executable=None, *, cwd=None, capture_output=False):
    #|    """Run once and return the CompletedProcess, including failed comparisons."""
    #|    return subprocess.run(
    #|        command(executable),
    #|        cwd=cwd,
    #|        capture_output=capture_output,
    #|        encoding="utf-8",
    #|        check=False,
    #|    )
    #|
    #|
    #|if __name__ == "__main__":
    #|    try:
    #|        raise SystemExit(run().returncode)
    #|    except OSError as exc:
    #|        print(f"Cannot start MoonTensorCheck. Check MTC_CLI and PATH. {exc}", file=sys.stderr)
    #|        raise SystemExit(2) from None
  script({ "arguments": @json.to_json(arguments.to_owned()) }, imports, program)
}
