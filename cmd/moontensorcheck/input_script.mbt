// SPDX-License-Identifier: Apache-2.0

///|
priv struct InputScript {
  path : String
  function : String
}

///|
fn input_script_option(
  args : ArrayView[String],
  index : Int32,
  previous : InputScript?,
) -> InputScript raise @mtc.InputError {
  let spec = script_option(args, index, previous is Some(_), "load_data")
  { path: spec.path, function: spec.function, }
}

///|
fn script_option(
  args : ArrayView[String],
  index : Int32,
  duplicate : Bool,
  default_function : String,
) -> @output_script.Script raise @mtc.InputError {
  let flag = args[index]
  guard !duplicate &&
    index + 1 < args.length() &&
    !args[index + 1].has_prefix("-") else {
    raise @mtc.InvalidInput("specify \{flag} FILE.py[:FUNC] once")
  }
  let spec = args[index + 1]
  if spec.has_suffix(".py") {
    return { path: spec, function: default_function, }
  }
  guard spec.rev_split_once(":") is Some((path, func)) &&
    path.has_suffix(".py") &&
    !func.is_blank() else {
    raise @mtc.InvalidInput("expected \{flag} FILE.py[:FUNC]")
  }
  { path: path.to_owned(), function: func.to_owned(), }
}

///|
fn InputScript::open(
  self : InputScript,
) -> @input_script.Loader raise @mtc.InputError {
  @input_script.open(self.path, function=self.function)
}

///|
// The lookahead tells the aligned comparison whether a row is the last
// one. Pull after copying the current feed, as the script may reuse a buffer.
priv struct ScriptRows {
  reader : @input_script.Loader
  mut current : @mtc.Tensors?
}

///|
fn ScriptRows::open(spec : InputScript) -> ScriptRows raise @mtc.InputError {
  let reader = spec.open()
  errdefer reader.close()
  let current = reader.next()
  guard current is Some(_) else {
    raise @mtc.InvalidInput("input script returned no samples")
  }
  { reader, current, }
}

///|
fn ScriptRows::next(
  self : ScriptRows,
) -> (@mtc.Tensors, Bool) raise @mtc.InputError {
  guard self.current is Some(row) else {
    raise @mtc.InvalidInput("no more scripted samples")
  }
  self.current = self.reader.next()
  (row, self.current is Some(_))
}

///|
// A TensorRT builder can consume an input source before the first runner
// is active. Share one snapshot between calibration and live inference.
async fn InputScript::snapshot(self : InputScript, folder : String) -> Unit {
  let reader = self.open()
  defer reader.close()
  let mut count = 0
  while reader.next() is Some(row) {
    save_data(iteration_path(folder, count), Outputs(row), false)
    count += 1
  }
  guard count > 0 else {
    raise @mtc.InvalidInput("input script returned no samples")
  }
}
