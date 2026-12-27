// SPDX-License-Identifier: Apache-2.0

///|
// Keep parsing and script generation free from Python side effects. Open
// the worker only when a visited sample needs a callback, in the parent.
priv struct OutputScripts {
  mut postprocess : @output_script.Script?
  mut compare : @output_script.Script?
  mut check_average : Bool
  mut active : @output_script.Hooks?
  warnings : Array[String]
}

///|
fn OutputScripts::new() -> OutputScripts {
  {
    postprocess: None,
    compare: None,
    check_average: false,
    active: None,
    warnings: [],
  }
}

///|
async fn OutputScripts::warn(self : OutputScripts) -> Unit {
  for message in self.warnings {
    @stdio.stderr.text.write("warning: \{message}\n")
  }
}

///|
fn OutputScripts::open(
  self : OutputScripts,
) -> @output_script.Hooks raise @mtc.InputError {
  if self.active is Some(hooks) {
    return hooks
  }
  let hooks = @output_script.open(
    postprocess?=self.postprocess,
    compare?=self.compare,
    check_average=self.check_average,
  )
  self.active = Some(hooks)
  hooks
}

///|
fn OutputScripts::close(self : OutputScripts) -> Unit {
  if self.active is Some(hooks) {
    hooks.close()
  }
}

///|
fn OutputScripts::functions(
  self : OutputScripts,
) -> Array[@mtc.IterationCompareFunc] {
  guard self.compare is Some(spec) else { return [] }
  [
    {
      name: spec.function,
      evaluate: (left, a, right, b) => self.open().compare(left, a, right, b),
    },
  ]
}
