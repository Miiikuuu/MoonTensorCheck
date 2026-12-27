// SPDX-License-Identifier: Apache-2.0

///|
/// An explicitly selected Python source file and the callable it exports.
#derive(ToJson)
pub(all) struct Script {
  path : String
  function : String
}

///|
/// A single trusted interpreter. Callbacks share module state when their
/// paths resolve to the same file. Close it after the last iteration.
struct Hooks {
  session : @worker.Session
  transform : Bool
  compare : Bool
  mut closed : Bool
}

///|
/// Load one or both output callbacks. The interpreter defaults to
/// MTC_PYTHON or python on PATH. Each request gets its own timeout.
pub fn open(
  postprocess? : Script,
  compare? : Script,
  check_average~ : Bool = false,
  interpreter? : String,
  timeout_ms? : Int32,
) -> Hooks raise @mtc.InputError {
  guard postprocess is Some(_) || compare is Some(_) else {
    raise @mtc.InvalidInput("expected at least one output script")
  }
  guard !check_average || compare is Some(_) else {
    raise @mtc.InvalidInput("averaging requires a comparison script")
  }
  for spec in [postprocess, compare] {
    if spec is Some(s) {
      guard s.path.has_suffix(".py") &&
        !s.path.contains("\u0000") &&
        !s.function.is_blank() else {
        raise @mtc.InvalidInput(
          "expected a .py output script and function name",
        )
      }
    }
  }
  let session = @worker.start_script(
    adapter_code,
    {
      "postprocess": @worker.optional(postprocess),
      "compare": @worker.optional(compare),
      "check_average": @json.to_json(check_average),
    },
    interpreter?,
    timeout_ms?,
  )
  {
    session,
    transform: postprocess is Some(_),
    compare: compare is Some(_),
    closed: false,
  }
}

///|
/// Close the worker. Repeated calls are safe.
pub fn Hooks::close(self : Hooks) -> Unit {
  if !self.closed {
    self.closed = true
    self.session.close()
  }
}

///|
/// Invoke the configured postprocessor on one named iteration.
pub fn Hooks::postprocess(
  self : Hooks,
  name : String,
  row : @mtc.IterationResult,
) -> @mtc.Tensors raise @mtc.InputError {
  guard !self.closed && self.transform else {
    raise @mtc.InvalidInput("no active postprocessing script")
  }
  errdefer self.close()
  self.session.postprocess(name, row)
}

///|
/// Use only the comparison script's thresholds_for(name) method. Resolve
/// each distinct output once, then re-evaluate saved scores in MoonBit.
pub fn Hooks::reevaluate(
  self : Hooks,
  results : ArrayView[@mtc.SavedAccuracy],
  check_average? : Bool,
) -> @mtc.AccuracyResult raise @mtc.InputError {
  guard !self.closed && self.compare else {
    raise @mtc.InvalidInput("no active comparison script")
  }
  errdefer self.close()
  let names = Map([])
  for item in results {
    for name in item.output_names() {
      names[name] = true
    }
  }
  guard !names.is_empty() else {
    raise @mtc.InvalidInput("no saved outputs to recheck")
  }
  let bounds = self.session.thresholds(names.keys().to_array())
  @mtc.reevaluate_with_thresholds(results, bounds, check_average?)
}

///|
/// Invoke the comparator and validate the named scores or boolean verdicts.
pub fn Hooks::compare(
  self : Hooks,
  left : String,
  reference : @mtc.IterationResult,
  right : String,
  actual : @mtc.IterationResult,
) -> @mtc.Comparison raise @mtc.InputError {
  guard !self.closed && self.compare else {
    raise @mtc.InvalidInput("no active comparison script")
  }
  errdefer self.close()
  self.session.compare(left, reference, right, actual)
}
