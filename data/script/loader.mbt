// SPDX-License-Identifier: Apache-2.0

///|
/// A single-pass input stream from a trusted Python script. Close it
/// after use, including early returns. Completed feeds own their storage.
struct Loader {
  session : @worker.Session
  mut closed : Bool
}

///|
/// Call a no-argument factory in a new interpreter. Its result must be an
/// iterable of named arrays. The default interpreter is MTC_PYTHON or
/// python on PATH. The timeout applies to startup and each request.
pub fn open(
  path : String,
  function~ : String = "load_data",
  interpreter? : String,
  timeout_ms? : Int32,
) -> Loader raise @mtc.InputError {
  guard path.has_suffix(".py") &&
    !path.contains("\u0000") &&
    !function.is_blank() else {
    raise @mtc.InvalidInput("expected a .py input script and function name")
  }
  let session = @worker.start_script(
    adapter_code,
    { "path": @json.to_json(path), "function": @json.to_json(function) },
    interpreter?,
    timeout_ms?,
  )
  { session, closed: false, }
}

///|
/// Stop the interpreter. Repeated calls are safe.
pub fn Loader::close(self : Loader) -> Unit {
  if !self.closed {
    self.closed = true
    self.session.close()
  }
}

///|
/// Pull a single feed. Exhaustion and errors close the interpreter.
pub fn Loader::next(self : Loader) -> @mtc.Tensors? raise @mtc.InputError {
  if self.closed {
    return None
  }
  errdefer self.close()
  let row = self.session.next_feed()
  if row is None {
    self.close()
  }
  row
}

///|
/// Materialize remaining feeds for replay and optionally check each
/// against an input contract. At least one feed is required.
pub fn Loader::collect(
  self : Loader,
  metadata? : @mtc.TensorMetadata,
) -> @mtc.DataLoaderCache raise @mtc.InputError {
  defer self.close()
  let rows = []
  while self.next() is Some(row) {
    if metadata is Some(contract) {
      @mtc.check_inputs(contract, row)
    }
    rows.push(row)
  }
  guard !rows.is_empty() else {
    raise @mtc.InvalidInput("input script returned no samples")
  }
  @mtc.input_cache(Inputs(ReadOnlyArray::from_array(rows)))
}
