// SPDX-License-Identifier: Apache-2.0

///|
fn TrtArgs::io(self : TrtArgs) -> @trt.IOConstraints? raise @mtc.InputError {
  let options = self.io_options
  if options.is_empty() {
    return None
  }
  let datatypes = Map([])
  for item in options.get("--tensor-datatypes").unwrap_or([]) {
    guard item.rev_split_once(":") is Some((name, dtype)) &&
      !datatypes.contains(name.to_owned()) else {
      raise @mtc.InvalidInput("expected unique NAME:TYPE, got \{item}")
    }
    datatypes[name.to_owned()] = dtype.to_owned()
  }
  let formats = Map([])
  for item in options.get("--tensor-formats").unwrap_or([]) {
    guard item.rev_split_once(":") is Some((name, values)) &&
      !formats.contains(name.to_owned()) &&
      values.has_prefix("[") &&
      values.has_suffix("]") &&
      values.length() > 2 else {
      raise @mtc.InvalidInput("expected unique NAME:[FMT,...], got \{item}")
    }
    let labels = values[1:values.length() - 1]
      .split(",")
      .map(v => v.trim().to_owned())
    formats[name.to_owned()] = ReadOnlyArray::from_array(labels.to_array())
  }
  let dtype = match options.get("--all-tensor-datatypes") {
    None => None
    Some([value]) => Some(value)
    _ =>
      raise @mtc.InvalidInput(
        "provide exactly one --all-tensor-datatypes value",
      )
  }
  Some(
    @trt.io_constraints(
      datatypes~,
      formats~,
      all_datatypes?=dtype,
      all_formats=options.get("--all-tensor-formats").unwrap_or([])[:],
    ),
  )
}

///|
fn TrtArgs::parsed_network(
  self : TrtArgs,
  source : @trt.Source,
  settings : @trt.Options,
  attributes~ : Bool = false,
) -> Json raise @mtc.InputError {
  @trt.network(
    source,
    settings~,
    attributes~,
    outputs?=self.selection(),
    io?=self.io(),
    diagnostics?=self.diagnostics(),
    parser?=self
      .parser()
      .map(p => {
        p.for_build(
          version_compatible=self.flags.contains("--version-compatible"),
          controls?=self.controls(),
        )
      }),
    strongly_typed=self.flags.contains("--strongly-typed"),
  )
}
