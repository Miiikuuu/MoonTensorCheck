// SPDX-License-Identifier: Apache-2.0

///|
fn parse_attributes(
  args : ArrayView[String],
) -> Map[String, @onnx.AttributeValue] raise @mtc.InputError {
  let attrs = Map([])
  for arg in args {
    guard arg.split_once("=") is Some((name, raw)) &&
      !name.is_empty() &&
      !raw.is_empty() else {
      raise @mtc.InvalidInput("expected attribute name=value")
    }
    let key = name.to_owned()
    guard !attrs.contains(key) else {
      raise @mtc.InvalidInput("duplicate attribute: \{key}")
    }
    let parsed = @json.parse(raw, preserve_number_repr=true) catch {
      _ => {
        guard !raw.has_prefix("[") && !raw.has_prefix("\"") else {
          raise @mtc.InvalidInput("invalid attribute: \{arg}")
        }
        Json::string(raw.to_owned())
      }
    }
    attrs[key] = @onnx.attribute_value(parsed)
  }
  attrs
}

///|
priv struct PortOption {
  name : String
  shape : ReadOnlyArray[@mtc.Dimension]?
  dtype : String?
}

///|
fn parse_shape_arg(
  raw : StringView,
) -> ReadOnlyArray[@mtc.Dimension] raise @mtc.InputError {
  let dims = if raw.has_prefix("[") && raw.has_suffix("]") {
    raw[1:raw.length() - 1]
  } else {
    raw
  }
  if dims.is_empty() {
    return []
  }
  let result : Array[@mtc.Dimension] = []
  for value in dims.split(",") {
    let text = value.trim().to_owned()
    guard !text.is_empty() else {
      raise @mtc.InvalidInput("empty axis in \{raw}")
    }
    if text == "-1" || text == "?" {
      result.push(Dynamic)
    } else {
      let n = @string.parse_int(text) catch {
        _ => {
          guard !text.contains_any(chars="[]") &&
            !text.has_prefix("-") &&
            !text.has_prefix("+") &&
            !text.iter().next().unwrap().is_digit(10U) else {
            raise @mtc.InvalidInput("invalid dimension: \{text}")
          }
          result.push(Symbol(text))
          continue
        }
      }
      guard n >= 0 else { raise @mtc.InvalidInput("negative axis: \{n}") }
      result.push(Fixed(n))
    }
  }
  ReadOnlyArray::from_array(result)
}

///|
fn parse_graph_shapes(
  args : ArrayView[String],
  shapes : Map[String, ReadOnlyArray[@mtc.Dimension]],
) -> Unit raise @mtc.InputError {
  guard !args.is_empty() else { raise @mtc.InvalidInput("missing shapes") }
  for value in args {
    guard value.rev_split_once(":") is Some((name, dims)) &&
      !name.is_blank() &&
      !shapes.contains(name.to_owned()) &&
      dims.has_prefix("[") &&
      dims.has_suffix("]") else {
      raise @mtc.InvalidInput("expected unique NAME:[D,...], got \{value}")
    }
    shapes[name.to_owned()] = parse_shape_arg(dims)
  }
}

///|
fn port_option(
  text : String,
  known : Map[String, Bool],
  input~ : Bool,
) -> PortOption raise @mtc.InputError {
  // Prefer exact tensor names, including TensorFlow names ending in :0.
  if known.contains(text) {
    return { name: text, shape: None, dtype: None, }
  }
  guard text.rev_split_once(":") is Some((head, kind)) &&
    (kind == "auto" || @mtc.DataType::parse(kind.to_owned()) is Some(_)) else {
    raise @mtc.InvalidInput("unknown tensor or invalid port metadata: \{text}")
  }
  let (name, shape) = if input && head.rev_split_once(":") is Some((key, dims)) {
    (
      key.to_owned(),
      if dims == "auto" {
        None
      } else {
        Some(parse_shape_arg(dims))
      },
    )
  } else {
    (head.to_owned(), None)
  }
  guard known.contains(name) else {
    raise @mtc.InvalidInput("unknown tensor: \{name}")
  }
  let dtype = if kind == "auto" { None } else { Some(kind.to_owned()) }
  { name, shape, dtype, }
}

///|
fn graph_ports(model : @onnx.Model) -> Map[String, @onnx.TensorInfo] {
  let info = model.info()
  let result = Map([])
  for group in [info.inputs, info.outputs, info.values] {
    for t in group {
      result[t.name] = t
    }
  }
  result
}

///|
fn PortOption::spec(
  self : PortOption,
  current : Map[String, @onnx.TensorInfo],
) -> @mtc.TensorSpec raise @mtc.InputError {
  let info = current.get(self.name)
  let dtype = match (self.dtype, info) {
    (Some(d), _) => d
    (None, Some(t)) => t.dtype
    _ => raise @mtc.InvalidInput("missing dtype for \{self.name}")
  }
  let shape = match (self.shape, info) {
    (Some(s), _) => s
    (None, Some({ shape: Some(s), .. })) => s
    _ => raise @mtc.InvalidInput("missing rank for \{self.name}")
  }
  @mtc.spec(self.name, dtype, shape[:])
}
