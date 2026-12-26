// SPDX-License-Identifier: Apache-2.0

///|
// Reuse the direct Base64 reader for an individual row. Unusual or escaped
// keys still take the regular decoder, exactly as for a whole RunResults.
fn packed_iteration(
  input : BytesView,
  name : String,
) -> @comparator.IterationResult? {
  guard packed_fields(input) is Some((metadata, chunks)) else { return None }
  let row : PolyIteration = @core_json.from_json(
    @core_json.parse(metadata, reject_duplicate_keys=true),
  ) catch {
    _ => return None
  }
  let buffers = chunks.iter()
  let result = row.decode(name, buffers~) catch { _ => return None }
  guard buffers.next() is None else { return None }
  Some(result)
}

///|
fn dense_iteration(text : String) -> @comparator.IterationResult? {
  guard dense_fields(text) is Some((metadata, buffers)) else { return None }
  let row : RawIteration = @core_json.from_json(
    @core_json.parse(metadata, reject_duplicate_keys=true),
  ) catch {
    _ => return None
  }
  guard row.outputs.attach(buffers) is Some(tensors) else { return None }
  let outputs = @comparator.from_tensors(tensors) catch { _ => return None }
  let runtime = runtime_seconds(row.runtime) catch { _ => return None }
  Some({ outputs, runtime, })
}

///|
/// Decode one complete iteration object from a native or Polygraphy run
/// matrix. The surrounding reader checks runner order and iteration counts.
/// For Polygraphy, the embedded runner name must match the enclosing entry.
pub fn parse_iteration_bytes(
  input : BytesView,
  name : String,
  polygraphy~ : Bool = false,
) -> @comparator.IterationResult raise @comparator.InputError {
  let row = decode_iteration(input, name, polygraphy)
  guard !name.is_blank() else {
    raise @comparator.InvalidInput("blank runner name")
  }
  if row.runtime is Some(t) && (!t.is_finite() || t < 0) {
    raise @comparator.InvalidInput("runtime must be finite and non-negative")
  }
  row
}

///|
fn decode_iteration(
  input : BytesView,
  name : String,
  polygraphy : Bool,
) -> @comparator.IterationResult raise @comparator.InputError {
  if polygraphy &&
    input.length() >= 4096 &&
    packed_iteration(input, name) is Some(row) {
    return row
  }
  let text = @utf8.decode(input) catch {
    _ => raise @comparator.InvalidInput("expected UTF-8 iteration")
  }
  if !polygraphy && text.length() >= 4096 && dense_iteration(text) is Some(row) {
    return row
  }
  let value = @core_json.parse(text, reject_duplicate_keys=true) catch {
    e => raise @comparator.InvalidInput("invalid iteration: \{e}")
  }
  if polygraphy {
    let row : PolyIteration = @core_json.from_json(value) catch {
      e => raise @comparator.InvalidInput("invalid Polygraphy iteration: \{e}")
    }
    row.decode(name)
  } else {
    let row : RawIteration = @core_json.from_json(value) catch {
      e => raise @comparator.InvalidInput("invalid iteration: \{e}")
    }
    { outputs: row.outputs.decode(), runtime: runtime_seconds(row.runtime), }
  }
}
