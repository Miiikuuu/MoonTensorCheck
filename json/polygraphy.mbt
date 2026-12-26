// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy json/serde.py and comparator/struct.py.
// Decode only the known NumPy records. Never instantiate classes named
// by input data. Binary payloads share the checked MoonBit NPY reader.

///|
#derive(FromJson)
priv struct PolyRuns {
  lst : Array[(String, Array[PolyIteration])]
  polygraphy_class : String
}

///|
#derive(FromJson)
priv struct PolyIteration {
  outputs : Map[String, Json]
  runtime : Json?
  runner_name : String
  polygraphy_class : String
}

///|
fn decode_ndarray(
  name : String,
  value : Json,
  buffers? : Iter[Payload],
) -> @comparator.Tensor raise @comparator.InputError {
  guard value is Object(fields) else {
    raise @comparator.InvalidInput("\{name}: expected ndarray")
  }
  let record = match fields.get("polygraphy_class") {
    Some(String("LazyArray" | "LazyNumpyArray")) => {
      guard fields.get("values") is Some(Object(inner)) else {
        raise @comparator.InvalidInput("\{name}: invalid LazyArray")
      }
      inner
    }
    _ => fields
  }
  guard record.get("polygraphy_class") is Some(String("ndarray")) &&
    record.get("array") is Some(String(data)) else {
    raise @comparator.InvalidInput("\{name}: expected Polygraphy ndarray")
  }
  let bytes = match buffers {
    None =>
      @base64.decode(data, ignore_whitespace=false) catch {
        _ =>
          raise @comparator.InvalidInput("\{name}: invalid base64 in ndarray")
      }
    Some(stream) => {
      guard data.is_empty() && stream.next() is Some(chunk) else {
        raise @comparator.InvalidInput("unexpected encoded array")
      }
      chunk.decode()
    }
  }
  let values = @numpy.load_npy(bytes, name~)
  values.get(name).unwrap()
}

///|
fn decode_outputs(
  fields : Map[String, Json],
  buffers? : Iter[Payload],
) -> @comparator.Tensors raise @comparator.InputError {
  let tensors = []
  for name, value in fields {
    tensors.push(decode_ndarray(name, value, buffers?))
  }
  @comparator.from_tensors(tensors)
}

///|
fn PolyIteration::decode(
  self : PolyIteration,
  name : String,
  buffers? : Iter[Payload],
) -> @comparator.IterationResult raise @comparator.InputError {
  guard self.polygraphy_class == "IterationResult" && self.runner_name == name else {
    raise @comparator.InvalidInput("inconsistent IterationResult")
  }
  {
    outputs: decode_outputs(self.outputs, buffers?),
    runtime: runtime_seconds(self.runtime),
  }
}

///|
fn decode_poly_runs(
  value : Json,
  buffers? : Iter[Payload],
) -> @comparator.RunResults raise @comparator.InputError {
  let runs : PolyRuns = @core_json.from_json(value) catch {
    e => raise @comparator.InvalidInput("invalid Polygraphy RunResults: \{e}")
  }
  guard runs.polygraphy_class == "RunResults" else {
    raise @comparator.InvalidInput("expected RunResults")
  }
  let runners = runs.lst.mapi((i, pair) => {
    let (name, rows) = pair
    let iterations = ReadOnlyArray::makei(rows.length(), j => {
      rows[j].decode(name, buffers?) catch {
        @comparator.InvalidInput(msg) =>
          raise @comparator.InvalidInput("runner \{i}, iteration \{j}: \{msg}")
      }
    })
    @comparator.RunnerResults::{ name, iterations, }
  })
  @comparator.from_runs(runners)
}

///|
fn encode_outputs(
  outputs : @comparator.Tensors,
  wrapped : Bool,
) -> Json raise @comparator.InputError {
  let fields = Map([])
  for t in outputs.tensors() {
    guard t.name != "polygraphy_class" else {
      raise @comparator.InvalidInput(
        "polygraphy_class is reserved in Polygraphy objects",
      )
    }
    let record : Json = {
      "array": Json::string(@base64.encode(@numpy.save_npy(t))),
      "polygraphy_class": "ndarray",
    }
    fields[t.name] = if wrapped {
      Json::object({ "values": record, "polygraphy_class": "LazyArray" })
    } else {
      record
    }
  }
  Json::object(fields)
}

///|
/// Encode the current Polygraphy RunResults schema for the NumPy backend.
pub fn polygraphy_json(
  runs : @comparator.RunResults,
) -> String raise @comparator.InputError {
  let lst = []
  for runner in runs.runners {
    let rows = []
    for sample in runner.iterations {
      let item : Json = {
        "outputs": encode_outputs(sample.outputs, true),
        "runtime": match sample.runtime {
          Some(x) => Json::number(x)
          None => Json::null()
        },
        "runner_name": Json::string(runner.name),
        "polygraphy_class": "IterationResult",
      }
      rows.push(item)
    }
    lst.push(Json::array([Json::string(runner.name), Json::array(rows)]))
  }
  let value : Json = {
    "lst": Json::array(lst),
    "polygraphy_class": "RunResults",
  }
  value.stringify()
}

///|
fn runtime_seconds(value : Json?) -> Double? raise @comparator.InputError {
  match value {
    None | Some(Null) => None
    Some(Number(x, ..)) => Some(x)
    _ => raise @comparator.InvalidInput("runtime must be a number or null")
  }
}
