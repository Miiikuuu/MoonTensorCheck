// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Polygraphy-compatible IterationContext records. Only allow data fields,
// never runnable commands, in a replay.

///|
#derive(ToJson, FromJson)
priv struct IterationInfo {
  iteration : Int32
}

///|
#derive(ToJson, FromJson)
priv struct Context {
  state : Map[String, Json]
  iteration_info : IterationInfo
  success : Bool
  polygraphy_class : String
}

///|
fn suffixed(path : String, suffix : String) -> String {
  let ext = @path.Path(path).extname()
  path[:path.length() - ext.length()].to_owned() + suffix + ext.to_owned()
}

///|
priv struct Snapshot {
  path : String
  mut created : Bool
}

///|
async fn Snapshot::write(
  self : Snapshot,
  records : Map[String, Context],
) -> Unit {
  let contents = @json.to_json(records).stringify(indent=2) + "\n"
  if !self.created {
    @fs.write_text(self.path, contents, create_mode=CreateNew)
    self.created = true
    return
  }
  let temp = self.path + ".partial"
  @fs.write_text(temp, contents, create_mode=CreateNew)
  errdefer @fs.remove(temp, allow_missing=true)
  @fs.rename(temp, self.path, replace=true)
}

///|
priv struct Replay {
  entries : Map[String, Context]
  save : Snapshot?
  skip : Snapshot?
}

///|
async fn read_replay(path : String?, save : String?) -> Replay {
  let entries : Map[String, Context] = if path is Some(file) {
    let text = @fs.read_text(file)
    let replay : Map[String, Context] = @json.from_json(
      @json.parse(text, reject_duplicate_keys=true),
    ) catch {
      _ => raise @mtc.InvalidInput("invalid debug replay: \{file}")
    }
    for key, item in replay {
      let index = item.iteration_info.iteration
      let prefix = "_N\{index}"
      guard index >= 0 &&
        item.polygraphy_class == "IterationContext" &&
        (key == prefix || key.has_prefix(prefix + "_")) else {
        raise @mtc.InvalidInput("invalid debug replay entry: \{key}")
      }
    }
    replay
  } else {
    Map([])
  }
  {
    entries,
    save: save.map(p => { path: p, created: false, }),
    skip: save.map(p => { path: suffixed(p, "_skip_current"), created: false, }),
  }
}

///|
fn Replay::lookup(
  self : Replay,
  key : String,
  state : Map[String, Json],
) -> Bool? raise @mtc.InputError {
  guard self.entries.get(key) is Some(record) else { return None }
  for name, val in state {
    if record.state.get(name) is Some(previous) {
      guard val == previous else {
        raise @mtc.InvalidInput(
          "debug replay mismatch for \{key} field \{name}",
        )
      }
    } else if name is ("build" | "layers") {
      raise @mtc.InvalidInput("missing precision state for \{key} in replay")
    } else if name == "num_nodes" {
      raise @mtc.InvalidInput("missing node count for \{key} in replay")
    }
  }
  Some(record.success)
}

///|
async fn Replay::record(
  self : Replay,
  key : String,
  index : Int32,
  state : Map[String, Json],
  success : Bool?,
) -> Unit {
  let file = if success is None { self.skip } else { self.save }
  guard file is Some(snapshot) else { return }
  self.entries[key] = {
    state,
    iteration_info: { iteration: index, },
    success: success.unwrap_or(false),
    polygraphy_class: "IterationContext",
  }
  snapshot.write(self.entries)
}
