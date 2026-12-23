// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Iteration tracking and artifact sorting adapted from Polygraphy.
// Keep output paths exclusive and replay persistence optional.

///|
/// Verdict for a single attempted or replayed iteration.
#derive(ToJson)
pub struct Step {
  key : String
  iteration : Int32
  success : Bool
  replayed : Bool
  exit_code : Int32?
  num_nodes : Int32?
}

///|
/// All attempted checks, including skipped executions restored from replay.
#derive(ToJson)
pub struct Summary {
  iterations : Int32
  passed : Int32
  failed : Int32
  replayed : Int32
  steps : ReadOnlyArray[Step]
}

///|
/// An iterative debugging session. Use a fresh session per search.
struct Session {
  check : Check
  replay : Replay
  steps : Array[Step]
  iter_info : String?
  candidate : String?
  artifacts : Array[String]
  art_dir : String
}

///|
/// Set up optional replay, per-iteration JSON, generated artifacts and an
/// intermediate model path. Existing output paths are never reused.
pub async fn session(
  check : Check,
  load_replay? : String,
  save_replay? : String,
  iter_info? : String,
  candidate? : String,
  artifacts~ : ArrayView[String] = [],
  art_dir~ : String = "artifacts",
  reserved~ : ArrayView[String] = [],
) -> Session {
  let used = Map([])
  let names = Map([])
  for path in artifacts {
    let name = @path.Path(path).basename().to_owned()
    guard !name.is_empty() && !names.contains(name) else {
      raise @mtc.InvalidInput("duplicate or empty artifact basename: \{name}")
    }
    names[name] = true
  }
  let paths = artifacts.to_owned()
  for path in reserved {
    paths.push(path)
  }
  if save_replay is Some(name) {
    paths.push(name + ".partial")
    paths.push(suffixed(name, "_skip_current") + ".partial")
  }
  for
    path in [
      save_replay,
      save_replay.map(p => suffixed(p, "_skip_current")),
      iter_info,
      candidate,
    ] {
    if path is Some(p) {
      paths.push(p)
    }
  }
  for p in paths {
    let key = @path.Path(p).resolve().to_string()
    guard !p.is_blank() && !used.contains(key) && !@fs.exists(p) else {
      raise @mtc.InvalidInput("debug output already exists or conflicts: \{p}")
    }
    used[key] = true
  }
  {
    check,
    replay: read_replay(load_replay, save_replay),
    steps: [],
    iter_info,
    candidate,
    artifacts: artifacts.to_owned(),
    art_dir,
  }
}

///|
async fn Session::sort_artifacts(
  self : Session,
  key : String,
  good : Bool,
) -> Unit {
  let bucket = if good { "good" } else { "bad" }
  let dir = @path.Path(self.art_dir) / @path.Path(bucket)
  for source in self.artifacts {
    if !@fs.exists(source) {
      @stdio.stderr.text.write("missing generated artifact: \{source}\n")
      continue
    }
    guard @fs.kind(source, follow_symlink=false) is (Regular | Directory) else {
      raise @mtc.InvalidInput(
        "expected regular artifact or directory: \{source}",
      )
    }
    let name = suffixed(@path.Path(source).basename().to_owned(), key)
    @fs.mkdir(dir.to_string(), recursive=true, allow_existing=true)
    @fs.rename(source, (dir / @path.Path(name)).to_string(), replace=false)
  }
}

///|
async fn Session::run_check(
  self : Session,
  index : Int32,
  key : String,
) -> (Bool, Int32?) {
  for path in self.artifacts {
    guard !@fs.exists(path) else {
      raise @mtc.InvalidInput("artifact already exists: \{path}")
    }
  }
  if self.iter_info is Some(path) {
    let info : IterationInfo = { iteration: index, }
    @fs.write_text(path, @json.to_json(info).stringify(), create_mode=CreateNew)
    defer @fs.remove(path, allow_missing=true)
    let result = self.check.execute(index, self.candidate)
    self.sort_artifacts(key, result.0)
    result
  } else {
    let result = self.check.execute(index, self.candidate)
    self.sort_artifacts(key, result.0)
    result
  }
}

///|
fn signature(bytes : Bytes) -> String {
  // Stable change detector for replay input, independent of process hash seeds.
  let mut n = 2166136261U
  for b in bytes {
    n = (n ^ b.to_uint()) * 16777619U
  }
  "\{bytes.length()}-\{n}"
}

///|
/// Check one command, optionally substituting a binary candidate for the
/// duration of the check. A supplied phase gives the iteration its own replay key.
pub async fn Session::step(
  self : Session,
  index : Int32,
  phase~ : String = "",
  model? : Bytes,
  num_nodes? : Int32,
  force~ : Bool = false,
) -> Step {
  guard index >= 0 &&
    (
      phase.is_empty() ||
      phase
      .iter()
      .all(c => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')
    ) else {
    raise @mtc.InvalidInput("invalid iteration index or phase")
  }
  guard (model is None) == (self.candidate is None) else {
    raise @mtc.InvalidInput(
      "model candidate and --iter-artifact must be supplied together",
    )
  }
  let key = if phase.is_empty() { "_N\{index}" } else { "_N\{index}_\{phase}" }
  let state = Map([])
  if num_nodes is Some(count) {
    state["num_nodes"] = @json.to_json(count)
  }
  if model is Some(bytes) &&
    (self.replay.save is Some(_) || self.replay.entries.contains(key)) {
    state["candidate"] = @json.to_json(signature(bytes))
  }
  let prior = self.replay.lookup(key, state)
  if !force && prior is Some(passed) {
    if self.replay.save is Some(snapshot) && !snapshot.created {
      snapshot.write(self.replay.entries)
    }
    let record : Step = {
      key,
      iteration: index,
      success: passed,
      replayed: true,
      exit_code: None,
      num_nodes,
    }
    self.steps.push(record)
    return record
  }
  self.replay.record(key, index, state, None)
  let (success, exit_code) = if self.candidate is Some(path) &&
    model is Some(data) {
    @fs.write_binary(path, data, create_mode=CreateNew)
    defer @fs.remove(path, allow_missing=true)
    self.run_check(index, key)
  } else {
    self.run_check(index, key)
  }
  self.replay.record(key, index, state, Some(success))
  let record : Step = {
    key,
    iteration: index,
    success,
    replayed: false,
    exit_code,
    num_nodes,
  }
  self.steps.push(record)
  record
}

///|
/// Return a snapshot of iteration results.
pub fn Session::summary(self : Session) -> Summary {
  let mut passed = 0
  let mut replayed = 0
  for s in self.steps {
    if s.success {
      passed += 1
    }
    if s.replayed {
      replayed += 1
    }
  }
  let iterations = self.steps.length()
  {
    iterations,
    passed,
    failed: iterations - passed,
    replayed,
    steps: ReadOnlyArray::from_array(self.steps[:].to_owned()),
  }
}

///|
/// Repeat for a positive count or until the first good or bad verdict.
/// A missing terminal verdict at the configured limit is an error.
pub async fn Session::repeat(
  self : Session,
  until : String,
  limit~ : Int32 = 100000,
) -> Summary {
  let count = if until is ("good" | "bad") {
    limit
  } else {
    @string.parse_int(until) catch {
      _ =>
        raise @mtc.InvalidInput("--until expects a positive count, good or bad")
    }
  }
  guard count > 0 && count <= limit else {
    raise @mtc.InvalidInput("iteration count must be between 1 and \{limit}")
  }
  for i in 0..<count {
    let verdict = self.step(i)
    if (until == "good" && verdict.success) ||
      (until == "bad" && !verdict.success) {
      return self.summary()
    }
  }
  if until is ("good" | "bad") {
    raise @mtc.InvalidInput("iteration limit reached before \{until} verdict")
  }
  self.summary()
}
