// SPDX-License-Identifier: Apache-2.0

///|
// The ordinary in-memory path is faster for small files. Streaming only
// changes retention: even unreported rows in the current file are validated.
async fn index_run_file(
  path : String,
  part~ : Bool = false,
) -> @runfile.Reader? {
  // Split outputs normally hold a single iteration. Keep those on the
  // single-read path up to 4 MiB to avoid indexing a row just to reread it.
  let threshold = if part { 4194304L } else { 262144L }
  let lower = path.to_lower()
  if lower.has_suffix(".npy") ||
    lower.has_suffix(".npz") ||
    @fs.file_size(path) < threshold {
    return None
  }
  @runfile.open_index(path)
}

///|
async fn[T] push_indexed(
  reader : @runfile.Reader,
  stream : @mtc.RunStream[T],
  more~ : Bool = false,
) -> Bool {
  let mut proceed = true
  let mut cursor = 0
  while cursor < reader.iteration_count() {
    let batch = reader.read(cursor, max_iterations=128)
    cursor += batch.iteration_count()
    if proceed {
      proceed = stream.push(
        batch,
        more=more || cursor < reader.iteration_count(),
      )
    }
  }
  proceed
}

///|
async fn inspect_file(
  path : String,
  all~ : Bool,
  histogram~ : Bool,
  num_items? : Int32,
) -> @mtc.DataSummary {
  if @fs.kind(path) is Directory {
    return read_runs(
      [path],
      @mtc.inspection_stream(all~, histogram~, num_items?),
    )
  }
  try {
    if index_run_file(path) is Some(reader) {
      defer reader.close()
      let stream = @mtc.inspection_stream(all~, histogram~, num_items?)
      ignore(push_indexed(reader, stream))
      return stream.finish()
    }
  } catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
  @mtc.inspect_data(load_data(path), all~, histogram~, num_items?)
}

///|
// Read the requested row last. This preserves the guarantee that a bad
// tail prevents publication, without keeping the selected row in memory
// during validation of the others. Return the index in the local dataset.
async fn load_iteration(path : String, index : Int32) -> (@mtc.Dataset, Int32) {
  try {
    if index_run_file(path) is Some(reader) {
      defer reader.close()
      guard index >= 0 && index < reader.iteration_count() else {
        raise @mtc.InvalidInput("iteration index out of range")
      }
      let mut cursor = 0
      while cursor < reader.iteration_count() {
        if cursor == index {
          cursor += 1
          continue
        }
        let limit = if cursor < index { (index - cursor).min(128) } else { 128 }
        cursor += reader.read(cursor, max_iterations=limit).iteration_count()
      }
      return (Runs(reader.read(index)), 0)
    }
  } catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
  (load_data(path), index)
}

///|
async fn split_indexed(
  reader : @runfile.Reader,
  path : String,
  polygraphy : Bool,
) -> Unit {
  let existed = @fs.exists(path)
  prepare_directory(path)
  let mut created = 0
  errdefer {
    for i in 0..<created {
      @fs.remove(iteration_path(path, i), allow_missing=true)
    }
    if !existed {
      @fs.remove(path, allow_missing=true)
    }
  }
  while created < reader.iteration_count() {
    let batch = reader.read(created, max_iterations=128)
    for row in batch.split() {
      save_data(iteration_path(path, created), Runs(row), polygraphy)
      created += 1
    }
  }
}
