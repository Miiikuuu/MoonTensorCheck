// SPDX-License-Identifier: Apache-2.0

///|
// The ordinary in-memory path is faster for small files. Streaming only
// changes retention: even unreported rows in the current file are validated.
async fn eligible_for_index(path : String, part~ : Bool = false) -> Bool {
  // Split outputs normally hold a single iteration. Keep those on the
  // single-read path up to 4 MiB to avoid indexing a row just to reread it.
  let threshold = if part { 4194304L } else { 262144L }
  let lower = path.to_lower()
  if lower.has_suffix(".npy") ||
    lower.has_suffix(".npz") ||
    @fs.file_size(path) < threshold {
    return false
  }
  true
}

///|
async fn index_run_file(
  path : String,
  part~ : Bool = false,
) -> @runfile.Reader? {
  guard eligible_for_index(path, part~) else { return None }
  @runfile.open_index(path)
}

///|
async fn index_data_file(
  path : String,
  part~ : Bool = false,
) -> @runfile.DataReader? {
  guard eligible_for_index(path, part~) else { return None }
  @runfile.open_data_index(path)
}

///|
async fn[T] push_indexed(
  reader : @runfile.Reader,
  stream : @mtc.RunStream[T],
  plots? : PlotCapture,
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
      if plots is Some(writer) {
        writer.flush(runs=batch)
      }
    }
  }
  proceed
}

///|
// Read the requested row last. This preserves the guarantee that a bad
// tail prevents publication, without keeping the selected row in memory
// during validation of the others. Return the index in the local dataset.
async fn load_iteration(path : String, index : Int32) -> (@mtc.Dataset, Int32) {
  try {
    if index_data_file(path) is Some(reader) {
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
      return (reader.read(index), 0)
    }
  } catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
  (load_data(path), index)
}

///|
async fn split_indexed(
  reader : @runfile.DataReader,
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
    for row in data_rows(batch) {
      save_data(iteration_path(path, created), row, polygraphy)
      created += 1
    }
  }
}
