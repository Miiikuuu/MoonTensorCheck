// SPDX-License-Identifier: Apache-2.0

///|
// Each file can contain a single sample or a whole batch. Only the active
// file's iterator is retained. The source count is known without peeking
// into a later file, which is important for fail-fast operation.
priv struct Replay[T] {
  files : Array[String]
  mut cursor : Int32
  mut remaining : Int32
  mut current : Iter[T]
  unpack : (@mtc.Dataset) -> (Int32, Iter[T]) raise @mtc.InputError
}

///|
async fn[T] replay(
  paths : ArrayView[String],
  unpack : (@mtc.Dataset) -> (Int32, Iter[T]) raise @mtc.InputError,
) -> Replay[T] {
  let files = iteration_files(paths, arrays=true)
  { files, cursor: 0, remaining: 0, current: Iter::empty(), unpack, }
}

///|
fn[T] Replay::more(self : Replay[T]) -> Bool {
  self.remaining > 0 || self.cursor < self.files.length()
}

///|
async fn[T] Replay::next(self : Replay[T]) -> T {
  if self.remaining == 0 {
    guard self.cursor < self.files.length() else {
      raise @mtc.InvalidInput("no more samples")
    }
    self.current = Iter::empty()
    let path = self.files[self.cursor]
    guard @fs.kind(path) == Regular else {
      raise @mtc.InvalidInput("expected a regular input file: \{path}")
    }
    let (length, items) = (self.unpack)(load_data(path))
    self.remaining = length
    self.current = items
    self.cursor += 1
  }
  guard self.current.next() is Some(row) else {
    raise @mtc.InvalidInput("empty data batch")
  }
  self.remaining -= 1
  row
}

///|
async fn input_replay(paths : ArrayView[String]) -> Replay[@mtc.Tensors] {
  replay(paths, d => {
    let samples = @mtc.samples(d)
    (samples.length(), samples.iter())
  })
}

///|
async fn output_replay(path : String) -> Replay[@mtc.RunResults] {
  replay([path], d => {
    let runs = @mtc.as_runs(d, path)
    (runs.iteration_count(), runs.split())
  })
}

///|
async fn load_inputs(paths : ArrayView[String]) -> @mtc.DataLoaderCache {
  let reader = input_replay(paths)
  let rows = []
  while reader.more() {
    rows.push(reader.next())
  }
  @mtc.input_cache(Inputs(ReadOnlyArray::from_array(rows)))
}

///|
async fn append_saved_outputs(
  runs : @mtc.RunResults,
  paths : ArrayView[String],
) -> @mtc.RunResults {
  if paths.is_empty() {
    return runs
  }
  let sources = [runs]
  for path in paths {
    let reader = output_replay(path)
    let batches = []
    while reader.more() {
      batches.push(reader.next())
    }
    sources.push(@mtc.concat_runs(batches))
  }
  @mtc.join_runs(sources)
}
