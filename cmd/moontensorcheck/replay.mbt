// SPDX-License-Identifier: Apache-2.0

///|
// The active file can span multiple batches. Never open a later file just
// to find out whether a stream has more samples.
priv struct Replay[T] {
  files : Array[String]
  feeds : Bool
  mut cursor : Int32
  mut remaining : Int32
  mut index : @runfile.DataReader?
  mut position : Int32
  mut current : Iter[T]
  unpack : (@mtc.Dataset) -> (Int32, Iter[T]) raise @mtc.InputError
}

///|
async fn[T] replay(
  paths : ArrayView[String],
  arrays~ : Bool = true,
  feeds~ : Bool = false,
  unpack : (@mtc.Dataset) -> (Int32, Iter[T]) raise @mtc.InputError,
) -> Replay[T] {
  let files = iteration_files(paths, arrays~)
  {
    files,
    feeds,
    cursor: 0,
    remaining: 0,
    index: None,
    position: 0,
    current: Iter::empty(),
    unpack,
  }
}

///|
fn[T] Replay::more(self : Replay[T]) -> Bool {
  self.remaining > 0 ||
  self.index is Some(_) ||
  self.cursor < self.files.length()
}

///|
fn[T] Replay::close(self : Replay[T]) -> Unit {
  if self.index is Some(reader) {
    reader.close()
    self.index = None
  }
}

///|
async fn[T] Replay::read_batch(self : Replay[T]) -> @mtc.Dataset {
  if self.index is None {
    guard self.cursor < self.files.length() else {
      raise @mtc.InvalidInput("no more samples")
    }
    let path = self.files[self.cursor]
    guard @fs.kind(path) == Regular else {
      raise @mtc.InvalidInput("expected a regular input file: \{path}")
    }
    self.cursor += 1
    self.index = index_data_file(path, part=self.files.length() > 1)
    self.position = 0
  }
  let path = self.files[self.cursor - 1]
  guard self.index is Some(reader) else {
    return load_data(path, feed=self.feeds)
  }
  let batch = reader.read(self.position, max_iterations=128) catch {
    @mtc.InvalidInput(reason) => raise @mtc.InvalidInput("\{path}: \{reason}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
  self.position += batch.iteration_count()
  if self.position == reader.iteration_count() {
    self.close()
  }
  batch
}

///|
// Families of cached outputs historically validate the entire active file.
// An early verdict may skip the next file but must not hide a broken tail.
async fn[T] Replay::validate_tail(self : Replay[T]) -> Unit {
  while self.index is Some(_) {
    ignore(self.read_batch())
  }
}

///|
async fn[T] Replay::next(self : Replay[T]) -> T {
  if self.remaining == 0 {
    self.current = Iter::empty()
    let (length, items) = (self.unpack)(self.read_batch())
    self.remaining = length
    self.current = items
  }
  guard self.current.next() is Some(row) else {
    raise @mtc.InvalidInput("empty data batch")
  }
  self.remaining -= 1
  row
}

///|
async fn input_replay(
  paths : ArrayView[String],
  arrays~ : Bool = true,
) -> Replay[@mtc.Tensors] {
  replay(paths, arrays~, feeds=true, d => {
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
  defer reader.close()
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
    defer reader.close()
    let batches = []
    while reader.more() {
      batches.push(reader.next())
    }
    sources.push(@mtc.concat_runs(batches))
  }
  @mtc.join_runs(sources)
}
