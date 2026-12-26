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
async fn[T] Replay::read_batch(
  self : Replay[T],
  max_iterations~ : Int32 = 128,
) -> @mtc.Dataset {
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
  let batch = reader.read(self.position, max_iterations~) catch {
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
async fn[T] Replay::next(self : Replay[T], max_iterations~ : Int32 = 128) -> T {
  if self.remaining == 0 {
    self.current = Iter::empty()
    let (length, items) = (self.unpack)(self.read_batch(max_iterations~))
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
// Later isolated runners always replay saved feeds, even when the first
// runner received its inputs from a generator or a Python script.
priv enum FeedSource {
  Generated(@mtc.DataLoader)
  Saved(Replay[@mtc.Tensors])
  Scripted(ScriptRows)
}

///|
async fn FeedSource::open(
  options : InferenceOptions,
  runner : @base.Runner,
  paths : ArrayView[String],
) -> FeedSource {
  FeedSource::create(
    options.generation,
    options.input_script,
    runner.input_metadata(),
    paths,
  )
}

///|
async fn FeedSource::create(
  generation : Generation,
  script : InputScript?,
  metadata : @mtc.TensorMetadata,
  paths : ArrayView[String],
) -> FeedSource {
  if !paths.is_empty() {
    Saved(input_replay(paths))
  } else if script is Some(spec) {
    Scripted(ScriptRows::open(spec))
  } else {
    Generated(generation.loader(metadata))
  }
}

///|
fn FeedSource::close(self : FeedSource) -> Unit {
  match self {
    Generated(_) => ()
    Saved(reader) => reader.close()
    Scripted(rows) => rows.reader.close()
  }
}

///|
async fn FeedSource::next(
  self : FeedSource,
  index : Int32,
) -> (@mtc.Tensors, Bool) {
  match self {
    Generated(loader) => (loader.sample(index), index + 1 < loader.length())
    Scripted(rows) => rows.next()
    Saved(reader) => {
      let row = reader.next()
      (row, reader.more())
    }
  }
}

///|
async fn output_replay(path : String) -> Replay[@mtc.RunResults] {
  // Validate names per source before joining. Otherwise one file could lose
  // a runner while its neighbor gains the same name, hiding a layout change.
  let order = []
  replay([path], d => {
    let runs = @mtc.as_runs(d, path)
    if order.is_empty() {
      for r in runs.runners {
        order.push(r.name)
      }
    } else {
      guard runs.runners.length() == order.length() else {
        raise @mtc.InvalidInput("\{path}: saved runner count changed")
      }
      for i, runner in runs.runners {
        guard runner.name == order[i] else {
          raise @mtc.InvalidInput(
            "\{path}: expected runner \{order[i]} at position \{i}",
          )
        }
      }
    }
    (runs.iteration_count(), runs.split())
  })
}

///|
// Join one sample from every saved result, optionally after the live group.
// Check the end of each stream before exposing a partially aligned sample.
async fn aligned_outputs(
  readers : ArrayView[Replay[@mtc.RunResults]],
  index : Int32,
  live? : (@mtc.RunResults, Bool),
) -> (@mtc.RunResults, Bool) {
  if readers.is_empty() && live is Some(row) {
    return row
  }
  let parts = []
  let mut more = false
  if live is Some((runs, pending)) {
    parts.push(runs)
    more = pending
  }
  for i, reader in readers {
    let batch = reader.next()
    if parts.is_empty() {
      more = reader.more()
    } else if reader.more() != more {
      let kind = if live is Some(_) {
        "saved outputs and inputs"
      } else {
        "saved outputs"
      }
      raise @mtc.InvalidInput(
        "\{kind} have different iteration counts at sample \{index} (saved source \{i})",
      )
    }
    parts.push(batch)
  }
  let joined = if parts.length() == 1 {
    parts[0]
  } else {
    @mtc.join_runs(parts)
  }
  (joined, more)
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
async fn load_results(
  paths : ArrayView[String],
  live? : @mtc.RunResults,
) -> @mtc.RunResults {
  let sources = []
  if live is Some(runs) {
    if paths.is_empty() {
      return runs
    }
    sources.push(runs)
  }
  for path in paths {
    let reader = output_replay(path)
    defer reader.close()
    let batches = []
    while reader.more() {
      batches.push(reader.next())
    }
    sources.push(@mtc.concat_runs(batches))
  }
  if sources.length() == 1 {
    sources[0]
  } else {
    @mtc.join_runs(sources)
  }
}
