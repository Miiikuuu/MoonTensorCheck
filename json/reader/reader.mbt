// SPDX-License-Identifier: Apache-2.0

///|
/// An indexed JSON run matrix. Use open_data_index for files that may also
/// contain input feeds. Both readers own a handle and store byte ranges.
/// Do not modify the input while the reader is open.
struct Reader {
  data : DataReader
}

///|
/// An indexed file of input feeds or aligned run results. Close it once
/// the requested samples have been read.
struct DataReader {
  file : @fs.File
  layout : Layout
  size : Int64
  modified : @fs.Timestamp
  mut closed : Bool
}

///|
/// Number of aligned iterations in the file.
pub fn Reader::iteration_count(self : Reader) -> Int32 {
  self.data.iteration_count()
}

///|
/// Number of input feeds or aligned iterations per runner.
pub fn DataReader::iteration_count(self : DataReader) -> Int32 {
  self.layout.count
}

///|
/// Release the underlying file. Safe to call more than once.
pub fn Reader::close(self : Reader) -> Unit {
  self.data.close()
}

///|
/// Release the underlying file. Safe to call more than once.
pub fn DataReader::close(self : DataReader) -> Unit {
  if !self.closed {
    self.closed = true
    self.file.close()
  }
}

///|
async fn DataReader::check_file(self : DataReader) -> Unit {
  guard !self.closed else { raise @mtc.InvalidInput("closed data file") }
  guard self.size == self.file.size() && self.modified == self.file.mtime() else {
    raise @mtc.InvalidInput("data file changed during reading")
  }
}

///|
/// Index a regular JSON run file. Return None below min_bytes or for
/// unrecognized layouts. The envelope is checked now and each iteration
/// is validated on read, including when read out of order.
pub async fn open_index(path : String, min_bytes~ : Int64 = 0L) -> Reader? {
  let indexed = open_file_index(path, min_bytes, false)
  indexed.map(data => Reader::{ data, })
}

///|
/// Index a native or Polygraphy run matrix, a top-level list of input
/// dictionaries or a native inputs object. Unrecognized layouts and small
/// files return None. The index never creates a sidecar file.
pub async fn open_data_index(
  path : String,
  min_bytes~ : Int64 = 0L,
) -> DataReader? {
  open_file_index(path, min_bytes, true)
}

///|
// Guess only where to collect offsets. The parsed envelope, exact row count
// and marker checks in Framer::finish decide whether the index is usable.
fn frame_depth(prefix : BytesView, feeds : Bool) -> Int32? {
  if feeds {
    let scanner = @lexbuf.BytesScanner(prefix)
    lexscan scanner {
      reb"^[ \t\r\n]*\[" => return Some(1)
      reb"^[ \t\r\n]*[{][ \t\r\n]*\"inputs\"[ \t\r\n]*:[ \t\r\n]*\[" =>
        return Some(2)
      _ => ()
    }
  }
  if prefix.find(b"\"runners\"") is Some(_) ||
    prefix.find(b"\"lst\"") is Some(_) {
    Some(4)
  } else {
    None
  }
}

///|
async fn open_file_index(
  path : String,
  min_bytes : Int64,
  feeds : Bool,
) -> DataReader? {
  guard min_bytes >= 0L else {
    raise @mtc.InvalidInput("negative minimum data file size")
  }
  guard @fs.kind(path) is Regular else {
    raise @mtc.InvalidInput("expected a regular data file")
  }
  let file = @fs.open(path, mode=ReadOnly)
  let mut keep = false
  defer (if !keep { file.close() })
  let size = file.size()
  guard size > 0L && size >= min_bytes else { return None }
  let modified = file.mtime()
  let first = file.at(0L).read_exactly(size.min(131072L).to_int())
  guard frame_depth(first, feeds) is Some(depth) else { return None }
  let framer = Framer::new(depth~)
  framer.feed(first)
  while framer.offset < size {
    let length = (size - framer.offset).min(131072L).to_int()
    guard framer.metadata.length() <= @int.MAX_VALUE - length else {
      raise @mtc.InvalidInput("data metadata exceeds the byte limit")
    }
    framer.feed(file.at(framer.offset).read_exactly(length))
  }
  guard framer.finish() is Some(layout) else { return None }
  let reader : DataReader = { file, layout, size, modified, closed: false, }
  reader.check_file()
  keep = true
  Some(reader)
}

///|
// Group adjacent small rows into one positioned read per runner. Always
// permit one complete iteration, even when a single tensor exceeds the
// block size. Count inter-row whitespace and separators in the budget.
fn Layout::window(self : Layout, index : Int32, limit : Int32) -> Int32 {
  let mut count = 1
  while count < limit && count < self.count - index {
    let mut total = 0L
    for i in 0..<self.names.length().max(1) {
      let base = i * self.count + index
      let last = self.spans[base + count]
      total += last.offset - self.spans[base].offset + last.size.to_int64()
      if total > 131072L {
        return count
      }
    }
    count += 1
  }
  count
}

///|
// Each input column or runner occupies one contiguous group of spans.
async fn[T] DataReader::read_rows(
  self : DataReader,
  runner : Int32,
  index : Int32,
  count : Int32,
  decode : (BytesView) -> T raise @comparator.InputError,
) -> ReadOnlyArray[T] {
  let base = runner * self.layout.count + index
  let offset = self.layout.spans[base].offset
  let last = self.layout.spans[base + count - 1]
  let length = (last.offset - offset).to_int() + last.size
  let input = self.file.at(offset).read_exactly(length)
  ReadOnlyArray::makei(count, j => {
    let span = self.layout.spans[base + j]
    let start = (span.offset - offset).to_int()
    decode(input[start:start + span.size]) catch {
      @comparator.InvalidInput(msg) => {
        let label = if self.layout.kind is Feeds {
          "input"
        } else {
          "runner \{runner},"
        }
        raise @mtc.InvalidInput("\{label} iteration \{index+j}: \{msg}")
      }
    }
  })
}

///|
/// Read aligned iterations starting at a zero-based index, in original
/// runner order. By default this reads one iteration. A larger max_iterations
/// lets small adjacent rows share a 128 KiB read budget. Advance the cursor
/// by the returned iteration_count(). The tensors remain valid after close().
pub async fn Reader::read(
  self : Reader,
  index : Int32,
  max_iterations~ : Int32 = 1,
) -> @mtc.RunResults {
  guard self.data.read(index, max_iterations~) is Runs(runs) else {
    raise @mtc.InvalidInput("expected run results")
  }
  runs
}

///|
/// Read one or more aligned samples. Returns Inputs or Runs, preserving
/// the source format, even when the batch contains only one iteration.
/// Advance by the result's iteration_count(), which may be less than the
/// requested maximum when the encoded data exceeds the read budget.
pub async fn DataReader::read(
  self : DataReader,
  index : Int32,
  max_iterations~ : Int32 = 1,
) -> @mtc.Dataset {
  guard index >= 0 && index < self.layout.count else {
    raise @mtc.InvalidInput("iteration index out of range")
  }
  guard max_iterations > 0 else {
    raise @mtc.InvalidInput("max_iterations must be positive")
  }
  self.check_file()
  let count = self.layout.window(index, max_iterations)
  let batch : @mtc.Dataset = if self.layout.kind is Feeds {
    Inputs(self.read_rows(0, index, count, @tensor_json.parse_feed_bytes))
  } else {
    let runners : Array[@mtc.RunnerResults] = []
    let polygraphy = self.layout.kind is PolygraphyRuns
    for i, name in self.layout.names {
      let iterations = self.read_rows(i, index, count, input => {
        @tensor_json.parse_iteration_bytes(input, name, polygraphy~)
      })
      runners.push({ name, iterations, })
    }
    Runs(@mtc.from_runs(runners))
  }
  self.check_file()
  batch
}
