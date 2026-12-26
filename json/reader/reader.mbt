// SPDX-License-Identifier: Apache-2.0

///|
/// Read aligned iterations from a regular native or Polygraphy JSON run
/// file. The index owns a file handle and stores byte ranges, not tensors.
/// Close it when finished. Do not modify the input while it is open.
struct Reader {
  file : @fs.File
  layout : Layout
  size : Int64
  modified : @fs.Timestamp
  mut closed : Bool
}

///|
/// Number of aligned iterations in the file.
pub fn Reader::iteration_count(self : Reader) -> Int32 {
  self.layout.count
}

///|
/// Release the underlying file. Safe to call more than once.
pub fn Reader::close(self : Reader) -> Unit {
  if !self.closed {
    self.closed = true
    self.file.close()
  }
}

///|
async fn Reader::check_file(self : Reader) -> Unit {
  guard !self.closed else { raise @mtc.InvalidInput("closed run file") }
  guard self.size == self.file.size() && self.modified == self.file.mtime() else {
    raise @mtc.InvalidInput("run file changed during reading")
  }
}

///|
/// Index a JSON run file in fixed-size blocks. Returns None for files below
/// min_bytes and for unrecognized layouts, so callers can fall back to the
/// general dataset decoder. Header checks run here. Iteration payloads are
/// validated by read(), including when read out of order.
pub async fn open_index(path : String, min_bytes~ : Int64 = 0L) -> Reader? {
  guard min_bytes >= 0L else {
    raise @mtc.InvalidInput("negative minimum run file size")
  }
  guard @fs.kind(path) is Regular else {
    raise @mtc.InvalidInput("expected a regular run file")
  }
  let file = @fs.open(path, mode=ReadOnly)
  let mut keep = false
  defer (if !keep { file.close() })
  let size = file.size()
  guard size > 0L && size >= min_bytes else { return None }
  let modified = file.mtime()
  let framer = Framer::new()
  while framer.offset < size {
    let remaining = size - framer.offset
    let length = if remaining > 131072L { 131072 } else { remaining.to_int() }
    let chunk = file.at(framer.offset).read_exactly(length)
    if framer.offset == 0L &&
      chunk[:].find(b"\"runners\"") is None &&
      chunk[:].find(b"\"lst\"") is None {
      return None
    }
    guard framer.metadata.length() <= @int.MAX_VALUE - length else {
      raise @mtc.InvalidInput("run metadata exceeds the byte limit")
    }
    framer.feed(chunk)
  }
  guard framer.finish() is Some(layout) else { return None }
  let reader : Reader = { file, layout, size, modified, closed: false, }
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
    for i in 0..<self.names.length() {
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
/// Read aligned iterations starting at a zero-based index, in original
/// runner order. By default this reads one iteration. A larger max_iterations
/// lets small adjacent rows share a 128 KiB read budget. Advance the cursor
/// by the returned iteration_count(). The tensors remain valid after close().
pub async fn Reader::read(
  self : Reader,
  index : Int32,
  max_iterations~ : Int32 = 1,
) -> @mtc.RunResults {
  guard index >= 0 && index < self.layout.count else {
    raise @mtc.InvalidInput("iteration index out of range")
  }
  guard max_iterations > 0 else {
    raise @mtc.InvalidInput("max_iterations must be positive")
  }
  self.check_file()
  let count = self.layout.window(index, max_iterations)
  let runners : Array[@mtc.RunnerResults] = []
  for i, name in self.layout.names {
    let base = i * self.layout.count + index
    let offset = self.layout.spans[base].offset
    let last = self.layout.spans[base + count - 1]
    let length = (last.offset - offset).to_int() + last.size
    let input = self.file.at(offset).read_exactly(length)
    let iterations = ReadOnlyArray::makei(count, j => {
      let span = self.layout.spans[base + j]
      let start = (span.offset - offset).to_int()
      @tensor_json.parse_iteration_bytes(
        input[start:start + span.size],
        name,
        polygraphy=self.layout.polygraphy,
      ) catch {
        @comparator.InvalidInput(msg) =>
          raise @mtc.InvalidInput("runner \{i}, iteration \{index + j}: \{msg}")
      }
    })
    runners.push({ name, iterations, })
  }
  self.check_file()
  @mtc.from_runs(runners)
}
