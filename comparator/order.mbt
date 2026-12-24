// SPDX-License-Identifier: Apache-2.0

///|
// At most this many candidate doubles per channel. The same threshold
// keeps small tensors on the single-pass in-memory selection path.
const ORDER_LIMIT = 65536

///|
const RADIX_BINS = 65536

///|
// All orderable differences have a zero sign bit. Use the next 16
// bits for the first partition. NaNs (of either sign) invalidate that
// channel before selection, but must still be safe histogram indices.
#inline
fn first_bin(x : Double) -> Int32 {
  ((x.reinterpret_as_uint64() >> 47) & 0xffffUL).to_int()
}

///|
priv struct BinCounts {
  absolute : FixedArray[Int32]
  relative : FixedArray[Int32]
}

///|
fn BinCounts::new() -> BinCounts {
  {
    absolute: FixedArray::make(RADIX_BINS, 0),
    relative: FixedArray::make(RADIX_BINS, 0),
  }
}

///|
#inline
impl ErrorSink for BinCounts with fn record(self, diff) {
  self.absolute[first_bin(diff.absolute)] += 1
  self.relative[first_bin(diff.relative)] += 1
}

///|
// A nonnegative non-NaN IEEE double is ordered by its unsigned bit pattern.
// Count successive 16-bit digits until the required values fit, or all
// 64 bits are known. A rank straddling two bins needs just the maximum
// below their boundary and the minimum above it, including ties and gaps.
priv enum RankAction {
  Count(UInt64, UInt64, Int32, FixedArray[Int32])
  Gather(Candidates)
  Boundary(Double)
  Done
}

///|
priv struct Candidates {
  start : UInt64
  mask : UInt64
  values : Array[Double]
}

///|
#inline
fn Candidates::observe(self : Candidates, x : Double) -> Unit {
  if x.reinterpret_as_uint64() - self.start <= self.mask {
    self.values.push(x)
  }
}

///|
priv struct RankWindow {
  mut rank : Int32
  adjacent : Bool
  mut action : RankAction
  mut lower : Double
  mut upper : Double
}

///|
fn RankWindow::new(
  rank : Int32,
  adjacent : Bool,
  maximum : Double,
  counts : FixedArray[Int32],
) -> RankWindow {
  let window = { rank, adjacent, action: Done, lower: maximum, upper: maximum, }
  // The decision maximum propagates NaN. A maximum of zero implies
  // that every difference in this channel is zero.
  if maximum > 0.0 {
    window.narrow(0UL, 47, counts)
  }
  window
}

///|
fn RankWindow::narrow(
  self : RankWindow,
  prefix : UInt64,
  shift : Int32,
  counts : FixedArray[Int32],
) -> Unit {
  for index, size in counts {
    if self.rank >= size {
      self.rank -= size
      continue
    }
    let start = prefix | (index.to_uint64() << shift)
    let mask = (1UL << shift) - 1UL
    self.action = if self.adjacent && self.rank == size - 1 {
      self.lower = 0.0
      self.upper = @double.infinity
      Boundary((start + mask + 1UL).reinterpret_as_double())
    } else if shift == 0 {
      self.lower = start.reinterpret_as_double()
      self.upper = self.lower
      Done
    } else if size <= ORDER_LIMIT {
      Gather({ start, mask, values: Array(capacity=size), })
    } else {
      Count(start, mask, (shift - 16).max(0), FixedArray::make(RADIX_BINS, 0))
    }
    return
  }
  abort("rank outside histogram")
}

///|
#inline
fn RankWindow::observe(self : RankWindow, x : Double) -> Unit {
  match self.action {
    Count(start, mask, shift, counts) => {
      let delta = x.reinterpret_as_uint64() - start
      if delta <= mask {
        counts[(delta >> shift).to_int()] += 1
      }
    }
    Gather(bin) => bin.observe(x)
    Boundary(split) =>
      if x < split {
        if x > self.lower {
          self.lower = x
        }
      } else if x < self.upper {
        self.upper = x
      }
    Done => ()
  }
}

///|
fn RankWindow::advance(self : RankWindow) -> Unit {
  match self.action {
    Count(prefix, _, shift, counts) => self.narrow(prefix, shift, counts)
    Gather({ values, .. }) => {
      if self.adjacent {
        let (lo, hi) = adjacent_ranks(values, self.rank)
        self.lower = lo
        self.upper = hi
      } else {
        self.lower = select_rank(values, self.rank)
        self.upper = self.lower
      }
      self.action = Done
    }
    Boundary(_) => self.action = Done
    Done => ()
  }
}

///|
// Every full traversal returns the strided reader to offset zero. No
// tensor is copied, even for multiple refinements of a transposed output.
fn[R : SampleSource] bounded_order(
  reference : Tensor,
  actual : R,
  tolerance : Tolerance,
  mode : Mode,
  maximum : (Double, Double),
  bins : BinCounts,
) -> (Double, Double) {
  let count = reference.data.length()
  let (rank, adjacent) = mode.ranks(count)
  let a = RankWindow::new(rank, adjacent, maximum.0, bins.absolute)
  let b = RankWindow::new(rank, adjacent, maximum.1, bins.relative)
  while !(a.action is Done && b.action is Done) {
    // In the common case both ranks already fit. Move the choice of
    // operation outside this hot loop for both contiguous and strided data.
    if a.action is Gather(left) && b.action is Gather(right) {
      for i, expected in reference.data {
        let diff = tolerance.evaluate(expected, actual.read_next(i))
        left.observe(diff.absolute)
        right.observe(diff.relative)
      }
    } else {
      for i, expected in reference.data {
        let diff = tolerance.evaluate(expected, actual.read_next(i))
        a.observe(diff.absolute)
        b.observe(diff.relative)
      }
    }
    a.advance()
    b.advance()
  }
  (
    mode.interpolate(count, a.lower, a.upper),
    mode.interpolate(count, b.lower, b.upper),
  )
}
