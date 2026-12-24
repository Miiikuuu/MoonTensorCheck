// SPDX-License-Identifier: Apache-2.0

///|
// The comparator visits values in increasing reference index order. Use a
// compile-time choice of reader so contiguous outputs keep a direct load.
priv trait SampleSource {
  fn read_next(Self, Int32) -> Double
}

///|
#inline
impl SampleSource for Tensor with fn read_next(self, i) {
  self.data[i]
}

///|
// One cursor per output. A permutation needs storage proportional to rank,
// independent of the number of elements, even for strided data.
priv struct StridedReader {
  data : ReadOnlyArray[Double]
  extents : FixedArray[Int32]
  steps : FixedArray[Int32]
  position : FixedArray[Int32]
  mut offset : Int32
}

///|
fn StridedReader::new(
  source : Tensor,
  axes : ArrayView[Int32],
) -> StridedReader? {
  if source.data.is_empty() {
    return None
  }
  let rank = source.shape.length()
  let strides = FixedArray::make(rank, 1)
  for i = rank - 2; i >= 0; i = i - 1 {
    strides[i] = strides[i + 1] * source.shape[i + 1]
  }
  let extents = FixedArray::make(rank, 1)
  let steps = FixedArray::make(rank, 0)
  let mut n = 0
  // Drop singleton dimensions, then join contiguous axes. For NCHW to
  // NHWC, H and W are one block even though C moves across them.
  for axis in axes {
    let width = source.shape[axis]
    if width > 1 {
      let stride = strides[axis]
      if n > 0 && steps[n - 1] == width * stride {
        extents[n - 1] *= width
        steps[n - 1] = stride
      } else {
        extents[n] = width
        steps[n] = stride
        n += 1
      }
    }
  }
  if n <= 1 {
    return None
  }
  Some({
    data: source.data,
    extents,
    steps,
    position: FixedArray::make(n, 0),
    offset: 0,
  })
}

///|
#inline
impl SampleSource for StridedReader with fn read_next(self, _) {
  let value = self.data[self.offset]
  for i = self.position.length() - 1; i >= 0; i = i - 1 {
    if self.position[i] + 1 < self.extents[i] {
      self.position[i] += 1
      self.offset += self.steps[i]
      break
    }
    self.offset -= self.position[i] * self.steps[i]
    self.position[i] = 0
  }
  value
}

///|
fn Check::strided_reader(self : Check, actual : Tensor) -> StridedReader? {
  if self.alignment is Some({ permutation: Some(axes), .. }) {
    StridedReader::new(actual, axes)
  } else {
    None
  }
}

///|
// Index comparison and custom image scorers need random access. Construct
// an aligned tensor only for those consumers.
fn Check::materialize(self : Check, actual : Tensor) -> Tensor raise InputError {
  if self.alignment is Some({ permutation: Some(axes), .. }) {
    actual.transpose(ReadOnlyArray::from_array(axes))
  } else {
    actual
  }
}

///|
/// Reorder a tensor's axes in NumPy output-axis order. The data stays
/// shared for an identity, an empty tensor or a move of singleton axes
/// alone. Other permutations allocate one new row-major payload.
pub fn Tensor::transpose(
  self : Tensor,
  axes : ReadOnlyArray[Int32],
) -> Tensor raise InputError {
  let rank = self.shape.length()
  guard axes.length() == rank else {
    raise InvalidInput("\{self.name}: axis count must match rank")
  }
  guard element_count(self.name, self.shape) == self.data.length() else {
    raise InvalidInput("\{self.name}: invalid transpose input size")
  }
  let used = FixedArray::make(rank, false)
  let mut identity = true
  for i, axis in axes {
    guard axis >= 0 && axis < rank && !used[axis] else {
      raise InvalidInput("\{self.name}: invalid permutation")
    }
    used[axis] = true
    identity = identity && i == axis
  }
  if identity {
    return self
  }
  let shape = axes.map(i => self.shape[i])
  guard StridedReader::new(self, axes[:]) is Some(cursor) else {
    return { ..self, shape, }
  }
  let data = ReadOnlyArray::makei(self.data.length(), i => {
    SampleSource::read_next(cursor, i)
  })
  { ..self, shape, data, }
}
