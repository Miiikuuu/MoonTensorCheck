// SPDX-License-Identifier: Apache-2.0
//
// MT19937 for repeatable synthetic inference inputs. Follow NumPy
// RandomState's scalar-seed initialization and draw order so a given
// (seed, iteration) selects the same sample as Polygraphy's NumPy loader.

///|
priv struct Sampler {
  state : FixedArray[UInt32]
  mut next : Int32
}

///|
fn Sampler::new(seed : UInt32) -> Sampler {
  let state = FixedArray::make(624, 0U)
  state[0] = seed
  for i in 1..<624 {
    let x = state[i - 1]
    state[i] = (x ^ (x >> 30)) * 1812433253U + i.reinterpret_as_uint()
  }
  { state, next: 624, }
}

///|
#inline
fn twist(x : UInt32, y : UInt32, z : UInt32) -> UInt32 {
  let mix = (x & 0x80000000U) | (y & 0x7fffffffU)
  z ^ (mix >> 1) ^ ((0U - (y & 1U)) & 0x9908b0dfU)
}

///|
fn Sampler::refresh(self : Sampler) -> Unit {
  let s = self.state
  // The second region reads the prefix just written by this update.
  for i in 0..<227 {
    s[i] = twist(s[i], s[i + 1], s[i + 397])
  }
  for i in 227..<623 {
    s[i] = twist(s[i], s[i + 1], s[i - 227])
  }
  s[623] = twist(s[623], s[0], s[396])
  self.next = 0
}

///|
#inline
fn Sampler::word(self : Sampler) -> UInt32 {
  if self.next == 624 {
    self.refresh()
  }
  let x = self.state[self.next]
  self.next += 1
  temper(x)
}

///|
#inline
fn Sampler::word64(self : Sampler) -> UInt64 {
  let upper = self.word().to_uint64()
  (upper << 32) | self.word().to_uint64()
}

///|
#inline
fn temper(x : UInt32) -> UInt32 {
  let a = x ^ (x >> 11)
  let b = a ^ ((a << 7) & 0x9d2c5680U)
  let c = b ^ ((b << 15) & 0xefc60000U)
  c ^ (c >> 18)
}

///|
#inline
fn Sampler::uniform(self : Sampler) -> Double {
  let i = self.next
  let (a, b) = if i < 623 {
    self.next += 2
    (temper(self.state[i]) >> 5, temper(self.state[i + 1]) >> 6)
  } else {
    // An odd number of preceding integer draws can split a double
    // across adjacent state blocks.
    let x = self.word()
    (x >> 5, self.word() >> 6)
  }
  (a.to_double() * 67108864.0 + b.to_double()) / 9007199254740992.0
}

///|
// Each randint call has its own sub-word buffer. For 64-bit outputs,
// RandomState still draws one word when the interval fits in 32 bits.
fn Sampler::integers(
  self : Sampler,
  size : Int32,
  dtype : @datatype.DataType,
  low : Double,
  high : Double,
) -> ReadOnlyArray[Double] {
  if low == high {
    return ReadOnlyArray::makei(size, _ => low)
  }
  let start = low.to_int64()
  let limit = (high.to_int64() - start).reinterpret_as_uint64()
  let mask = 0xffffffffffffffffUL >> limit.clz()
  let width = match dtype {
    Boolean => 1
    I8 | U8 => 8
    I16 | U16 => 16
    _ if limit > 0xffffffffUL => 64
    _ => 32
  }
  let mut buffered = 0U
  let mut available = 0
  ReadOnlyArray::makei(size, _ => {
    let mut offset = limit + 1UL
    while offset > limit {
      let bits = if width == 64 {
        self.word64()
      } else if width == 32 {
        self.word().to_uint64()
      } else {
        if available == 0 {
          buffered = self.word()
          available = 32
        }
        let lower = buffered.to_uint64()
        buffered = buffered >> width
        available -= width
        lower
      }
      offset = bits & mask
    }
    (start + offset.reinterpret_as_int64()).to_double()
  })
}

///|
/// A seeded standard normal sampler with NumPy RandomState's paired draw
/// order. The second value of each accepted pair is reused on the next draw.
pub fn normal_sampler(seed~ : UInt32 = 1U) -> () -> Double {
  let source = Sampler::new(seed)
  let mut cache = 0.0
  let mut paired = false
  () => {
    if paired {
      paired = false
      return cache
    }
    let mut a = 0.0
    let mut b = 0.0
    let mut radius = 0.0
    while radius == 0.0 || radius >= 1.0 {
      a = source.uniform() * 2.0 - 1.0
      b = source.uniform() * 2.0 - 1.0
      radius = a * a + b * b
    }
    let scale = (-2.0 * @math.ln(radius) / radius).sqrt()
    cache = a * scale
    paired = true
    b * scale
  }
}
