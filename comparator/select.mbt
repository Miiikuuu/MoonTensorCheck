// SPDX-License-Identifier: Apache-2.0

///|
fn pivot_of_three(a : Double, b : Double, c : Double) -> Double {
  if a < b {
    if b < c {
      b
    } else if a < c {
      c
    } else {
      a
    }
  } else if a < c {
    a
  } else if b < c {
    c
  } else {
    b
  }
}

///|
/// Select a zero-based rank in the reducer's private buffer, with every
/// smaller index <= the result and every larger index >= the result.
/// NaN is handled by the reducer before selection. Infinities are ordered.
fn select_rank(xs : Array[Double], k : Int32) -> Double {
  // Limit partition work on adversarial pivots. Small tails and exhausted
  // budgets use the standard sort only on the remaining interval.
  let mut budget = 6L * xs.length().to_int64()
  for left = 0, end = xs.length() {
    let width = end - left
    budget -= width.to_int64()
    if width <= 16 || budget < 0L {
      xs.mut_view(start=left, end~).sort()
      return xs[k]
    }
    let pivot = pivot_of_three(xs[left], xs[left + width / 2], xs[end - 1])
    let mut i = left
    let mut j = end - 1
    while i <= j {
      while i <= j && xs[i] < pivot {
        i += 1
      }
      while i <= j && xs[j] > pivot {
        j -= 1
      }
      if i <= j {
        xs.swap(i, j)
        i += 1
        j -= 1
      }
    }
    if k <= j {
      continue left, j + 1
    }
    if k >= i {
      continue i, end
    }
    return xs[k]
  }
}

///|
/// Select once, then find the other rank by scanning the shorter side.
/// Keep the upper neighbor even at exact quantile ranks for IEEE arithmetic.
fn adjacent_ranks(xs : Array[Double], lo : Int32) -> (Double, Double) {
  let hi = lo + 1
  if hi == xs.length() {
    let last = select_rank(xs, lo)
    return (last, last)
  }
  if hi <= xs.length() / 2 {
    let b = select_rank(xs, hi)
    let mut a = xs[0]
    for i in 1..<hi {
      if xs[i] > a {
        a = xs[i]
      }
    }
    (a, b)
  } else {
    let a = select_rank(xs, lo)
    let mut b = xs[hi]
    for i in (hi + 1)..<xs.length() {
      if xs[i] < b {
        b = xs[i]
      }
    }
    (a, b)
  }
}
