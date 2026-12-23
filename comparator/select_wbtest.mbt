// SPDX-License-Identifier: Apache-2.0

///|
test "selection matches sorting for every rank, ties, infinities and unbalanced pivots" {
  for n in [1, 2, 3, 15, 16, 17, 18, 31, 64, 127, 257] {
    let patterns = [
      Array::makei(n, i => i.to_double()),
      Array::makei(n, i => (n - i).to_double()),
      Array::make(n, 2.0),
      Array::makei(n, i => ((i * 37 + 17) % 11).to_double()),
      Array::makei(n, i => (n - 2 * i).abs().to_double()),
      Array::makei(n, i => {
        if i % 5 == 0 {
          @double.infinity
        } else {
          (i * 631 % 89).to_double()
        }
      }),
    ]
    for values in patterns {
      let sorted = values.copy()
      sorted.sort()
      for k in 0..<n {
        let value = select_rank(values.copy(), k)
        assert_true(value == sorted[k], msg="n=\{n}, k=\{k}")
        let (lo, hi) = adjacent_ranks(values.copy(), k)
        assert_true(lo == sorted[k])
        assert_true(hi == sorted.get(k + 1).unwrap_or(lo))
      }
    }
  }
}
