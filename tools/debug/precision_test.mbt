// SPDX-License-Identifier: Apache-2.0

///|
test "precision search covers both endpoints, every threshold and each direction" {
  let names = Array::makei(19, i => "layer\{i}")
  for linear in [true, false] {
    for reverse in [true, false] {
      for cut in 0..<=20 {
        let search = @debug.precision_search(names, linear~, reverse~)
        let mut attempts = 0
        while search.candidate() is Some(marked) {
          attempts += 1
          assert_true(attempts <= (if linear { 20 } else { 7 }))
          if !marked.is_empty() {
            assert_eq(
              marked[0],
              if reverse {
                names[names.length() - marked.length()]
              } else {
                names[0]
              },
            )
          }
          search.advance(marked.length() >= cut)
        }
        if cut > names.length() {
          assert_true(search.best() is None)
        } else {
          assert_eq(search.best().unwrap().length(), cut)
        }
        ignore(@test.expect_error(() => search.advance(true)))
      }
    }
  }
  ignore(@test.expect_error(() => @debug.precision_search([])))
  ignore(@test.expect_error(() => @debug.precision_search(["x", "x"])))
}
