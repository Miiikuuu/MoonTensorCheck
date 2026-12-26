// SPDX-License-Identifier: Apache-2.0

///|
fn errors(
  shape : ReadOnlyArray[Int32],
  reference : ReadOnlyArray[Double],
  actual : ReadOnlyArray[Double],
) -> @mtc.ErrorView raise @mtc.InputError {
  let tensors = data => {
    @mtc.from_tensors([
      { name: "a<&>\"'\u0001", dtype: "float64", shape, data, },
    ])
  }
  let samples = []
  ignore(
    @mtc.compare_stat(tensors(reference), tensors(actual), atol=0.0, rtol=0.0, on_output=view => {
      samples.push(view)
    }),
  )
  samples[0]
}

///|
test "rendering is deterministic, escapes markup and distinguishes errors" {
  let view = errors([1, 3], [0, 1, 2], [0, 2, 4])
  let heat = @plot.heatmap(view)
  let chart = @plot.metrics(view, context="</text><script>oops</script>")
  for svg in [heat, chart] {
    assert_true(svg.has_prefix("<svg") && svg.has_suffix("</svg>"))
    assert_true(svg.contains("a&lt;&amp;&gt;&quot;&apos; "))
    assert_false(svg.contains("\u0001") || svg.contains("<script>"))
    assert_true(svg.contains("Element failures 2 / 3"))
    assert_true(svg.contains("data-index=\"2\" data-"))
    assert_true(svg.contains("data-error=\"2\""))
  }
  assert_true(heat == @plot.heatmap(view))
  assert_true(chart.contains("&lt;script&gt;"))
}

///|
test "empty tensors and zero extents have no invalid coordinates" {
  for view in [errors([4, 0], [], []), errors([], [0], [0])] {
    for svg in [@plot.heatmap(view), @plot.metrics(view)] {
      assert_false(svg.contains("=\"NaN\"") || svg.contains("=\"Infinity\""))
      assert_true(svg.contains("PASS"))
    }
  }
}
