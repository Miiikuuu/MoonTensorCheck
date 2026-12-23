// SPDX-License-Identifier: Apache-2.0

///|
fn image_values(
  n : Int32,
  factor : Int32,
) -> @mtc.Tensors raise @mtc.InputError {
  let data = ReadOnlyArray::makei(n * n * 3, i => {
    (i % 65521 * factor % 65521).to_double() / 65536
  })
  @mtc.from_tensors([
    { name: "image", shape: [1, 3, n, n], dtype: "float32", data, },
  ])
}

///|
/// Measure the reusable public comparison including normalization and packing.
fn measure_lpips(model : String, n : Int32, repeats : Int32) -> Unit raise {
  let a = image_values(n, 1877)
  let b = image_values(n, 887)
  let scorer = @lpips.Scorer::new(File(model))
  defer scorer.close()
  let samples_ms = []
  for i in 0..<(repeats + 5) {
    let t = @bench.monotonic_clock_start()
    let result = scorer.compare(a, b)
    let elapsed = @bench.monotonic_clock_end(t)
    if i >= 5 {
      samples_ms.push(elapsed / 1000.0)
    }
    if samples_ms.length() == repeats {
      let summary : ScoreMeasurement = {
        samples_ms,
        passed: result.passed,
        score: result.checks[0].metric.unwrap().value,
      }
      println(@json.to_json(summary).stringify())
    }
  }
}
