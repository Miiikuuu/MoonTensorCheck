// SPDX-License-Identifier: Apache-2.0

///|
// Compare a three-channel NCHW result against an NHWC reference. The
// reference formula does not use the implementation's transpose routine.
fn run_layout(
  side : Int32,
  repeats : Int32,
  compare? : (@mtc.Tensors, @mtc.Tensors) -> @mtc.Report raise @mtc.InputError,
) -> Unit raise {
  guard side >= 4 && side <= 1024 && repeats > 0 && repeats <= 10000 else {
    fail("expected 4 to 1024 pixels per side and 1 to 10000 repeats")
  }
  let plane = side * side
  let count = plane * 3
  let reference = @mtc.from_tensors([
    {
      name: "image",
      dtype: "float64",
      shape: [1, side, side, 3],
      data: ReadOnlyArray::makei(count, i => {
        (i % 3 * plane + i / 3 + 1).to_double()
      }),
    },
  ])
  let actual = @mtc.from_tensors([
    {
      name: "output/IMAGE:0",
      dtype: "float64",
      shape: [1, 3, side, side],
      data: ReadOnlyArray::makei(count, i => (i + 1).to_double()),
    },
  ])
  let metadata = @mtc.metadata([
    @mtc.spec("image", "float64", [Fixed(1), Fixed(side), Fixed(side), Fixed(3)]),
  ])
  let mapping = { "image": "output/IMAGE:0" }
  let permutations : Map[String, ReadOnlyArray[Int32]] = {
    "image": [0, 2, 3, 1],
  }
  let samples_ms = []
  for i in 0..<=repeats {
    let start = @bench.monotonic_clock_start()
    let report = match compare {
      Some(f) => f(reference, actual)
      None => {
        let aligned = @mtc.coerce_inputs(
          actual,
          metadata,
          mapping~,
          permutations~,
        )
        @mtc.compare(reference, aligned, atol=0, rtol=0)
      }
    }
    let elapsed = @bench.monotonic_clock_end(start)
    guard report.passed &&
      report.checks.length() == 1 &&
      report.checks[0].stats is Some(stats) &&
      stats.count == count else {
      fail("incorrect layout comparison")
    }
    if i > 0 {
      samples_ms.push(elapsed / 1000.0)
    }
  }
  let result : Json = {
    "values": @json.to_json(count),
    "samples_ms": @json.to_json(samples_ms),
  }
  println(result.stringify())
}
