// SPDX-License-Identifier: Apache-2.0

///|
// Benchmark public Runner.infer, including validation, conversion and output
// allocation. Each sample also contains the narrower backend timing.
#derive(ToJson)
priv struct RunnerMeasurement {
  wall_us : Array[Double]
  run_us : Array[Double]
  sample : Array[Double]
  sum : Double
}

///|
fn run_onnxrt(model : String, n : Int32, repeats : Int32) -> Unit raise {
  let values = ReadOnlyArray::makei(n, i => (i % 32 - 16).to_double() / 16.0)
  let feed = @mtc.from_tensors([
    { name: "x", dtype: "float32", shape: [1, n], data: values, },
  ])
  let runner = @onnxrt.runner(File(model), settings=@onnxrt.options(threads=1))
  let result = runner.with_session(active => {
    let wall_us = []
    let run_us = []
    let sample = []
    let mut sum = 0.0
    for i in -5..<repeats {
      let t = @bench.monotonic_clock_start()
      let row = active.infer(feed)
      let us = @bench.monotonic_clock_end(t)
      if i >= 0 {
        wall_us.push(us)
        run_us.push(row.runtime.unwrap() * 1000000.0)
      }
      if i == repeats - 1 {
        let y = row.outputs.get("y").unwrap().data
        for k in 0..<16 {
          sample.push(y[n / 16 * k])
        }
        sample.push(y[n - 1])
        sum = row.outputs.get("sum").unwrap().data[0]
      }
    }
    RunnerMeasurement::{ wall_us, run_us, sample, sum, }
  })
  let packed = @mtc.PackedTensor::from_tensor(feed.get("x").unwrap())
  let session = @onnxrt.open_packed(
    File(model),
    settings=@onnxrt.options(threads=1),
  )
  defer session.close()
  let wall_us = []
  let run_us = []
  let sample = []
  let mut sum = 0.0
  for i in -5..<repeats {
    let t = @bench.monotonic_clock_start()
    let (outputs, seconds) = session.infer([packed])
    let us = @bench.monotonic_clock_end(t)
    if i >= 0 {
      wall_us.push(us)
      run_us.push(seconds * 1000000.0)
    }
    if i == repeats - 1 {
      let y = outputs[0].unpack().data
      for k in 0..<16 {
        sample.push(y[n / 16 * k])
      }
      sample.push(y[n - 1])
      sum = outputs[1].unpack().data[0]
    }
  }
  let raw = RunnerMeasurement::{ wall_us, run_us, sample, sum, }
  println(@json.to_json([result, raw]).stringify())
}
