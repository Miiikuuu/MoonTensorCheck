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
fn torch_benchmark(
  mode : String,
  model : String,
  n : Int32,
) -> @pyt.Options raise @mtc.InputError {
  @pyt.options(
    Python(model, "load_model"),
    inputs=@mtc.metadata([@mtc.spec("x", "float32", [Fixed(1), Fixed(n)])]),
    device=if mode == "pyt" { "cpu" } else { "cuda" },
  )
}

///|
fn tf_benchmark(model : String) -> @tf.Options raise @mtc.InputError {
  @tf.options(Frozen(model), inputs=["x=x:0"], outputs=["y=y:0", "sum=sum:0"])
}

///|
fn trt_benchmark(mode : String) -> @trt.Options raise @mtc.InputError {
  if mode == "trt-python" {
    @trt.options(
      python_plugins=["examples/plugins/qdp/copy_plugin.py"],
      allow_python=true,
    )
  } else {
    @trt.options()
  }
}

///|
async fn measure_runner(
  mode : String,
  model : String,
  n : Int32,
  repeats : Int32,
) -> Unit {
  let values = ReadOnlyArray::makei(n, i => (i % 32 - 16).to_double() / 16.0)
  let reference = mode == "pluginref"
  let shape : ReadOnlyArray[Int32] = if reference { [1, 1, n] } else { [1, n] }
  let feed = @mtc.from_tensors([
    { name: "x", dtype: "float32", shape, data: values, },
  ])
  let runner = if reference {
    @pluginref.runner(@onnx.parse(@fs.read_binary(model)))
  } else if mode == "tf" {
    @tf.runner(tf_benchmark(model))
  } else if mode is ("pyt" | "pyt-cuda") {
    @pyt.runner(torch_benchmark(mode, model, n))
  } else if mode == "rtx" {
    @rtx.runner(Engine(model))
  } else if mode is ("trt" | "trt-python") {
    @trt.runner(File(model), settings=trt_benchmark(mode))
  } else {
    @onnxrt.runner(File(model), settings=@onnxrt.options(threads=1))
  }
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
        if reference {
          for value in y {
            sum += value
          }
        } else {
          sum = row.outputs.get("sum").unwrap().data[0]
        }
      }
    }
    RunnerMeasurement::{ wall_us, run_us, sample, sum, }
  })
  if reference {
    println(@json.to_json([result]).stringify())
    return
  }
  let packed = @mtc.PackedTensor::from_tensor(feed.get("x").unwrap())
  let raw = if mode is ("tf" | "pyt" | "pyt-cuda") {
    let session = if mode == "tf" {
      @tf.open_packed(tf_benchmark(model))
    } else {
      @pyt.open_packed(torch_benchmark(mode, model, n))
    }
    defer session.close()
    measure_packed(n, repeats, () => session.infer([packed]))
  } else if mode == "rtx" {
    let session = @rtx.open_packed(Engine(model))
    defer session.close()
    measure_packed(n, repeats, () => session.infer([packed]))
  } else if mode is ("trt" | "trt-python") {
    let session = @trt.open_packed(File(model), settings=trt_benchmark(mode))
    defer session.close()
    measure_packed(n, repeats, () => session.infer([packed]))
  } else {
    let session = @onnxrt.open_packed(
      File(model),
      settings=@onnxrt.options(threads=1),
    )
    defer session.close()
    measure_packed(n, repeats, () => session.infer([packed]))
  }
  println(@json.to_json([result, raw]).stringify())
}

///|
fn measure_packed(
  n : Int32,
  repeats : Int32,
  infer : () -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError,
) -> RunnerMeasurement raise {
  let wall_us = []
  let run_us = []
  let sample = []
  let mut sum = 0.0
  for i in -5..<repeats {
    let t = @bench.monotonic_clock_start()
    let (outputs, seconds) = infer()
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
  { wall_us, run_us, sample, sum, }
}
