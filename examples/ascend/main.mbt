// SPDX-License-Identifier: Apache-2.0

///|
// The smoke example compiles changed.onnx with discrete batches 1, 2 and 4.
fn run_batches(
  path : String,
) -> (Array[@mtc.PackedTensor], Array[@mtc.PackedTensor]) raise @mtc.InputError {
  let session = @npu.open_packed(path)
  defer session.close()
  guard session.info().batches == [1, 2, 4] else {
    raise @mtc.InvalidInput("expected demo.om from examples/ascend/smoke.sh")
  }
  let four = @mtc.PackedTensor::from_tensor({
    name: "x",
    dtype: "float32",
    shape: [4, 2],
    data: [-1, 1, 2, -2, 3, 0, 0, 4],
  })
  let (first, _) = session.infer([four])
  let one = @mtc.PackedTensor::new(Bytes::make(8, 0), name="x", dtype=F32, shape=[
    1, 2,
  ])
  let (next, _) = session.infer([one])
  (first, next)
}

///|
async fn main {
  let result : Json = try {
    guard @env.args()[1:] is [path] else {
      raise @mtc.InvalidInput("expected the path to demo.om")
    }
    let (first, next) = run_batches(path)
    // Both results own their bytes, even after the device buffers are freed.
    let large = @mtc.from_tensors(first.map(port => port.unpack()))
    let small = @mtc.from_tensors(next.map(port => port.unpack()))
    guard large.get("sum") is Some(sums) &&
      sums.shape == [4] &&
      sums.data == [1.25, 2.25, 3.25, 4.25] &&
      small.get("sum") is Some(single) &&
      single.shape == [1] &&
      single.data == [0.25] &&
      small.get("y") is Some(row) &&
      row.shape == [1, 2] &&
      row.data == [0.125, 0.125] else {
      raise @mtc.InvalidInput("unexpected dynamic batch outputs")
    }
    { "first": @json.to_json(large), "next": @json.to_json(small) }
  } catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(result.stringify())
}
