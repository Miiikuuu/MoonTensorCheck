// SPDX-License-Identifier: Apache-2.0

///|
// A self-contained ONNX graph with a single Relu node. Input x and output y
// are float32 tensors of shape [batch, 2]. IR version 9 and opset 17.
let relu : Bytes = b"\x08\x09\x3a\x48\x0a\x0c\x0a\x01\x78\x12\x01\x79\x22\x04\x52\x65\x6c\x75\x12\x04\x74\x69\x6e\x79\x5a\x18\x0a\x01\x78\x12\x13\x0a\x11\x08\x01\x12\x0d\x0a\x07\x12\x05\x62\x61\x74\x63\x68\x0a\x02\x08\x02\x62\x18\x0a\x01\x79\x12\x13\x0a\x11\x08\x01\x12\x0d\x0a\x07\x12\x05\x62\x61\x74\x63\x68\x0a\x02\x08\x02\x42\x04\x0a\x00\x10\x11"

///|
/// Build a self-contained network and keep the first result after another
/// inference and the release of the engine. --large crosses the block
/// transfer boundary by two float32 values.
async fn main {
  let output = try {
    let large = @env.args().contains("--large")
    let rows = if large { 131073 } else { 2 }
    let profile = @engine.shape_range([2, 2], min=[1, 2], max=[rows, 2])
    let builder = @engine.config(profiles=[{ "x": profile }])
    let result = @engine.build(Memory(relu), builder~)
    if @env.args().contains("--inspect") {
      println(@engine.inspect(Memory(result.engine)).stringify())
      return
    }
    let session = @engine.open_packed(Memory(result.engine))
    defer session.close()
    let input = ReadOnlyArray::makei(rows * 2, i => {
      if i % 2 == 0 {
        -1.0
      } else {
        (i + 1).to_double()
      }
    })
    let tensor : @mtc.Tensor = {
      name: "x",
      dtype: "float32",
      shape: [rows, 2],
      data: input,
    }
    let (first, _) = session.infer([@mtc.PackedTensor::from_tensor(tensor)])
    let next = @mtc.PackedTensor::new(
      b"\x00\x00\x00\x40\x00\x00\x80\x3f",
      name="x",
      dtype=F32,
      shape=[1, 2],
    )
    let (second, _) = session.infer([next])
    session.close()
    let y = first[0].unpack()
    guard y.shape == [rows, 2] && second[0].unpack().data == [2, 1] else {
      raise @mtc.InvalidInput("unexpected TensorRT shape or value")
    }
    for i, x in input {
      guard y.data[i] == x.max(0.0) else {
        raise @mtc.InvalidInput("incorrect output at element \{i}")
      }
    }
    if large {
      @json.to_json(y.shape)
    } else {
      @json.to_json(y)
    }
  } catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(output.stringify())
}
