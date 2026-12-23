// SPDX-License-Identifier: Apache-2.0

///|
// A self-contained ONNX graph with a single Relu node. Input x and output y
// are float32 tensors of shape [batch, 2]. IR version 9 and opset 17.
let relu : Bytes = b"\x08\x09\x3a\x48\x0a\x0c\x0a\x01\x78\x12\x01\x79\x22\x04\x52\x65\x6c\x75\x12\x04\x74\x69\x6e\x79\x5a\x18\x0a\x01\x78\x12\x13\x0a\x11\x08\x01\x12\x0d\x0a\x07\x12\x05\x62\x61\x74\x63\x68\x0a\x02\x08\x02\x62\x18\x0a\x01\x79\x12\x13\x0a\x11\x08\x01\x12\x0d\x0a\x07\x12\x05\x62\x61\x74\x63\x68\x0a\x02\x08\x02\x42\x04\x0a\x00\x10\x11"

///|
async fn main {
  let result = try {
    let settings = @ort.options(threads=1)
    let input = @mtc.from_tensors([
      { name: "x", dtype: "float32", shape: [2, 2], data: [-1, 2, 3, -4], },
    ])
    if @env.args().contains("--packed") {
      let session = @ort.open_packed(Memory(relu), settings~)
      defer session.close()
      let x = @mtc.PackedTensor::from_tensor(input.get("x").unwrap())
      let (first, _) = session.infer([x])
      let next = @mtc.PackedTensor::new(
        b"\x00\x00\x00\x40\x00\x00\x80\x3f",
        name="x",
        dtype=F32,
        shape=[1, 2],
      )
      ignore(session.infer([next]))
      @mtc.from_tensors(first.map(t => t.unpack()))
    } else {
      let runner = @ort.runner(Memory(relu), settings~)
      runner.with_session(r => r.infer(input).outputs)
    }
  } catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(@json.to_json(result).stringify())
}
