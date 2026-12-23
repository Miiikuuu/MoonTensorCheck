// SPDX-License-Identifier: Apache-2.0

///|
// Raw signed integers at the limits of Int64 cannot be stored exactly in
// Double. Keep the original bits through the whole PyTorch session.
fn check_packed() -> Unit raise @mtc.InputError {
  let config = @pyt.options(
    Python("examples/frameworks/torch_model.py", "load_identity"),
    inputs=@mtc.metadata([@mtc.spec("x", "int64", [Dynamic])]),
    outputs=["copy"],
  )
  let session = @pyt.open_packed(config)
  defer session.close()
  let raw = b"\xff\xff\xff\xff\xff\xff\xff\x7f\x00\x00\x00\x00\x00\x00\x00\x80"
  let values = @mtc.PackedTensor::new(raw, name="x", shape=[2], dtype=I64)
  let (first, _) = session.infer([values])
  let empty = @mtc.PackedTensor::new(b"", name="x", shape=[0], dtype=I64)
  let (next, _) = session.infer([empty])
  session.close()
  guard first.length() == 1 &&
    first[0].name == "copy" &&
    first[0].dtype == I64 &&
    first[0].data == raw &&
    next.length() == 1 &&
    next[0].shape == [0] &&
    next[0].data.is_empty() else {
    raise @mtc.InvalidInput("packed outputs differ")
  }
}

///|
async fn main {
  check_packed() catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println("Int64 limits and an empty tensor survived two calls")
}
