// SPDX-License-Identifier: Apache-2.0

///|
/// Prepare a device-independent plan with the SDK default target set.
async fn compile_plan(folder : String) -> Unit {
  let range = @trt.shape_range([4, 2], min=[1, 2], max=[8, 2])
  let builder = @sdk.config(profiles=[Map([("x", range)])])
  let result = @sdk.build(folder + "/models/baseline.onnx", builder~)
  @fs.write_binary(
    folder + "/example.rtx",
    result.engine,
    create_mode=CreateNew,
  )
  println("Compiled \{result.engine.length()} bytes")
}

///|
fn input(rows : Int32) -> @mtc.PackedTensor raise @mtc.InputError {
  @mtc.PackedTensor::from_tensor({
    name: "x",
    shape: [rows, 2],
    dtype: "float32",
    data: ReadOnlyArray::makei(rows * 2, i => (i - 2).to_double()),
  })
}

///|
/// Load only the trusted plan created above. Check the first output again
/// after reusing the worker for a different batch size.
fn replay(folder : String) -> Unit raise @mtc.InputError {
  let session = @sdk.open_packed(Engine(folder + "/example.rtx"))
  defer session.close()
  let (first, _) = session.infer([input(4)])
  let (second, _) = session.infer([input(1)])
  guard first.length() == 2 &&
    second.length() == 2 &&
    first[0].name == "y" &&
    first[0].shape == [4, 2] &&
    first[0].unpack().data == [0, 0, 0, 1, 2, 3, 4, 5] &&
    first[1].unpack().data == [0, 1, 5, 9] &&
    second[0].shape == [1, 2] &&
    second[1].unpack().data == [0] else {
    raise @mtc.InvalidInput("unexpected packed RTX outputs")
  }
  println("Verified 4 rows, 1 row and retained outputs")
}

///|
async fn main {
  let folder = "target/rtx-demo"
  try {
    if @env.args().contains("--gpu") {
      replay(folder)
    } else {
      compile_plan(folder)
    }
  } catch {
    error => {
      @stdio.stderr.text.write("error: \{error}\n")
      @env.exit(2)
    }
  }
}
