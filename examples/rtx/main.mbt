// SPDX-License-Identifier: Apache-2.0

///|
fn profile() -> @sdk.Config raise @mtc.InputError {
  let range = @trt.shape_range([4, 2], min=[1, 2], max=[8, 2])
  @sdk.config(profiles=[Map([("x", range)])])
}

///|
/// A self-contained ONNX ModelProto can come from another model loader.
async fn compile_plan(folder : String) -> Unit {
  let data = @fs.read_binary(folder + "/models/baseline.onnx")
  let builder = profile()
  let info = @sdk.inspect(Memory(data), builder~)
  guard info is Object(fields) && fields.get("kind") is Some(String("network")) else {
    raise @mtc.InvalidInput("unexpected TensorRT-RTX network")
  }
  let result = @sdk.build_bytes(data, builder~)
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
/// Run a plan or compile an in-memory model. Check the first output again
/// after reusing the worker for a different batch size.
fn replay(
  source : @sdk.Source,
  builder? : @sdk.Config,
) -> Unit raise @mtc.InputError {
  let session = @sdk.open_packed(source, builder?)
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
fn run_memory(data : Bytes) -> Unit raise @mtc.InputError {
  let builder = profile()
  let runner = @sdk.runner(Memory(data), builder~)
  let x = @mtc.from_tensors([input(1).unpack()])
  let outputs = runner.with_session(r => r.infer(x).outputs)
  guard outputs.get("sum") is Some(total) && total.data == [0] else {
    raise @mtc.InvalidInput("unexpected TensorRT-RTX runner result")
  }
  replay(Memory(data), builder~)
}

///|
async fn main {
  let folder = "target/rtx-demo"
  try {
    if @env.args().contains("--gpu") && @env.args().contains("--memory") {
      run_memory(@fs.read_binary(folder + "/models/baseline.onnx"))
    } else if @env.args().contains("--gpu") {
      replay(Engine(folder + "/example.rtx"))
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
