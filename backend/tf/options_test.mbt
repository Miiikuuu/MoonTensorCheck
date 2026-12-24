// SPDX-License-Identifier: Apache-2.0

///|
test "TensorFlow options validate names and resources without a runtime" {
  let graph = @tf.Model::Frozen("unloaded.pb")
  let config = @tf.options(graph, inputs=["x=x:0"], outputs=[
    "y=y:0", "sum=sum:0",
  ])
  let runner = @tf.runner(config)
  assert_false(runner.is_active())
  assert_eq(runner.name(), "tf")
  for bad in [[], [""], ["a=a:0", "a=b:0"], ["missing="], ["=x:0"]] {
    ignore(@test.expect_error(() => @tf.options(graph, outputs=bad)))
  }
  for fraction in [-0.1, 0.0, 1.1] {
    ignore(
      @test.expect_error(() => @tf.options(graph, gpu_memory_fraction=fraction)),
    )
  }
  ignore(@test.expect_error(() => @tf.options(graph, threads=0)))
  ignore(
    @test.expect_error(() => @tf.options(Checkpoint("dir", Some("../outside")))),
  )
  ignore(@tf.options(SavedModel("dir", "serving_default"), outputs=["*"]))
}

///|
test "ONNX conversion rejects invalid arguments before loading TensorFlow" {
  let model = @tf.Model::Frozen("unused.pb")
  for value in [0, -1] {
    ignore(
      @test.expect_error(() => @tf.to_onnx(@tf.options(model), opset=value)),
    )
  }
  for
    config in [
      @tf.options(model, save_pb="unused.pb"),
      @tf.options(model, timeline_dir="traces"),
      @tf.options(model, tensorboard_dir="events"),
    ] {
    ignore(@test.expect_error(() => @tf.to_onnx(config)))
  }
}
