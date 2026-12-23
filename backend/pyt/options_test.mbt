// SPDX-License-Identifier: Apache-2.0

///|
test "a PyTorch runner stays lazy and validates the declared signature" {
  let network = @pyt.Model::Python("unloaded.py", "load_model")
  let runner = @pyt.runner(@pyt.options(network))
  assert_false(runner.is_active())
  assert_eq(runner.name(), "pyt")
  for device in ["", "mps", "cuda:-1", "cuda:x", "cuda:"] {
    ignore(@test.expect_error(() => @pyt.options(network, device~)))
  }
  ignore(@test.expect_error(() => @pyt.options(network, outputs=["x", "x"])))
  ignore(@test.expect_error(() => @pyt.options(TorchScript("old.pt"))))
  ignore(@test.expect_error(() => @pyt.options(Exported("model.pt2"))))
  let inputs = @mtc.metadata([
    @mtc.spec("x", "float32", [Symbol("n"), Fixed(2)]),
  ])
  ignore(
    @pyt.options(Exported("model.pt2"), inputs~, outputs=["y"], device="cuda:1"),
  )
}
