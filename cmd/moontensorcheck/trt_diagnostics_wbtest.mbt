// SPDX-License-Identifier: Apache-2.0

///|
test "TensorRT debug capture uses whole byte limits" {
  let parse = fn(raw : String) -> Int32? raise @mtc.InputError {
    let args = TrtArgs::new()
    ignore(args.consume(["--debug-tensor-limit", raw], 0))
    args.debug_limit()
  }
  assert_true(parse("0B") == Some(0))
  assert_true(parse("2k") == Some(2048))
  assert_true(parse("1M") == Some(1048576))
  assert_true(parse("1G") == Some(1073741824))
  assert_true(parse("2147483647") == Some(2147483647))
  let args = TrtArgs::new()
  assert_true(args.diagnostics() is None)
  assert_true(args.consume(["--mark-debug", "a", "b", "--trt"], 0) == 3)
  assert_true(args.consume(["--decomposable-attentions"], 0) == 1)
  assert_true(args.consume(["--mark-unfused-tensors-as-debug-tensors"], 0) == 1)
  assert_true(args.diagnostics() is Some(_))
  assert_true(args.has_builder_args())
  assert_false(args.has_builder_args(allow_network=true))
  assert_false(args.is_empty())
}
