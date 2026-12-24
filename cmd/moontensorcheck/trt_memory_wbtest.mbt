// SPDX-License-Identifier: Apache-2.0

///|
test "TensorRT runtime memory options support upstream sentinels and binary units" {
  let parse = fn(value : String) -> @trt.WeightBudget? raise @mtc.InputError {
    let args = TrtArgs::new()
    ignore(args.consume(["--weight-streaming-budget", value], 0))
    args.weight_budget()
  }
  assert_true(parse("-2") is Some(Disabled))
  assert_true(parse("-1") is Some(Automatic))
  assert_true(parse("0B") is Some(Limit(0L)))
  assert_true(parse("7") is Some(Limit(7L)))
  assert_true(parse("1.5K") is Some(Limit(1536L)))
  assert_true(parse("0.5m") is Some(Limit(524288L)))
  assert_true(parse("1e3") is Some(Limit(1000L)))
  assert_true(parse("0.25G") is Some(Limit(268435456L)))
  assert_true(parse("37.5%") is Some(Percent(p)) && p == 37.5)
  let args = TrtArgs::new()
  assert_true(args.allocation_strategy() is Static)
  assert_false(args.has_memory_options())
  assert_true(args.consume(["--allocation-strategy", "runtime"], 0) == 2)
  assert_true(args.allocation_strategy() is Runtime)
  assert_true(args.has_memory_options())
  assert_false(args.has_builder_args())
  ignore(args.consume(["--weight-streaming"], 0))
  assert_true(args.has_builder_args())
}
