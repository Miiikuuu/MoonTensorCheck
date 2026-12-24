// SPDX-License-Identifier: Apache-2.0

///|
test "keep weight residency separate from activation sizing" {
  assert_true(config().preview_features is None)
  assert_true(config(preview_features=[]).preview_features is Some([]))
  let selected = config(preview_features=[
    "runtime_activation_resize_10_10", "RUNTIME_ACTIVATION_RESIZE_10_10",
  ])
  assert_true(
    selected.preview_features is Some(["RUNTIME_ACTIVATION_RESIZE_10_10"]),
  )
  ignore(
    @test.expect_error(() => config(preview_features=["profile_sharing_0806"])),
  )
  ignore(config(strongly_typed=true, weight_streaming=true))
  ignore(@test.expect_error(() => config(weight_streaming=true)))
  ignore(options(weight_streaming_budget=Percent(0.0)))
  ignore(options(weight_streaming_budget=Percent(100.0)))
  ignore(options(weight_streaming_budget=Limit(9007199254740991L)))
  let invalid : Array[WeightBudget] = [
    Percent(-0.5),
    Percent(100.1),
    Percent(0.0 / 0.0),
    Percent(1.0 / 0.0),
    Limit(-1L),
    Limit(9007199254740992L),
  ]
  for value in invalid {
    ignore(@test.expect_error(() => options(weight_streaming_budget=value)))
  }
  let opts = options(
    allocation_strategy=Runtime,
    weight_streaming_budget=Automatic,
  )
  assert_true(opts.allocation_strategy is Runtime)
  guard opts.weight_budget is Some(Object(budget)) else {
    fail("missing weight budget")
  }
  assert_true(budget.get("kind") is Some(String("auto")))
}

///|
test "older modules cannot silently ignore nondefault memory controls" {
  verify_memory_options({}, None)
  verify_memory_options({}, Some(options()))
  let settings = Some(
    options(allocation_strategy=Profile, weight_streaming_budget=Disabled),
  )
  let result : Json = {
    "activation_memory": { "strategy": "profile" },
    "weight_streaming": {},
  }
  verify_memory_options(result, settings)
  let incomplete : Json = { "activation_memory": { "strategy": "profile" } }
  ignore(@test.expect_error(() => verify_memory_options(incomplete, settings)))
  let wrong = Some(options(allocation_strategy=Runtime))
  ignore(@test.expect_error(() => verify_memory_options(result, wrong)))
}
