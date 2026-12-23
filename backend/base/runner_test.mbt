// SPDX-License-Identifier: Apache-2.0

///|
fn sample(x : Double) -> @mtc.Tensors raise @mtc.InputError {
  @mtc.from_tensors([{ name: "x", dtype: "float64", shape: [1], data: [x], }])
}

///|
fn counted(
  name : String,
  events : Array[String],
  fail~ : Bool = false,
) -> @base.Runner raise @mtc.InputError {
  let inputs = @mtc.from_feed_dict(sample(0))
  @base.Runner::new(name, () => {
    events.push("open \{name}")
    @base.Session::{
      inputs,
      infer: x => {
        events.push("infer \{name}")
        if fail {
          raise @mtc.InvalidInput("backend failure")
        }
        { outputs: x, runtime: Some(0.025), }
      },
      close: () => events.push("close \{name}"),
    }
  })
}

///|
test "activation, validation before dispatch, timing and idempotent cleanup" {
  let events = []
  let runner = counted("r", events)
  let a = sample(1)
  ignore(@test.expect_error(() => runner.infer(a)))
  ignore(@test.expect_error(() => runner.input_metadata()))
  runner.activate()
  runner.activate()
  assert_true(runner.is_active() && runner.name() == "r")
  let result = runner.infer(a)
  assert_true(result.outputs.get("x").unwrap().data == [1])
  assert_true(runner.last_inference_time() == Some(0.025))
  let other = @mtc.from_tensors([
    { name: "x", dtype: "float64", shape: [], data: [1], },
  ])
  ignore(@test.expect_error(() => runner.infer(other)))
  assert_true(runner.last_inference_time() is None)
  runner.deactivate()
  runner.deactivate()
  assert_true(events == ["open r", "infer r", "close r"])
  assert_false(runner.is_active())
}

///|
test "sequential runners reuse inputs and exclude warm-ups" {
  let events = []
  let a = counted("a", events)
  let b = counted("b", events)
  let feeds = @mtc.input_cache(Inputs([sample(1), sample(2)]))
  let runs = @base.run([a, b], feeds, warm_up=1)
  assert_true(runs.iteration_count() == 2 && @mtc.compare_accuracy(runs).passed)
  assert_true(
    events ==
    [
      "open a", "infer a", "infer a", "infer a", "close a", "open b", "infer b",
      "infer b", "infer b", "close b",
    ],
  )
  assert_false(a.is_active() || b.is_active())
  ignore(@test.expect_error(() => @base.run([a], feeds, warm_up=-1)))
  let bad = counted("bad", events, fail=true)
  ignore(@test.expect_error(() => @base.run([bad], feeds)))
  assert_false(bad.is_active())
}

///|
test "streaming owns only the sessions it activated" {
  let events = []
  let a = counted("a", events)
  let b = counted("b", events)
  a.activate()
  let group = @base.activate_all([a, b])
  let stream = @mtc.accuracy_stream()
  assert_true(stream.push(group.step(sample(1)), more=true))
  assert_true(stream.push(group.step(sample(2))))
  assert_true(stream.finish().passed)
  group.close()
  group.close()
  assert_true(a.is_active() && !b.is_active())
  ignore(@test.expect_error(() => group.step(sample(3))))
  a.deactivate()
  assert_true(
    events ==
    [
      "open a", "open b", "infer a", "infer b", "infer a", "infer b", "close b",
      "close a",
    ],
  )
}

///|
test "failed activation unwinds in reverse and failed inference closes the group" {
  let events = []
  let a = counted("a", events)
  let b = counted("b", events)
  let bad = @base.Runner::new("bad", () => {
    raise @mtc.InvalidInput("missing model")
  })
  ignore(@test.expect_error(() => @base.activate_all([a, b, bad])))
  assert_true(events == ["open a", "open b", "close b", "close a"])
  assert_false(a.is_active() || b.is_active() || bad.is_active())
  let c = counted("c", events, fail=true)
  let group = @base.activate_all([a, c])
  ignore(@test.expect_error(() => group.step(sample(1))))
  assert_false(a.is_active() || c.is_active())
  assert_true(c.last_inference_time() is None)
}

///|
test "a failed loader can retry and missing backend times use a monotonic clock" {
  let metadata = @mtc.from_feed_dict(sample(0))
  let mut first = true
  let runner = @base.Runner::new("retry", () => {
    if first {
      first = false
      raise @mtc.InvalidInput("temporary failure")
    }
    {
      inputs: metadata,
      infer: x => { outputs: x, runtime: None, },
      close: () => (),
    }
  })
  ignore(@test.expect_error(() => runner.activate()))
  let row = runner.with_session(r => r.infer(sample(5)))
  assert_true(row.runtime.unwrap() >= 0)
  assert_false(runner.is_active())
}
