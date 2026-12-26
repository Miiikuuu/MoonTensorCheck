// SPDX-License-Identifier: Apache-2.0

///|
fn fold_value(
  name : String,
  width~ : Int32 = 2,
) -> @mtc.PackedTensor raise @mtc.InputError {
  @mtc.PackedTensor::new(Bytes::make(width * 4, 0), name~, dtype=F32, shape=[
    width,
  ])
}

///|
// Two leaves share an ancestor. The evaluator can reject either leaf
// without requiring ONNX Runtime in these portable graph tests.
fn fold_fixture(split~ : Bool = false) -> Model raise @mtc.InputError {
  let opset : Message = { fields: [{ tag: 2, value: Number(17), }], }
  let header : Message = {
    fields: [
      { tag: 1, value: Number(9), },
      { tag: 7, value: Blob(b""[:]), },
      { tag: 8, value: opset.nested(), },
    ],
  }
  let graph : Message = {
    fields: [
      { tag: 2, value: string_value("constant_branches"), },
      { tag: 5, value: initializer(fold_value("base")), },
    ],
  }
  let nodes = if split {
    [("Split", "base", ["a", "b"])]
  } else {
    [
      ("Neg", "base", ["common"]),
      ("Abs", "common", ["a"]),
      ("Relu", "common", ["b"]),
      ("Identity", "base", ["c"]),
    ]
  }
  for (op, input, names) in nodes {
    graph.fields.push({
      tag: 1,
      value: make_node(op, [input], names, op, "", Map([])),
    })
    for name in names {
      if name != "common" {
        let width = if split { 1 } else { 2 }
        graph.fields.push({
          tag: 12,
          value: port_value(@mtc.spec(name, "float32", [Fixed(width)])),
        })
      }
    }
  }
  assemble(header, graph)
}

///|
test "failed constant groups preserve siblings and revisit a shared ancestor once" {
  let graph = fold_fixture()
  for mode in [FoldPartitioning::Basic, Recursive] {
    let calls = []
    let failures = []
    let folded = graph.fold_constants(
      probe => {
        let name = probe.info().outputs[0].name
        calls.push(name)
        if name is ("a" | "b") {
          raise @mtc.InvalidInput("unsupported")
        }
        [fold_value(name)]
      },
      partitioning=mode,
      on_failure=(names, reason) => failures.push(names[0] + "/" + reason),
    )
    assert_true(folded.lint().passed)
    // Topological sorting can schedule the independent leaf before its peers.
    calls.sort()
    failures.sort()
    assert_eq(failures.join(","), "a/unsupported,b/unsupported")
    assert_true(folded.weight("c").shape == [2])
    if mode is Recursive {
      assert_eq(calls.join(","), "a,b,c,common")
      assert_true(folded.weight("common").shape == [2])
      assert_eq(folded.info().nodes.length(), 2)
    } else {
      assert_eq(calls.join(","), "a,b,c")
      assert_eq(folded.info().nodes.length(), 3)
    }
  }
  assert_eq(graph.info().nodes.length(), 4)
  ignore(
    @test.expect_error(() => {
      graph.fold_constants(_ => raise @mtc.InvalidInput("rejected"))
    }),
  )
}

///|
test "partitioning groups sibling outputs and never accepts broken evaluator contracts" {
  let graph = fold_fixture(split=true)
  let mut calls = 0
  let result = graph.fold_constants(
    probe => {
      calls += 1
      guard probe.info().outputs.length() == 2 else {
        raise @mtc.InvalidInput("expected both Split outputs")
      }
      [fold_value("a", width=1), fold_value("b", width=1)]
    },
    partitioning=Basic,
  )
  assert_eq(calls, 1)
  assert_true(result.info().nodes.is_empty())
  assert_eq(result.info().initializers.length(), 2)
  for bad in [[], [fold_value("b"), fold_value("a")]] {
    ignore(
      @test.expect_error(() => {
        graph.fold_constants(_ => bad, partitioning=Recursive)
      }),
    )
  }
  let limited = graph.fold_constants(
    _ => [fold_value("a", width=1), fold_value("b", width=1)],
    size_threshold=3,
    partitioning=Recursive,
  )
  assert_eq(limited.info().nodes.length(), 1)
}
