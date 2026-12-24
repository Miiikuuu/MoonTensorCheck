// SPDX-License-Identifier: Apache-2.0

///|
test "graph snapshots preserve edge order, low-bit metadata and control nodes" {
  let node : @onnx.NodeSpec = {
    name: "reduce",
    op: "REDUCE",
    domain: "",
    inputs: ["tensor"],
    outputs: ["value"],
    attributes: { "axes": Integer(2), "op": Text("SUM") },
  }
  let check : @onnx.NodeSpec = {
    ..node,
    name: "condition",
    op: "ASSERTION",
    inputs: ["value"],
    outputs: [],
    attributes: Map([]),
  }
  let view = @onnx.graph_snapshot(
    "layer view",
    [node, check],
    inputs=[@mtc.spec("tensor", "int4", [Dynamic, Fixed(2)])],
    outputs=[@mtc.spec("value", "float32", [Dynamic])],
  )
  let restored = @onnx.parse(view.serialize())
  let graph = restored.info()
  assert_eq(graph.name, "layer view")
  assert_eq(graph.inputs[0].dtype, "int4")
  assert_eq(graph.initializers.length(), 0)
  assert_eq(graph.nodes[1].op, "ASSERTION")
  assert_eq(graph.nodes[1].outputs.length(), 0)
  assert_eq(graph.nodes[0].outputs[0], graph.nodes[1].inputs[0])
  assert_true(restored.visualize().contains("REDUCE"))
  ignore(
    @test.expect_error(() => {
      @onnx.graph_snapshot("bad", [node], inputs=[], outputs=[])
    }),
  )
}
