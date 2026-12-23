// SPDX-License-Identifier: Apache-2.0

///|
let example =
  #|{
  #|  "parallelism":"CP","polygraphy_class":"ShardHints",
  #|  "dist_collectives":{"group_size":2,"root":-1,"groups":[],"reduce_op":"max",
  #|    "nb_rank":2,"polygraphy_class":"DistCollective"},
  #|  "attention_layers":[{"q":"query","gather_kv":true,"gather_q":false,
  #|    "replace":null,"polygraphy_class":"AttentionLayerHint"}],
  #|  "inputs":[{"name":"x","rank":null,"seq_len_idx":0,"polygraphy_class":"ShardTensor"}],
  #|  "outputs":[],"k_seq_len_idx":2,"v_seq_len_idx":1,"kv_rank":3
  #|}

///|
test "Polygraphy null fields and tags round trip" {
  let hints = @multi_device.parse(example)
  assert_eq(hints.dist_collectives.nb_rank, 2)
  assert_true(hints.inputs[0].rank is None)
  assert_true(hints.attention_layers[0].replace is None)
  assert_true(@json.to_json(hints) == @json.parse(example))
}

///|
test "bad classes, axes and groups fail before graph edits" {
  for
    (old, next) in [
      ("ShardHints", "Other"),
      ("DistCollective", "Other"),
      ("AttentionLayerHint", "Other"),
      ("\"nb_rank\":2", "\"nb_rank\":0"),
      ("\"kv_rank\":3", "\"kv_rank\":2"),
      ("\"rank\":null", "\"rank\":0"),
      ("[]", "[-1]"),
      ("\"CP\"", "\"PP\""),
      ("\"CP\"", "\"CP\",\"parallelism\":\"TP\""),
    ] {
    ignore(
      @test.expect_error(() => {
        @multi_device.parse(example.replace(old~, new=next))
      }),
    )
  }
}
