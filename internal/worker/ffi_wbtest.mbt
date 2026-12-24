// SPDX-License-Identifier: Apache-2.0

///|
test "activation preserves float attributes and exact integer metadata on replay" {
  let data = b"{\"alpha\":0.125,\"beta\":0.0,\"axis\":0,\"id\":9007199254740993}"
  let info = decode_response(data, preserve_number_repr=true)
  assert_eq(info.stringify(), @utf8.decode_lossy(data))
}
