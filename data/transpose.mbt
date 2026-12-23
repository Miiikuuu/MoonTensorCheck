// SPDX-License-Identifier: Apache-2.0

///|
/// Permute a checked tensor's axes using NumPy output-axis order.
fn transpose(
  tensor : @comparator.Tensor,
  axes : ReadOnlyArray[Int32],
) -> @comparator.Tensor raise @comparator.InputError {
  let rank = tensor.shape.length()
  guard axes.length() == rank else {
    raise @comparator.InvalidInput("\{tensor.name}: axis count must match rank")
  }
  let used = FixedArray::make(rank, false)
  let mut identity = true
  for i, axis in axes {
    guard axis >= 0 && axis < rank && !used[axis] else {
      raise @comparator.InvalidInput("\{tensor.name}: invalid permutation")
    }
    used[axis] = true
    identity = identity && i == axis
  }
  if identity {
    return tensor
  }
  let shape = axes.map(i => tensor.shape[i])
  if tensor.data.is_empty() {
    return { ..tensor, shape, }
  }
  let strides = FixedArray::make(rank, 1)
  for i = rank - 2; i >= 0; i = i - 1 {
    strides[i] = strides[i + 1] * tensor.shape[i + 1]
  }
  let permuted = axes.map(i => strides[i])
  let data = ReadOnlyArray::makei(tensor.data.length(), index => {
    let mut offset = 0
    let mut n = index
    for i = rank - 1; i >= 0; i = i - 1 {
      offset += n % shape[i] * permuted[i]
      n = n / shape[i]
    }
    tensor.data[offset]
  })
  { ..tensor, shape, data, }
}
