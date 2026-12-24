// SPDX-License-Identifier: Apache-2.0

///|
/// One synchronous copy, then two ordered transfers on a separate stream.
/// Preserve the exact bits of signed integers outside Double's exact range.
fn transfers() -> Json raise @mtc.InputError {
  let device = @gpu.open()
  defer device.close()
  let stream = device.stream()
  defer stream.close()
  let array = device.array([4], dtype=I64)
  defer array.close()
  let address = array.pointer()
  let capacity = array.capacity()
  array.resize([2])
  let reused = address == array.pointer() && capacity == array.capacity()
  let bits = b"\xff\xff\xff\xff\xff\xff\xff\x7f\x00\x00\x00\x00\x00\x00\x00\x80"
  let data = @mtc.PackedTensor::new(bits, name="limits", dtype=I64, shape=[2])
  array.copy_from(data)
  let first = array.copy_to()
  let tail = array.view(offset=8, dtype=U8, shape=[8])
  let aligned = tail.pointer() == address + 8UL
  let bytes = tail.copy_to()
  let empty = device.raw(0)
  defer empty.close()
  let zero = empty.copy_to()

  // A ticket retains the original allocation after the owner is closed.
  let upload = stream.upload(array, data)
  defer upload.close()
  let download = stream.download(array.view(), name="result")
  defer download.close()
  array.close()
  stream.close()
  device.close()
  let result = download.wait()
  upload.wait()
  guard reused &&
    aligned &&
    first.data == bits &&
    result.data == bits &&
    bytes.data == bits[8:].to_owned() &&
    zero.data.is_empty() else {
    raise @mtc.InvalidInput("CUDA transfer mismatch")
  }
  {
    "device": @json.to_json(device.info()),
    "reused": @json.to_json(reused),
    "capacity": @json.to_json(capacity),
    "tail": @json.to_json(
      Array::makei(bytes.data.length(), i => bytes.data[i].to_int()),
    ),
    "bytes": @json.to_json(
      Array::makei(result.data.length(), i => result.data[i].to_int()),
    ),
    "empty": @json.to_json(zero.data.length()),
  }
}

///|
async fn main {
  let result = transfers() catch {
    @mtc.InvalidInput(reason) => {
      @stdio.stderr.text.write("error: \{reason}\n")
      @env.exit(2)
    }
  }
  println(result.stringify())
}
