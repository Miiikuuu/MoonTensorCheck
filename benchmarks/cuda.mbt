// SPDX-License-Identifier: Apache-2.0

///|
fn copy_round_trip(
  array : @cuda.DeviceArray,
  view : @cuda.DeviceView,
  host : @mtc.PackedTensor,
  stream : @cuda.Stream?,
) -> @mtc.PackedTensor raise @mtc.InputError {
  if stream is Some(s) {
    let up = s.upload(array, host)
    defer up.close()
    let down = s.download(view)
    defer down.close()
    let out = down.wait()
    up.wait()
    out
  } else {
    array.copy_from(host)
    view.copy_to()
  }
}

///|
fn measure_transfers(
  n : Int32,
  repeats : Int32,
  pinned_limit? : Int32,
) -> Unit raise @mtc.InputError {
  let data = Bytes::makei(n, i => ((i % 251 * 107 + 13) % 251).to_byte())
  let host = @mtc.PackedTensor::new(data, name="x", shape=[n], dtype=U8)
  let device = @cuda.open()
  defer device.close()
  let stream = device.stream(pinned_limit?)
  defer stream.close()
  let array = device.raw(n)
  defer array.close()
  let view = array.view()
  let samples = Map([])
  for mode in ["sync", "stream"] {
    let active = if mode == "stream" { Some(stream) } else { None }
    let us = []
    for i in 0..<(repeats + 3) {
      let start = @bench.monotonic_clock_start()
      let result = copy_round_trip(array, view, host, active)
      let elapsed = @bench.monotonic_clock_end(start)
      guard result.data == data else {
        raise @mtc.InvalidInput("incorrect CUDA round trip")
      }
      if i >= 3 {
        us.push(elapsed)
      }
    }
    samples[mode] = us
  }
  println(@json.to_json(samples).stringify())
}
