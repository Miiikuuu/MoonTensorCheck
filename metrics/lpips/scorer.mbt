// SPDX-License-Identifier: Apache-2.0

///|
/// One lazy, reusable LPIPS AlexNet 0.1 session. The model is local and
/// explicit. No checkpoint download or framework process is involved.
struct Scorer {
  model : @onnxrt.Model
  settings : @onnxrt.Options?
  mut session : @onnxrt.PackedSession?
  mut closed : Bool
}

///|
/// Use a prepared LPIPS ONNX model from a trusted source. By default the
/// CPU provider uses one thread. Release the session with defer scorer.close().
pub fn Scorer::new(
  model : @onnxrt.Model,
  settings? : @onnxrt.Options,
) -> Scorer {
  { model, settings, session: None, closed: false, }
}

///|
/// Release native resources. Closing an already closed scorer is harmless.
pub fn Scorer::close(self : Scorer) -> Unit {
  if self.session is Some(s) {
    s.close()
    self.session = None
  }
  self.closed = true
}

///|
fn image_port(port : @mtc.TensorSpec, name : String) -> Bool {
  port.name == name &&
  port.dtype == "float32" &&
  port.shape[:] is [_, Fixed(3), _, _]
}

///|
fn Scorer::open(self : Scorer) -> @onnxrt.PackedSession raise @mtc.InputError {
  if self.session is Some(s) {
    return s
  }
  let settings = match self.settings {
    Some(x) => x
    None => @onnxrt.options(threads=1)
  }
  let session = @onnxrt.open_packed(self.model, settings~)
  errdefer session.close()
  let info = session.info()
  guard info.inputs[:] is [a, b] &&
    image_port(a, "reference") &&
    image_port(b, "actual") &&
    info.outputs[:] is [out] &&
    out.name == "lpips" &&
    out.dtype == "float32" &&
    out.shape.is_empty() else {
    raise @mtc.InvalidInput(
      "expected LPIPS ONNX inputs reference, actual (float32 NCHW) and scalar lpips",
    )
  }
  self.session = Some(session)
  session
}

///|
/// Compare all matching images, mean-reducing each batch to one score.
/// The default inclusive maximum is 0.1. Names and shapes are strict by default.
pub fn Scorer::compare(
  self : Scorer,
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
  threshold? : Double,
  threshold_by_name? : Map[String, Double],
  matching? : @mtc.Matching,
) -> @mtc.Comparison raise @mtc.InputError {
  guard !self.closed else { raise @mtc.InvalidInput("LPIPS scorer is closed") }
  @mtc.compare_lpips(
    reference,
    actual,
    threshold?,
    threshold_by_name?,
    matching?,
    score=(a, b) => {
      let left = pack_image(a, "reference")
      let right = pack_image(b, "actual")
      let (outputs, _) = self.open().infer([left, right])
      guard outputs[:] is [out] && out.shape.is_empty() && out.dtype == F32 else {
        raise @mtc.InvalidInput("LPIPS model returned an invalid score tensor")
      }
      out.unpack().data[0]
    },
  )
}
