// SPDX-License-Identifier: Apache-2.0

///|
/// One interpreter, its input contract and framework-specific details.
/// Internal adapters supply embedded code. The model never supplies code
/// through the tensor protocol.
struct Session {
  handle : Handle
  inputs : @mtc.TensorMetadata
  info : Json
}

///|
/// Activate an adapter using a private socket. The deadline applies to
/// activation and then separately to each inference transaction. An adapter
/// can borrow binary attachments during create_session(config, blobs).
pub fn start(
  adapter : String,
  config : Json,
  interpreter? : String,
  timeout_ms~ : Int32 = 120000,
  attachments~ : ArrayView[Bytes] = [],
) -> Session raise @mtc.InputError {
  let python = interpreter.unwrap_or_else(() => {
    @env.get_env_var("MTC_PYTHON").unwrap_or("python")
  })
  guard !python.is_blank() && !python.contains("\u0000") && timeout_ms > 0 else {
    raise @mtc.InvalidInput(
      "expected MTC_PYTHON executable and positive worker timeout",
    )
  }
  let source = adapter + "\n" + worker_code + "\nserve(create_session)\n"
  guard !source.contains("\u0000") else {
    raise @mtc.InvalidInput("invalid framework adapter")
  }
  let handle = launch(
    @utf8.encode(python + "\u0000"),
    @utf8.encode(source + "\u0000"),
    timeout_ms,
  )
  errdefer handle.release()
  handle.check()
  if attachments.is_empty() {
    handle.request(config)
  } else {
    let sizes = attachments.iter().map(blob => blob.length()).to_array()
    handle.request({ "__mtc_blobs__": @json.to_json(sizes), "config": config })
    for i, blob in attachments {
      if handle.put_bytes(blob) == 0 {
        handle.check()
        raise @mtc.InvalidInput("failed to send worker attachment \{i}")
      }
    }
  }
  // Preserve types in reusable model metadata. Per-inference shape and
  // timing responses are consumed immediately and need no number strings.
  let info = handle.response(preserve_number_repr=true)
  let inputs = @mtc.parse_metadata(info.stringify())
  { handle, inputs, info, }
}

///|
/// Backend metadata returned when activating this session.
pub fn Session::info(self : Session) -> Json {
  self.info
}

///|
/// Query a running adapter without sending a tensor or running inference.
/// Adapters without live diagnostics return their activation metadata.
pub fn Session::describe(self : Session) -> Json raise @mtc.InputError {
  errdefer self.close()
  self.handle.request({ "operation": "describe" })
  self.handle.response(preserve_number_repr=true)
}

///|
/// Explicit close is idempotent. The native handle is also finalized on drop.
pub fn Session::close(self : Session) -> Unit {
  self.handle.release()
}

///|
#derive(FromJson)
priv struct Port {
  name : String
  dtype : String
  shape : Array[Int32]
}

///|
#derive(FromJson)
priv struct Response {
  outputs : Array[Port]
  runtime : Double
}

///|
fn output_ports(
  doc : Json,
  allow_empty~ : Bool = false,
) -> Response raise @mtc.InputError {
  let result : Response = @json.from_json(doc) catch {
    e => raise @mtc.InvalidInput("invalid framework output metadata: \{e}")
  }
  guard (allow_empty || !result.outputs.is_empty()) &&
    result.runtime.is_finite() &&
    result.runtime >= 0 else {
    raise @mtc.InvalidInput(
      "missing framework outputs or invalid inference time",
    )
  }
  let names = Map([])
  for port in result.outputs {
    guard !port.name.is_blank() && !names.contains(port.name) else {
      raise @mtc.InvalidInput("invalid or duplicate output: \{port.name}")
    }
    names[port.name] = true
  }
  result
}

///|
fn Port::layout(
  self : Port,
) -> (@mtc.DataType, ReadOnlyArray[Int32], Int32) raise @mtc.InputError {
  guard @mtc.DataType::parse(self.dtype) is Some(dtype) else {
    raise @mtc.InvalidInput(
      "\{self.name}: unsupported output type \{self.dtype}",
    )
  }
  let shape = ReadOnlyArray::from_array(self.shape)
  let n = @mtc.element_count(self.name, shape)
  guard n <= @int.MAX_VALUE / dtype.itemsize() else {
    raise @mtc.InvalidInput("\{self.name}: output frame exceeds Int32")
  }
  (dtype, shape, n)
}

///|
fn tensor_header(
  name : String,
  dtype : String,
  shape : ReadOnlyArray[Int32],
) -> Json {
  {
    "name": @json.to_json(name),
    "dtype": @json.to_json(dtype),
    "shape": @json.to_json(shape),
  }
}

///|
/// Exchange little-endian data separately from names and dimensions.
/// Float32 and float64 require no intermediate MoonBit byte allocation on
/// little-endian hosts. An interrupted exchange invalidates this session.
pub fn Session::infer(
  self : Session,
  feed : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  let items = feed.tensors()
  let handle = self.handle
  errdefer handle.release()
  handle.request(
    Json::array(items.map(t => tensor_header(t.name, t.dtype, t.shape))),
  )
  handle.send_tensors(items)
  let result = output_ports(handle.response())
  { outputs: handle.receive_tensors(result), runtime: Some(result.runtime), }
}

///|
fn Handle::send_tensors(
  handle : Handle,
  items : ArrayView[@mtc.Tensor],
) -> Unit raise @mtc.InputError {
  let direct = native_le() != 0
  for tensor in items {
    let ok = match tensor.dtype {
      "float32" if direct => handle.put_floats(tensor.data, 0)
      "float64" if direct => handle.put_floats(tensor.data, 1)
      _ => handle.put_bytes(@mtc.tensor_bytes(tensor))
    }
    if ok == 0 {
      handle.check()
      raise @mtc.InvalidInput("failed to send \{tensor.name}")
    }
  }
}

///|
/// Request exactly one mapping from a data-loader adapter. A JSON null
/// header signals exhaustion. An empty mapping is a valid input-free feed.
pub fn Session::next_feed(
  self : Session,
) -> @mtc.Tensors? raise @mtc.InputError {
  errdefer self.close()
  self.handle.request({ "operation": "next_feed" })
  let header = self.handle.response()
  if header is Null {
    return None
  }
  let ports = output_ports(header, allow_empty=true)
  if ports.outputs.is_empty() {
    return Some(@mtc.empty_feed())
  }
  Some(self.handle.receive_tensors(ports))
}

///|
fn Handle::receive_tensors(
  handle : Handle,
  result : Response,
) -> @mtc.Tensors raise @mtc.InputError {
  let direct = native_le() != 0
  let outputs : Array[@mtc.Tensor] = []
  for port in result.outputs {
    let (dtype, shape, n) = port.layout()
    if direct && dtype is (F32 | F64) {
      let data = handle.get_floats(n, if dtype == F64 { 1 } else { 0 })
      handle.check()
      outputs.push({ name: port.name, shape, dtype: dtype.name(), data, })
    } else {
      let bytes = handle.get_bytes(n * dtype.itemsize())
      handle.check()
      outputs.push(
        @mtc.tensor_from_bytes(bytes, name=port.name, shape~, dtype~),
      )
    }
  }
  @mtc.from_tensors(outputs)
}

///|
/// A worker that accepts and returns packed tensors, including full-width
/// integers. Each returned output owns its data after the next invocation.
struct PackedSession {
  session : Session
  mut closed : Bool
}

///|
/// Expose the packed interface of a newly opened worker.
pub fn Session::packed(self : Session) -> PackedSession {
  { session: self, closed: false, }
}

///|
/// Return the framework data and port declarations.
pub fn PackedSession::info(self : PackedSession) -> Json {
  self.session.info()
}

///|
/// Release an active interpreter or do nothing if already closed.
pub fn PackedSession::close(self : PackedSession) -> Unit {
  self.closed = true
  self.session.close()
}

///|
/// Run a single packed feed. Report model runtime in seconds.
pub fn PackedSession::infer(
  self : PackedSession,
  feed : ArrayView[@mtc.PackedTensor],
) -> (Array[@mtc.PackedTensor], Double) raise @mtc.InputError {
  guard !self.closed else {
    raise @mtc.InvalidInput("packed session is closed")
  }
  let ordered = @mtc.check_packed_inputs(self.session.inputs, feed)
  let handle = self.session.handle
  errdefer self.close()
  handle.request(
    Json::array(
      ordered.map(t => tensor_header(t.name, t.dtype.name(), t.shape)),
    ),
  )
  for item in ordered {
    if handle.put_bytes(item.data) == 0 {
      handle.check()
      raise @mtc.InvalidInput("failed to send \{item.name}")
    }
  }
  let result = output_ports(handle.response())
  let outputs = []
  for port in result.outputs {
    let (dtype, shape, n) = port.layout()
    let data = handle.get_bytes(n * dtype.itemsize())
    handle.check()
    outputs.push(@mtc.PackedTensor::new(data, name=port.name, dtype~, shape~))
  }
  (outputs, result.runtime)
}

///|
/// Create a lazy framework runner for cached or streamed comparison.
pub fn runner(
  name : String,
  adapter : String,
  config : Json,
  interpreter? : String,
  timeout_ms~ : Int32 = 120000,
  attachments~ : ArrayView[Bytes] = [],
) -> @base.Runner raise @mtc.InputError {
  @base.Runner::new(name, () => {
    let session = start(
      adapter,
      config,
      interpreter?,
      timeout_ms~,
      attachments~,
    )
    @base.Session::{
      inputs: session.inputs,
      infer: feed => session.infer(feed),
      close: () => session.close(),
    }
  })
}

///|
/// Optional Python settings use the raw JSON value or null. MoonBit's
/// generic Option encoding wraps present values in a one-element array.
pub fn[T : @json.ToJson] optional(value : T?) -> Json {
  if value is Some(x) {
    @json.to_json(x)
  } else {
    Json::null()
  }
}
