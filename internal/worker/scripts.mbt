// SPDX-License-Identifier: Apache-2.0

///|
/// Start only on explicit request. The adapter shares the script loading
/// rules between input factories and user-supplied output callbacks.
pub fn start_script(
  adapter : String,
  config : Json,
  interpreter? : String,
  timeout_ms? : Int32,
) -> Session raise @mtc.InputError {
  let code = scripts_code +
    "\n" +
    adapter +
    "\ncreate_session = bind_script(create_script)\n"
  start(code, config, interpreter?, timeout_ms?)
}

///|
/// Resolve one threshold per distinct output in a single round trip.
/// The worker sees output names only, without tensors or saved scores.
pub fn Session::thresholds(
  self : Session,
  names : Array[String],
) -> Map[String, @mtc.ScoreThreshold] raise @mtc.InputError {
  errdefer self.close()
  self.handle.request({
    "operation": "thresholds",
    "names": @json.to_json(names),
  })
  guard self.handle.response() is Array(values) &&
    values.length() == names.length() else {
    raise @mtc.InvalidInput("unexpected number of script thresholds")
  }
  let bounds = Map([])
  for i, name in names {
    bounds[name] = @mtc.parse_score_threshold(values[i]) catch {
      @mtc.InvalidInput(msg) =>
        raise @mtc.InvalidInput("\{name}: invalid script threshold: \{msg}")
    }
  }
  bounds
}

///|
fn iteration_header(
  runner : String,
  runtime : Double?,
  items : ArrayView[@mtc.Tensor],
) -> Json {
  {
    "runner_name": @json.to_json(runner),
    "runtime": optional(runtime),
    "outputs": Json::array(
      items.map(t => tensor_header(t.name, t.dtype, t.shape)),
    ),
  }
}

///|
/// Transform a runner's tensors while retaining its original name and timing.
pub fn Session::postprocess(
  self : Session,
  name : String,
  row : @mtc.IterationResult,
) -> @mtc.Tensors raise @mtc.InputError {
  errdefer self.close()
  let items = row.outputs.tensors()
  let handle = self.handle
  handle.request({
    "operation": "postprocess",
    "iterations": [iteration_header(name, row.runtime, items)],
  })
  handle.send_tensors(items)
  handle.receive_tensors(output_ports(handle.response()))
}

///|
#derive(FromJson)
priv struct ScriptDecisions {
  scores : Map[String, Json]
}

///|
/// Send both sides as a single transaction, retaining separate namespaces
/// for outputs with the same name.
pub fn Session::compare(
  self : Session,
  left : String,
  reference : @mtc.IterationResult,
  right : String,
  actual : @mtc.IterationResult,
) -> @mtc.Comparison raise @mtc.InputError {
  errdefer self.close()
  let a = reference.outputs.tensors()
  let b = actual.outputs.tensors()
  let handle = self.handle
  handle.request({
    "operation": "compare",
    "iterations": [
      iteration_header(left, reference.runtime, a),
      iteration_header(right, actual.runtime, b),
    ],
  })
  handle.send_tensors(a)
  handle.send_tensors(b)
  let response = handle.response()
  let result : ScriptDecisions = @json.from_json(response) catch {
    e => raise @mtc.InvalidInput("invalid script scores: \{e}")
  }
  @mtc.parse_comparison(result.scores) catch {
    @mtc.InvalidInput(msg) =>
      raise @mtc.InvalidInput("invalid script scores: \{msg}")
  }
}
