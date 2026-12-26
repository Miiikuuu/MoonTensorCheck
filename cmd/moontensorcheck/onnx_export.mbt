// SPDX-License-Identifier: Apache-2.0

///|
// Port numbers follow model order when known. Never derive a filename from
// a user-provided tensor name, even if that name looks like a relative path.
async fn write_test_ports(
  directory : String,
  prefix : String,
  tensors : @mtc.Tensors,
  metadata : @mtc.TensorMetadata?,
  symbols : Map[String, Int32],
) -> Unit {
  check_test_ports(tensors, metadata, symbols)
  for i, item in tensors.tensors() {
    let tensor = match metadata {
      Some(contract) => tensors.get(contract.inputs[i].name).unwrap()
      None => item
    }
    let data = @onnx.save_tensor(@mtc.PackedTensor::from_tensor(tensor))
    @fs.write_binary(
      "\{directory}/\{prefix}_\{i}.pb",
      data,
      create_mode=CreateNew,
    )
  }
}

///|
async fn export_onnx_tests(
  source : String,
  staging : String,
  model : String?,
  expected : String?,
  runner : Int32?,
  copy : Bool,
) -> String {
  let (inputs, outputs) = test_metadata(
    model,
    expected is Some(_),
    copy_to=if copy { Some("\{staging}/model.onnx") } else { None },
  )
  let feeds = input_replay([source])
  defer feeds.close()
  let references = match expected {
    Some(path) => Some(output_replay(path))
    None => None
  }
  defer (if references is Some(reader) { reader.close() })
  let mut index = 0
  while feeds.more() {
    let directory = "\{staging}/test_data_set_\{index}"
    let symbols = Map([])
    try {
      let feed = feeds.next()
      guard !feed.is_empty() || references is Some(_) else {
        raise @mtc.InvalidInput("a zero-input case needs reference outputs")
      }
      @fs.mkdir(directory)
      write_test_ports(directory, "input", feed, inputs, symbols)
      if references is Some(reader) {
        let runs = reader.next()
        guard reader.more() == feeds.more() else {
          raise @mtc.InvalidInput(
            "inputs and reference outputs have different iteration counts",
          )
        }
        guard runner is Some(_) || runs.runners.length() == 1 else {
          raise @mtc.InvalidInput("select a reference runner with --runner")
        }
        let position = runner.unwrap_or(0)
        guard position >= 0 && position < runs.runners.length() else {
          raise @mtc.InvalidInput("reference runner index out of range")
        }
        let values = runs.runners[position].iterations[0].outputs
        write_test_ports(directory, "output", values, outputs, symbols)
      }
    } catch {
      @mtc.InvalidInput(reason) =>
        raise @mtc.InvalidInput("test_data_set_\{index}: \{reason}")
      other => raise other
    }
    index += 1
  }
  "Exported \{index} ONNX test cases"
}
