// SPDX-License-Identifier: Apache-2.0

///|
// Inspect one feed or aligned row. Only the selected payloads are decoded.
// Use the CLI's inspect data to validate the entire file.
async fn inspect_row(path : String, index : Int32) -> Json {
  guard @reader.open_data_index(path) is Some(reader) else {
    raise @mtc.InvalidInput("expected an indexed input list or run file")
  }
  defer reader.close()
  let batch = reader.read(index)
  let summary = @mtc.inspect_data(batch)
  guard batch is Runs(row) else {
    return {
      "iteration_count": @json.to_json(reader.iteration_count()),
      "iteration": @json.to_json(index),
      "inputs": @json.to_json(summary.samples[0].tensors),
    }
  }
  let entries : Array[Json] = []
  for i, runner in row.runners {
    entries.push({
      "name": Json::string(runner.name),
      "tensors": @json.to_json(summary.samples[i].tensors),
    })
  }
  {
    "iteration_count": @json.to_json(reader.iteration_count()),
    "iteration": @json.to_json(index),
    "runners": Json::array(entries),
  }
}

///|
async fn main {
  let result = try {
    guard @env.args()[1:] is [file, text] else {
      raise @mtc.InvalidInput("expected a data file and a zero-based row index")
    }
    inspect_row(file, @string.parse_int(text))
  } catch {
    @mtc.InvalidInput(msg) => {
      @stdio.stderr.text.write("error: \{msg}\n")
      @env.exit(2)
    }
    e => {
      @stdio.stderr.text.write("error: \{e}\n")
      @env.exit(2)
    }
  }
  println(result.stringify())
}
