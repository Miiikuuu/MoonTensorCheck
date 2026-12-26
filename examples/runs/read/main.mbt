// SPDX-License-Identifier: Apache-2.0

///|
// Inspect one aligned row. This example intentionally validates only
// the selected payloads. Use the CLI's --validate to check the whole file.
async fn inspect_row(path : String, index : Int32) -> Json {
  guard @reader.open_index(path) is Some(reader) else {
    raise @mtc.InvalidInput("expected an indexed JSON run file")
  }
  defer reader.close()
  let row = reader.read(index)
  let summary = @mtc.inspect_data(Runs(row))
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
      raise @mtc.InvalidInput("expected a run file and a zero-based row index")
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
