// SPDX-License-Identifier: Apache-2.0

///|
#derive(FromJson)
priv struct RunDocument {
  runners : Array[RawRunner]
}

///|
#derive(FromJson)
priv struct RawRunner {
  name : String
  iterations : Array[RawIteration]
}

///|
#derive(FromJson)
priv struct RawIteration {
  outputs : Document
  runtime : Double?
}

///|
/// Read a materialized MoonTensorCheck run document. Nested outputs use
/// exactly the same schema and validation rules as individual inputs.
pub fn parse_runs(
  text : String,
) -> @comparator.RunResults raise @comparator.InputError {
  let doc : RunDocument = @core_json.from_json(
    @core_json.parse(text, reject_duplicate_keys=true),
  ) catch {
    e => raise @comparator.InvalidInput("invalid run document: \{e}")
  }
  let runners = doc.runners.mapi((i, r) => {
    let iterations = ReadOnlyArray::makei(r.iterations.length(), j => {
      let sample = r.iterations[j]
      let outputs = sample.outputs.decode() catch {
        @comparator.InvalidInput(msg) =>
          raise @comparator.InvalidInput("runner \{i}, iteration \{j}: \{msg}")
      }
      @comparator.IterationResult::{ outputs, runtime: sample.runtime, }
    })
    @comparator.RunnerResults::{ name: r.name, iterations, }
  })
  @comparator.from_runs(runners)
}
