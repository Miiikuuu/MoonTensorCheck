// SPDX-License-Identifier: Apache-2.0

///|
let adapt_usage =
  #|Usage: moontensorcheck data adapt METADATA INPUT -o OUTPUT [options]
  #|  --map TARGET SOURCE   Read a source tensor under a different name
  #|  --transpose TARGET AXES   Permute axes, for example 0,2,3,1
  #|  --reshape    Allow row-major reshaping with up to one inferred dimension
  #|  --cast       Allow checked conversions to the requested dtypes
  #|  --runner I   Use one output runner as the input sequence
  #|  --polygraphy Write NumPy-backed Polygraphy JSON

///|
async fn adapt_inputs(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(adapt_usage)
    return 0
  }
  let paths = []
  let mut destination = None
  let mut runner = None
  let mut cast = false
  let mut reshape = false
  let mut polygraphy = false
  let mapping = Map([])
  let permutations = Map([])
  for i = 0; i < args.length(); i = i + 1 {
    match args[i] {
      "--cast" => cast = true
      "--reshape" => reshape = true
      "--polygraphy" => polygraphy = true
      "--runner" => {
        runner = Some(integer_option(args, i, runner))
        continue i + 2
      }
      "-o" | "--output" if i + 1 < args.length() && destination is None => {
        destination = Some(args[i + 1])
        continue i + 2
      }
      "--map" if i + 2 < args.length() && !mapping.contains(args[i + 1]) => {
        mapping[args[i + 1]] = args[i + 2]
        continue i + 3
      }
      "--transpose" if i + 2 < args.length() &&
        !permutations.contains(args[i + 1]) => {
        permutations[args[i + 1]] = parse_dims(args[i + 2])
        continue i + 3
      }
      name if name.has_prefix("-") =>
        raise @mtc.InvalidInput("invalid data adapt argument: \{name}")
      path => paths.push(path)
    }
  }
  guard paths is [spec, source] && destination is Some(target) else {
    raise @mtc.InvalidInput(adapt_usage)
  }
  let metadata = read_metadata(spec)
  let inputs = @mtc.input_cache(load_data(source), runner?)
  let result = inputs.adapt(metadata, mapping~, permutations~, cast~, reshape~)
  save_data(target, result.inputs(), polygraphy)
  0
}
