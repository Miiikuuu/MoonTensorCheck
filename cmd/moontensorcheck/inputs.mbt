// SPDX-License-Identifier: Apache-2.0

///|
let generate_usage =
  #|Usage: moontensorcheck data generate METADATA.json -o OUTPUT [options]
  #|  --iterations N        Number of input sets (default 1)
  #|  --seed N              Initial NumPy RandomState seed (default 1)
  #|  --range LOW HIGH      Default numeric range (default 0 1)
  #|  --range-for NAME LOW HIGH  Set the range of one input
  #|  --dim SYMBOL N        Set a shared dynamic dimension
  #|  --shape NAME N,M,...  Set a complete input shape
  #|  --values NAME X,Y,... Use constant data, e.g. a shape tensor
  #|  --stream              Write a JSON file per iteration in OUTPUT
  #|  --polygraphy          Write NumPy-backed Polygraphy input JSON

///|
async fn read_metadata(path : String) -> @mtc.TensorMetadata {
  @mtc.parse_metadata(@fs.read_text(path)) catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{path}: \{msg}")
    e => raise @mtc.InvalidInput("\{path}: \{e}")
  }
}

///|
fn finite_value(text : StringView) -> Double raise @mtc.InputError {
  let x = @string.parse_double(text) catch {
    _ => raise @mtc.InvalidInput("expected a number: \{text}")
  }
  guard x.is_finite() else {
    raise @mtc.InvalidInput("expected a finite value")
  }
  x
}

///|
fn parse_dims(value : String) -> ReadOnlyArray[Int32] raise @mtc.InputError {
  if value == "[]" {
    return []
  }
  let dims = []
  for item in value.split(",") {
    let d = @string.parse_int(item.trim()) catch {
      _ => raise @mtc.InvalidInput("invalid dimension: \{item}")
    }
    dims.push(d)
  }
  ReadOnlyArray::from_array(dims)
}

///|
fn parse_values(value : String) -> ReadOnlyArray[Double] raise @mtc.InputError {
  if value == "[]" {
    return []
  }
  let values = []
  for item in value.split(",") {
    values.push(finite_value(item.trim()))
  }
  ReadOnlyArray::from_array(values)
}

///|
priv struct Generation {
  mut iterations : Int32?
  mut seed : UInt32?
  mut val_range : (Double, Double)?
  dimensions : Map[String, Int32]
  shapes : Map[String, ReadOnlyArray[Int32]]
  ranges : Map[String, (Double, Double)]
  constants : Map[String, ReadOnlyArray[Double]]
}

///|
fn Generation::new() -> Generation {
  {
    iterations: None,
    seed: None,
    val_range: None,
    dimensions: Map([]),
    shapes: Map([]),
    ranges: Map([]),
    constants: Map([]),
  }
}

///|
fn Generation::is_empty(self : Generation) -> Bool {
  self.iterations is None &&
  self.seed is None &&
  self.val_range is None &&
  self.dimensions.is_empty() &&
  self.shapes.is_empty() &&
  self.ranges.is_empty() &&
  self.constants.is_empty()
}

///|
fn Generation::consume(
  self : Generation,
  args : ArrayView[String],
  i : Int32,
) -> Int32 raise @mtc.InputError {
  match args[i] {
    "--iterations" => {
      let count = integer_option(args, i, self.iterations)
      guard count > 0 else {
        raise @mtc.InvalidInput("--iterations must be positive")
      }
      self.iterations = Some(count)
      return i + 2
    }
    "--seed" if self.seed is None && i + 1 < args.length() => {
      let n = @string.parse_uint(args[i + 1]) catch {
        _ =>
          raise @mtc.InvalidInput("seed must be a nonnegative 32-bit integer")
      }
      self.seed = Some(n)
      return i + 2
    }
    "--range" if self.val_range is None && i + 2 < args.length() => {
      self.val_range = Some(
        (finite_value(args[i + 1]), finite_value(args[i + 2])),
      )
      return i + 3
    }
    "--range-for" if i + 3 < args.length() => {
      let name = args[i + 1]
      guard !self.ranges.contains(name) else {
        raise @mtc.InvalidInput("duplicate range for \{name}")
      }
      self.ranges[name] = (finite_value(args[i + 2]), finite_value(args[i + 3]))
      return i + 4
    }
    "--input-shapes" => {
      let end = list_end(args, i + 1)
      named_shapes(args[i + 1:end], self.shapes)
      end
    }
    "--dim" | "--shape" | "--values" if i + 2 < args.length() => {
      let name = args[i + 1]
      let value = args[i + 2]
      match args[i] {
        "--dim" =>
          self.dimensions[name] = integer_option(
            args,
            i,
            self.dimensions.get(name),
            offset=2,
          )
        "--shape" if !self.shapes.contains(name) =>
          self.shapes[name] = parse_dims(value)
        "--values" if !self.constants.contains(name) =>
          self.constants[name] = parse_values(value)
        _ => raise @mtc.InvalidInput("duplicate option \{args[i]} for \{name}")
      }
      return i + 3
    }
    _ => i
  }
}

///|
fn Generation::loader(
  self : Generation,
  metadata : @mtc.TensorMetadata,
) -> @mtc.DataLoader raise @mtc.InputError {
  @mtc.data_loader(
    metadata,
    seed?=self.seed,
    iterations?=self.iterations,
    val_range?=self.val_range,
    ranges=self.ranges,
    dimensions=self.dimensions,
    shapes=self.shapes,
    constants=self.constants,
  )
}

///|
async fn generate_inputs(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(generate_usage)
    return 0
  }
  let mut path = None
  let mut destination = None
  let mut polygraphy = false
  let mut stream = false
  let generation = Generation::new()
  for i = 0; i < args.length(); i = i + 1 {
    let next = generation.consume(args, i)
    if next != i {
      continue next
    }
    match args[i] {
      "--polygraphy" => polygraphy = true
      "--stream" => stream = true
      "-o" | "--output" if destination is None && i + 1 < args.length() => {
        destination = Some(args[i + 1])
        continue i + 2
      }
      x if path is Some(_) || x.has_prefix("-") =>
        raise @mtc.InvalidInput("invalid data generate argument: \{x}")
      x => path = Some(x)
    }
  }
  guard path is Some(file) && destination is Some(output) else {
    raise @mtc.InvalidInput(generate_usage)
  }
  let loader = generation.loader(read_metadata(file))
  if stream {
    prepare_directory(output)
    for i in 0..<loader.length() {
      save_data(
        iteration_path(output, i),
        Outputs(loader.sample(i)),
        polygraphy,
      )
    }
  } else {
    save_data(output, loader.inputs(), polygraphy)
  }
  0
}

///|
async fn check_inputs(args : ArrayView[String]) -> Int32 {
  guard args.length() >= 2 else {
    raise @mtc.InvalidInput("expected data check METADATA INPUT...")
  }
  let metadata = read_metadata(args[0])
  let mut count = 0
  let reader = input_replay(args[1:], arrays=false)
  defer reader.close()
  while reader.more() {
    let sample = reader.next()
    let path = reader.files[reader.cursor - 1]
    @mtc.check_inputs(metadata, sample) catch {
      @mtc.InvalidInput(msg) => {
        reader.validate_tail()
        println(
          "FAIL input=\{count} file=\{@json.to_json(path).stringify()} \{msg}",
        )
        return 1
      }
    }
    count += 1
  }
  println("PASS inputs=\{count}")
  0
}
