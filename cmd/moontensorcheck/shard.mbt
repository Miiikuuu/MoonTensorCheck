// SPDX-License-Identifier: Apache-2.0

///|
let shard_usage =
  #|Usage: moontensorcheck template shard-hints MODEL.onnx -o HINTS.json [options]
  #|       moontensorcheck multi-device shard MODEL.onnx -o OUTPUT.onnx (--hint HINTS.json | --one-shot)
  #|  --parallelism CP|TP --nb-rank N --gpus N --groups ID... --root ID
  #|  --attention-pattern 0|1 --cp-type native|fused --is-causal
  #|  --i-idx N --o-idx N --k-idx N --v-idx N --i-rank N --o-rank N --kv-rank N
  #|  --no-suggest-io --reduce-op sum|prod|min|max|avg
  #|  --q-shuffle AXIS... --k-shuffle AXIS... --v-shuffle AXIS...
  #|  --external-data-dir DIR --save-external-data [BASENAME] --json
  #|  --no-save-all-tensors-to-one-file  Number external weights separately per rank
  #|  TP writes OUTPUT_tpN_rankI.onnx and per-rank .data files when needed.

///|
priv struct ShardArgs {
  source : String
  out : String
  hint : String?
  flags : Map[String, Bool]
  values : Map[String, String]
  lists : Map[String, Array[Int32]]
  ints : Map[String, Int32]
}

///|
fn parse_shard(
  args : ArrayView[String],
  template~ : Bool,
) -> ShardArgs raise @mtc.InputError {
  let mut source = None
  let flags = Map([])
  let values = Map([])
  let lists = Map([])
  let ints = Map([])
  let seen = Map([])
  for i = 0; i < args.length(); i = i + 1 {
    let arg = match args[i] {
      "--output" => "-o"
      "-s" => "--hint"
      other => other
    }
    guard !seen.contains(arg) else {
      raise @mtc.InvalidInput("duplicate shard option \{arg}")
    }
    seen[arg] = true
    match arg {
      "--json" | "--one-shot" | "--no-suggest-io" | "--is-causal" =>
        flags[arg] = true
      "-o" | "--hint" | "--parallelism" | "--reduce-op" | "--cp-type" => {
        guard i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() else {
          raise @mtc.InvalidInput("missing value for \{arg}")
        }
        values[arg] = args[i + 1]
        continue i + 2
      }
      "--groups" | "--q-shuffle" | "--k-shuffle" | "--v-shuffle" => {
        let end = list_end(args, i + 1)
        let items = []
        for s in args[i + 1:end] {
          items.push(
            @string.parse_int(s) catch {
              _ => raise @mtc.InvalidInput("invalid integer for \{arg}")
            },
          )
        }
        lists[arg] = items
        continue end
      }
      "--nb-rank"
      | "--root"
      | "--gpus"
      | "--i-idx"
      | "--o-idx"
      | "--k-idx"
      | "--v-idx"
      | "--i-rank"
      | "--o-rank"
      | "--kv-rank"
      | "--attention-pattern" => {
        guard i + 1 < args.length() else {
          raise @mtc.InvalidInput("missing value for \{arg}")
        }
        ints[arg] = @string.parse_int(args[i + 1]) catch {
          _ => raise @mtc.InvalidInput("invalid integer for \{arg}")
        }
        continue i + 2
      }
      path if source is None && !path.has_prefix("-") => source = Some(path)
      _ => raise @mtc.InvalidInput("unexpected shard argument \{arg}")
    }
  }
  guard source is Some(input) && values.get("-o") is Some(out) else {
    raise @mtc.InvalidInput(shard_usage)
  }
  let hint = values.get("--hint")
  let one = flags.contains("--one-shot")
  guard (if template {
    hint is None && !one && out.has_suffix(".json")
  } else {
    one == (hint is None)
  }) else {
    raise @mtc.InvalidInput(shard_usage)
  }
  if hint is Some(_) &&
    (
      values.length() != 2 ||
      !lists.is_empty() ||
      ints.keys().any(k => k != "--attention-pattern") ||
      flags.keys().any(k => k != "--json")
    ) {
    raise @mtc.InvalidInput("use --one-shot to supply new shard settings")
  }
  { source: input, out, hint, flags, values, lists, ints, }
}

///|
fn ShardArgs::hints(
  self : ShardArgs,
  model : @onnx.Model,
) -> @shard.Hints raise @mtc.InputError {
  let style = self.values.get("--cp-type").unwrap_or("native")
  guard style is ("native" | "fused") else {
    raise @mtc.InvalidInput("expected --cp-type native or fused")
  }
  guard style == "fused" ||
    (
      !self.flags.contains("--is-causal") &&
      !self.lists.keys().any(k => k.has_suffix("-shuffle"))
    ) else {
    raise @mtc.InvalidInput(
      "causal and shuffle options require --cp-type fused",
    )
  }
  @shard.suggest(
    model,
    parallelism?=self.values.get("--parallelism"),
    ranks?=self.ints.get("--nb-rank"),
    group_size?=self.ints.get("--gpus"),
    root?=self.ints.get("--root"),
    groups?=self.lists.get("--groups"),
    reduce_op?=self.values.get("--reduce-op"),
    pattern?=self.ints.get("--attention-pattern"),
    suggest_io=!self.flags.contains("--no-suggest-io"),
    i_idx?=self.ints.get("--i-idx"),
    o_idx?=self.ints.get("--o-idx"),
    k_idx?=self.ints.get("--k-idx"),
    v_idx?=self.ints.get("--v-idx"),
    i_rank?=self.ints.get("--i-rank"),
    o_rank?=self.ints.get("--o-rank"),
    kv_rank?=self.ints.get("--kv-rank"),
    fused=style == "fused",
    is_causal=self.flags.contains("--is-causal"),
    q_shuffle?=self.lists.get("--q-shuffle"),
    k_shuffle?=self.lists.get("--k-shuffle"),
    v_shuffle?=self.lists.get("--v-shuffle"),
  )
}

///|
async fn shard_command(args : ArrayView[String], template~ : Bool) -> Int32 {
  if args.is_empty() || args.contains("-h") || args.contains("--help") {
    println(shard_usage)
    return 0
  }
  let (files, rest) = graph_files(args, writable=!template)
  let options = parse_shard(rest, template~)
  let input = if template && files.directory is None {
    @onnx.parse(@fs.read_binary(options.source))
  } else {
    load_graph(options.source, directory?=files.directory)
  }
  let hints = if options.hint is Some(path) {
    @shard.parse(@fs.read_text(path))
  } else {
    options.hints(input)
  }
  let outputs = []
  if template {
    @fs.write_text(
      options.out,
      @json.to_json(hints).stringify(indent=2) + "\n",
      create_mode=CreateNew,
    )
    outputs.push(options.out)
  } else if hints.parallelism == "CP" {
    let result = @shard.context_shard(
      input,
      hints,
      pattern?=options.ints.get("--attention-pattern"),
    )
    files.save(options.out, result)
    outputs.push(options.out)
  } else {
    guard files.external is None || files.external == Some("") else {
      raise @mtc.InvalidInput(
        "TP assigns a separate external data filename to every rank",
      )
    }
    let plan = @shard.tensor_plan(input, hints)
    let sidecars = { ..files, external: Some(""), }
    let extension = @path.Path(options.out).extname()
    let base = options.out[:options.out.length() - extension.length()].to_owned()
    let created : Array[String] = []
    errdefer (for path in created {
      @fs.remove(path, allow_missing=true)
    })
    for i in 0..<plan.ranks {
      let path = "\{base}_tp\{plan.ranks}_rank\{i}.onnx"
      sidecars.save(path, plan.rank(i), created~)
      outputs.push(path)
    }
  }
  if options.flags.contains("--json") {
    let report : Json = {
      "outputs": @json.to_json(outputs),
      "hints": @json.to_json(hints),
    }
    println(report.stringify())
  } else {
    for path in outputs {
      println("saved \{path}")
    }
  }
  0
}
