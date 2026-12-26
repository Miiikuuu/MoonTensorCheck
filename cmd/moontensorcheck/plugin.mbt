// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's plugin list, match and replace subcommands.
// Declarative pattern.json files run without Python or custom libraries.

///|
let plugin_usage =
  #|Usage: moontensorcheck plugin list MODEL.onnx --plugin-dir DIR
  #|       moontensorcheck plugin match MODEL.onnx --plugin-dir DIR [-o config.yaml]
  #|       moontensorcheck plugin replace MODEL.onnx [--config FILE] [-o replaced.onnx]
  #|       moontensorcheck plugin autotune MODEL.onnx (--plugin-dir DIR | --load-config-yaml FILE)
  #|  --trt (default) | --onnxrt     --plugin-libraries FILE...    -o OUTPUT.onnx
  #|  --python-plugins FILE.py... --allow-python   Register trusted TensorRT plugins
  #|  --autotune-mode greedy|exhaustive --max-combinations N --threshold FRACTION
  #|  --skip-autotuning --save-config-yaml [FILE] --report FILE --json
  #|  --timing-cache FILE | --no-timing-cache  --warm-up N --repeats N --atol V --rtol V
  #|  --load-inputs FILE or generation options, e.g. --input-shapes 'x:[1,32]'
  #|  --include NAME... | --exclude NAME...  Filter plugins by directory name
  #|  --allow-python   Allow trusted pattern.py scripts and explicitly named plugins
  #|  --verify         Check the replaced graph with ONNX Runtime before saving
  #|  --json           Print the match counts and output path as JSON
  #|  --external-data-dir DIR  --save-external-data [BASENAME]
  #|  --no-save-all-tensors-to-one-file  Write each external weight to its own file

///|
priv struct PluginOptions {
  source : String
  directory : String?
  included : Array[String]
  exclude : Array[String]
  config : String?
  output : String?
  python : Bool
  verify : Bool
  json : Bool
}

///|
fn PluginOptions::accept(self : PluginOptions, name : String) -> Bool {
  (self.included.is_empty() || self.included.contains(name)) &&
  !self.exclude.contains(name)
}

///|
fn parse_plugin(
  action : String,
  args : ArrayView[String],
) -> PluginOptions raise @mtc.InputError {
  let mut input = None
  let values = Map([])
  let lists = Map([])
  let seen = Map([])
  for i = 0; i < args.length(); i = i + 1 {
    let arg = if args[i] == "--output" { "-o" } else { args[i] }
    guard !seen.contains(arg) else {
      raise @mtc.InvalidInput("duplicate plugin option: \{arg}")
    }
    seen[arg] = true
    match arg {
      "--allow-python" | "--verify" | "--json" => ()
      "--plugin-dir" | "--config" | "-o" => {
        guard i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() else {
          raise @mtc.InvalidInput("missing value for \{arg}")
        }
        values[arg] = args[i + 1]
        continue i + 2
      }
      "--include" | "--exclude" => {
        let end = list_end(args, i + 1)
        guard end > i + 1 && lists.is_empty() else {
          raise @mtc.InvalidInput(
            "provide --include or --exclude with plugin names",
          )
        }
        lists[arg] = args[i + 1:end].to_owned()
        continue end
      }
      path if !path.has_prefix("-") && input is None => input = Some(path)
      _ => raise @mtc.InvalidInput("unexpected plugin argument: \{arg}")
    }
  }
  let directory = values.get("--plugin-dir")
  let config = values.get("--config")
  let output = values.get("-o")
  let python = seen.contains("--allow-python")
  let verify = seen.contains("--verify")
  guard input is Some(source) &&
    (
      directory is Some(_) ||
      (
        !python &&
        (action == "replace" || (action == "autotune" && config is Some(_)))
      )
    ) &&
    (
      action == "replace" ||
      (!verify && (config is None || action == "autotune"))
    ) &&
    (action != "list" || output is None) else {
    raise @mtc.InvalidInput(plugin_usage)
  }
  {
    source,
    directory,
    config,
    output,
    python,
    verify,
    json: seen.contains("--json"),
    included: lists.get("--include").unwrap_or([]),
    exclude: lists.get("--exclude").unwrap_or([]),
  }
}

///|
priv struct Catalog {
  patterns : Array[@plugin.Pattern]
  scripts : Map[String, String]
}

///|
async fn PluginOptions::catalog(
  self : PluginOptions,
  selected? : Array[String],
) -> Catalog {
  let scripts = Map([])
  let patterns = []
  guard self.directory is Some(path) else { return { scripts, patterns, } }
  let root = @path.Path(@fs.realpath(path))
  let entries = @fs.readdir(path, include_hidden=false)
  entries.sort_by(compare_paths)
  let found = Map([])
  for name in entries {
    if !self.accept(name) || (selected is Some(names) && !names.contains(name)) {
      continue
    }
    let dir = root / @path.Path(name)
    if @fs.kind(dir.to_string(), follow_symlink=false) != Directory {
      continue
    }
    let native = (dir / @path.Path("pattern.json")).to_string()
    let python = (dir / @path.Path("pattern.py")).to_string()
    if @fs.exists(native) && @fs.kind(native, follow_symlink=false) == Regular {
      if selected is None {
        let rule = @plugin.pattern(@fs.read_text(native))
        guard rule.name() == name else {
          raise @mtc.InvalidInput(
            "\{native}: plugin name must match its directory",
          )
        }
        patterns.push(rule)
      }
    } else if @fs.exists(python) &&
      @fs.kind(python, follow_symlink=false) == Regular {
      guard self.python else {
        raise @mtc.InvalidInput(
          "\{python}: use --allow-python only for trusted plugin scripts",
        )
      }
      scripts[name] = python
    } else {
      continue
    }
    found[name] = true
  }
  if selected is None {
    for name in self.included {
      guard found.contains(name) else {
        raise @mtc.InvalidInput("missing selected plugin: \{name}")
      }
    }
  }
  { scripts, patterns, }
}

///|
async fn Catalog::matches(
  self : Catalog,
  source : @onnx.Model,
) -> Array[@plugin.Replacement] {
  let plugins = @plugin.find(source, self.patterns)
  plugins.append(python_patterns(source, self.scripts))
  plugins.sort_by((a, b) => compare_paths(a.name, b.name))
  plugins
}

///|
fn PluginOptions::relative(self : PluginOptions, name : String) -> String {
  (@path.Path(self.source).dirname() / @path.Path(name)).to_string()
}

///|
async fn plugin_command(args : ArrayView[String]) -> Int32 {
  if args.is_empty() || args.contains("--help") || args.contains("-h") {
    println(plugin_usage)
    return 0
  }
  let action = args[0]
  if action == "autotune" {
    return tune_plugins(args[1:])
  }
  guard action is ("list" | "match" | "replace") else {
    raise @mtc.InvalidInput(plugin_usage)
  }
  let (files, rest) = graph_files(args[1:], writable=action == "replace")
  let options = parse_plugin(action, rest)
  let source = load_graph(options.source, directory?=files.directory)
  let mut output = None
  let plugins = if action == "replace" {
    let path = options.config.unwrap_or_else(() => {
      options.relative("config.yaml")
    })
    let config = read_plugin_config(path).filter(p => options.accept(p.name))
    let catalog = options.catalog(selected=config.map(p => p.name))
    let graph = apply_plugins(source, config, catalog.scripts)
    let target = options.output.unwrap_or_else(() => {
      options.relative("replaced.onnx")
    })
    if options.verify {
      ignore(
        @onnxrt.inspect(
          Memory(graph.serialize()),
          settings=@onnxrt.options(threads=1),
        ),
      )
    }
    files.save(target, graph, verify=options.verify)
    output = Some(target)
    config
  } else {
    let catalog = options.catalog()
    let items = catalog.matches(source)
    if action == "match" {
      let path = options.output.unwrap_or_else(() => {
        options.relative("config.yaml")
      })
      let data = @plugin.encode_config(
        items,
        json=path.to_lower().has_suffix(".json"),
      )
      @fs.write_text(path, data, create_mode=CreateNew)
      output = Some(path)
    }
    items
  }
  let counts = Map([])
  for p in plugins {
    counts[p.name] = p.instances.length()
  }
  if options.json {
    let report : Json = {
      "matches": @json.to_json(counts),
      "output": if output is Some(p) {
        @json.to_json(p)
      } else {
        Json::null()
      },
    }
    println(report.stringify())
  } else {
    if plugins.is_empty() {
      println("No plugins selected")
    }
    for p in plugins {
      println("\{p.name}: \{p.instances.length()}")
    }
    if output is Some(path) {
      println("saved \{path}")
    }
  }
  0
}
