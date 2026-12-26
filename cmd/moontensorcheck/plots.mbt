// SPDX-License-Identifier: Apache-2.0

///|
// Comparison callbacks are synchronous. Keep views only until the current
// batch returns, then write one chart at a time before reading more input.
priv struct PlotCapture {
  destinations : Map[String, String]
  pairs : Array[(Int32, Int32)]
  pending : Array[Array[@mtc.ErrorView]]
  mut iteration : Int32
}

///|
fn PlotCapture::new(
  paths : Map[String, String],
  pairs : Array[(Int32, Int32)],
  simple~ : Bool,
) -> PlotCapture? raise @mtc.InputError {
  guard !paths.is_empty() else { return None }
  guard simple else {
    raise @mtc.InvalidInput(
      "error plots require simple comparison of raw tensors",
    )
  }
  Some({ destinations: paths, pairs, pending: [], iteration: 0, })
}

///|
fn PlotCapture::directories(self : PlotCapture) -> Array[String?] raise {
  let distinct = Map([])
  for _, path in self.destinations {
    distinct[@path.Path(path).resolve().to_string()] = Some(path)
  }
  distinct.values().collect()
}

///|
async fn PlotCapture::check_paths(
  self : PlotCapture,
  accuracy : String?,
) -> Unit {
  for _, path in self.destinations {
    if accuracy is Some(scores) &&
      @path.Path(scores).resolve().to_string() ==
      @path.Path(path).resolve().to_string() {
      raise @mtc.InvalidInput("score file and plot directory must differ")
    }
    if @fs.exists(path) && @fs.kind(path, follow_symlink=false) != Directory {
      raise @mtc.InvalidInput("expected a plot directory: \{path}")
    }
  }
}

///|
// Each call to the simple criterion occupies one pair slot. A structural
// mismatch can leave the slot empty, but must never shift subsequent pairs.
fn PlotCapture::begin(self : PlotCapture) -> (@mtc.ErrorView) -> Unit {
  let outputs = []
  self.pending.push(outputs)
  view => outputs.push(view)
}

///|
async fn save_svg(dir : @fs.Directory, name : String, svg : String) -> Unit {
  let file = dir.open(name, mode=WriteOnly, create_mode=CreateNew)
  defer file.close()
  errdefer dir.remove(name, allow_missing=true)
  file.write(@utf8.encode(svg))
}

///|
async fn PlotCapture::flush(
  self : PlotCapture,
  runs? : @mtc.RunResults,
  files~ : String = "Reference → actual",
) -> Unit {
  guard !self.pending.is_empty() else { return }
  defer self.pending.clear()
  // Multi-criterion streams evaluate every criterion once per selected
  // pair, in iteration order. Only fail-fast may truncate the last row.
  let pair_count = match runs {
    None => 1
    Some(batch) if self.pairs.is_empty() => batch.runners.length() - 1
    Some(_) => self.pairs.length()
  }
  for flag, path in self.destinations {
    if !@fs.exists(path) {
      @fs.mkdir(path, recursive=true, allow_existing=false)
    }
    guard @fs.kind(path, follow_symlink=false) == Directory else {
      raise @mtc.InvalidInput("expected a plot directory: \{path}")
    }
    let dir = @fs.opendir(path)
    defer dir.close()
    for i, outputs in self.pending {
      let iteration = self.iteration + i / pair_count
      let p = i % pair_count
      let (a, b) = if self.pairs.is_empty() {
        (p, p + 1)
      } else {
        self.pairs[p]
      }
      let context = match runs {
        None => files
        Some(batch) =>
          "Iteration \{iteration}    ·    [\{a}] \{batch.runners[a].name} → [\{b}] \{batch.runners[b].name}"
      }
      let row = iteration.to_string().pad_start(10, '0')
      for j, view in outputs {
        let output = j.to_string().pad_start(4, '0')
        // Only numeric indices enter the path. Names stay in escaped SVG text.
        let id = "\{row}-pair-\{a}-\{b}-output-\{output}"
        if flag == "--save-heatmaps" {
          save_svg(dir, "\{id}-heatmap.svg", @plot.heatmap(view, context~))
        } else {
          save_svg(dir, "\{id}-metrics.svg", @plot.metrics(view, context~))
        }
      }
    }
  }
  if runs is Some(batch) {
    self.iteration += batch.iteration_count()
  }
}
