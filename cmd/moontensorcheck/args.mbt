// SPDX-License-Identifier: Apache-2.0

///|
let usage =
  #|Usage: moontensorcheck REFERENCE ACTUAL [options]
  #|       moontensorcheck run MODEL.onnx... [--load-inputs PATH...] [--save-outputs PATH]
  #|  --providers EP...              ONNX Runtime provider priority (--execution-providers)
  #|  --graph-optimization-level N   ONNX Runtime graph optimization enum name
  #|       moontensorcheck run [MODEL.onnx] MODEL.om [--device N] [--ascend-raw-names]
  #|       moontensorcheck inspect runtime --ascend [--json]
  #|       moontensorcheck inspect board --ascend --npu-id N [--chip-id N] [--require-healthy] [--json]
  #|       moontensorcheck inspect model MODEL.om --atc [--soc-version SOC | --npu-id N [--chip-id N]] [--json]
  #|       moontensorcheck convert MODEL.onnx -o MODEL.om (--soc-version SOC | --npu-id N [--chip-id N])
  #|  --save-input-blob [DIR]  Save one raw .bin per input per iteration
  #|  --gen-script FILE.py | -  Generate a replayable run command without inference
  #|       moontensorcheck run --load-outputs REFERENCE CANDIDATE... [comparison options]
  #|       moontensorcheck run [MODEL.onnx] --pyt TRUSTED_MODEL.py [--pyt-device cpu|cuda]
  #|       moontensorcheck run [MODEL.onnx] --tf TRUSTED_MODEL.pb [--tf-outputs NAME=PORT...]
  #|       moontensorcheck plugin list|match|replace|autotune MODEL.onnx [--plugin-dir DIR] [--config FILE]
  #|       moontensorcheck debug repeat|reduce|build|precision ... --check PROGRAM [ARGS...]
  #|       moontensorcheck template shard-hints MODEL.onnx -o HINTS.json
  #|       moontensorcheck multi-device shard MODEL.onnx --hint HINTS.json -o OUTPUT.onnx
  #|       moontensorcheck template onnx-gs|trt-network|trt-config [MODEL.onnx] -o FILE.py
  #|       moontensorcheck inspect runtime [--cuda | --trt | --rtx] [--json]
  #|       moontensorcheck convert MODEL.onnx -o MODEL.rtx [--compute-capabilities 8.9]
  #|       moontensorcheck run MODEL.onnx --onnxrt --rtx
  #|       moontensorcheck inspect capability MODEL.onnx [--json]
  #|       moontensorcheck convert MODEL.onnx -o MODEL.engine [--convert-to trt]
  #|       moontensorcheck convert MODEL.onnx --convert-to onnx-like-trt-network -o VIEW.onnx
  #|       moontensorcheck run MODEL.engine | MODEL.onnx --onnxrt --trt
  #|       moontensorcheck inspect model MODEL.onnx [--graph] [--json]
  #|       moontensorcheck inspect sparsity MODEL.onnx [--require-sparse] [--json]
  #|       moontensorcheck convert INPUT OUTPUT [--name NAME] [--store]
  #|       moontensorcheck convert MODEL.onnx -o OUTPUT.onnx [--save-external-data FILE]
  #|  --no-save-all-tensors-to-one-file  Use numbered external weight files
  #|  --ignore-external-data        Inspect or edit ONNX structure without weight files
  #|  --fold-constants [--partitioning basic|recursive]  Sanitize constant branches
  #|       moontensorcheck data generate|metadata|check|adapt|import-onnx|export-onnx ... (see data --help)
  #|       moontensorcheck data convert|concat|join|merge|split FILE... -o OUTPUT [--polygraphy]
  #|       moontensorcheck inspect data FILE [--all] [--histogram] [--show-values] [--json]
  #|  Tensor files: .json, .npy, .npz or .pb (ONNX TensorProto). Unnamed arrays use "array".
  #|       moontensorcheck --runs FILE_OR_DIRECTORY... [--validate] [comparison options]
  #|       moontensorcheck surgeon extract|insert|sanitize MODEL.onnx -o OUTPUT.onnx
  #|       moontensorcheck surgeon prune|weight-strip|weight-reconstruct MODEL.onnx -o OUTPUT.onnx
  #|       moontensorcheck check lint MODEL.onnx [--static] [--output REPORT.json]
  #|       moontensorcheck check accuracy REPORT.json [comparison options]
  #|  --save-heatmaps DIR  Save per-output absolute and relative error maps as SVG
  #|  --save-error-metrics-plot DIR  Plot errors against reference magnitude
  #|  --save-accuracy-results FILE  Save a complete run comparison for Polygraphy
  #|  --per-sample   Restore per-sample verdicts when rechecking saved averages
  #|  --postprocess [NAME:]top-K[,axis=N]...  Apply Top-K before all run checks
  #|    --postprocess-func is an alias. Unspecified outputs keep their values.
  #|  --postprocess-func-script FILE.py[:FUNC]  Run trusted postprocess_outputs(row)
  #|  --compare-func-script FILE.py[:FUNC]      Run trusted compare_outputs(left, right)
  #|    Return named booleans or Polygraphy scores. Averaging requires thresholds_for.
  #|    With check accuracy, use thresholds_for(name) on saved scores only.
  #|    Scripts override the corresponding built-in functions in run and --runs.
  #|  --compare NAME...  Apply all criteria to each pair (--compare-func is an alias)
  #|    Add --validate to require finite outputs from every runner in the same pass
  #|    simple, indices, l2, cosine_similarity, psnr, snr, perceptual_metrics
  #|    distance_metrics = l2 + cosine_similarity, quality_metrics = psnr + snr
  #|  --l2-threshold N [NAME:N ...]  Default and/or per-output bounds for --compare
  #|    Also --cosine-similarity-threshold, --psnr-threshold, --snr-threshold,
  #|    --lpips-threshold. L2, PSNR, SNR and LPIPS also accept -tolerance.
  #|    Put paths before variable-length options.
  #|  --pair I J       Compare runners I and J (zero-based, repeatable, default adjacent)
  #|  --fail-fast      Stop after the first failed pair or validation in a run
  #|  --check-average  Check mean scores across all iterations of a run
  #|       moontensorcheck --top-k K FILE [--axis N]
  #|       moontensorcheck --validate FILE [--check-inf] [--no-check-nan] [--json]
  #|  --check-inf   Require finite values, including rejection of NaN
  #|  --no-check-nan  Disable the default NaN check (does not affect --check-inf)
  #|  --metric MODE  l2, cosine, psnr, snr or lpips (exclusive with error statistics)
  #|  --lpips-model FILE  Local LPIPS AlexNet ONNX model (or MTC_LPIPS_MODEL)
  #|  --threshold N  Maximum L2 or LPIPS, or minimum cosine, PSNR or SNR
  #|  --threshold-for NAME N   Override the metric threshold for one output
  #|  --top-k K       Output stable top K indices or compare them on two files
  #|  --axis N        Top-K axis (default -1)
  #|  --indices       Compare precomputed index tensors along the final axis
  #|  For tolerances and error statistics use [DEFAULT] [NAME:VALUE ...]
  #|  --index-tolerance N  Allow displacement by N ranks (default 0)
  #|  --index-tolerance-for NAME N   Set the allowed displacement for one output
  #|  --check-error-stat MODE   elemwise (default), max, mean, median or quantile
  #|  --check-error-stat-for NAME MODE   Override the mode for one reference output
  #|  --error-quantile Q        Default for quantile outputs in [0, 1] (default 0.99)
  #|  --error-quantile-for NAME Q   Override Q for one output in quantile mode
  #|  --atol-for NAME N   Override absolute tolerance for one reference output
  #|  --rtol-for NAME N   Override relative tolerance for one reference output
  #|  --atol, --abs-tol N  Absolute tolerance (default 1e-5)
  #|  --rtol, --rel-tol N  Relative tolerance (default 1e-5)
  #|  --equal-inf, --infinities-compare-equal   Accept infinities with the same sign
  #|  --match-output REF ACTUAL     Pair these names explicitly, repeatable
  #|  --match-outputs polygraphy    Try substrings and output order after exact names
  #|  --no-shape-check              Align equal-size tensors by transpose or reshape
  #|  --json        Write the full report as JSON
  #|  -h, --help    Show this message
  #|Exit codes: 0 pass, 1 comparison or validation failed, 2 invalid arguments or input.

///|
priv struct Options {
  plots : PlotCapture?
  reference : String
  matching : @mtc.Matching?
  runs : RunOptions?
  actual : String?
  criteria : Criteria
  metric : String?
  perceptual : @lpips.Scorer?
  ranking : Ranking?
  threshold : Double?
  threshold_by_name : Map[String, Double]
  check_error_stat : String?
  error_quantile : Double?
  check_error_stat_by_name : Map[String, String]
  error_quantile_by_name : Map[String, Double]
  check_nan : Bool
  check_inf : Bool
  atol_by_name : Map[String, Double]
  rtol_by_name : Map[String, Double]
  atol : Double?
  rtol : Double?
  equal_inf : Bool
  json : Bool
}

///|
/// Parse user arguments without the executable name. None requests help.
fn parse_args(
  args : ArrayView[String],
  recheck~ : Bool = false,
) -> Options? raise @mtc.InputError {
  let paths = []
  let mut runs = recheck
  let mut save_accuracy = None
  let plot_paths = Map([])
  let mut fail_fast = false
  let mut check_average = None
  let pairs = []
  let builtin = BuiltinOptions::new()
  let scripts = OutputScripts::new()
  let mut postprocess = None
  let mut validate = false
  let mut check_inf = false
  let mut check_nan = true
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    let arg = args[i]
    let next = comparison_group_end(args, i)
    if is_postprocess(arg) {
      let config = postprocess.unwrap_or(Postprocess::new())
      for value in args[i + 1:next] {
        config.add(value)
      }
      postprocess = Some(config)
      continue next
    }
    match arg {
      "--help" | "-h" => return None
      "--runs" if !recheck => runs = true
      "--postprocess-func-script" => {
        scripts.postprocess = Some(
          script_option(
            args,
            i,
            scripts.postprocess is Some(_),
            "postprocess_outputs",
          ),
        )
        continue i + 2
      }
      "--compare-func-script" => {
        scripts.compare = Some(
          script_option(args, i, scripts.compare is Some(_), "compare_outputs"),
        )
        continue i + 2
      }
      "--save-heatmaps" | "--save-error-metrics-plot" => {
        guard i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 1].is_blank() &&
          !plot_paths.contains(arg) else {
          raise @mtc.InvalidInput("\{arg} expects one directory")
        }
        plot_paths[arg] = args[i + 1]
        continue i + 2
      }
      "--save-accuracy-results" => {
        guard save_accuracy is None &&
          i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") else {
          raise @mtc.InvalidInput(
            "--save-accuracy-results expects one new file",
          )
        }
        save_accuracy = Some(args[i + 1])
        continue i + 2
      }
      "--fail-fast" => fail_fast = true
      "--check-average" | "--per-sample" => {
        guard check_average is None && (arg == "--check-average" || recheck) else {
          raise @mtc.InvalidInput(
            "choose one aggregation mode for check accuracy",
          )
        }
        check_average = Some(arg == "--check-average")
      }
      "--pair" => {
        let first = integer_option(args, i, None)
        let second = integer_option(args, i, None, offset=2)
        pairs.push((first, second))
        continue i + 3
      }
      "--validate" => validate = true
      "--check-inf" => check_inf = true
      "--no-check-nan" => check_nan = false
      "--json" => json = true
      _ if arg.has_prefix("-") => continue builtin.consume(args, i, next)
      _ => paths.push(arg)
    }
  }
  if scripts.postprocess is Some(_) || scripts.compare is Some(_) {
    guard runs && !(recheck && scripts.postprocess is Some(_)) else {
      raise @mtc.InvalidInput(
        "output scripts require --runs or run, except comparison thresholds in check accuracy",
      )
    }
  }
  if scripts.postprocess is Some(_) && postprocess is Some(_) {
    scripts.warnings.push("--postprocess-func-script overrides --postprocess")
    postprocess = None
  }
  if scripts.compare is Some(_) {
    guard plot_paths.is_empty() else {
      raise @mtc.InvalidInput("--compare-func-script cannot supply error plots")
    }
    scripts.check_average = !recheck && check_average == Some(true)
    guard !(scripts.check_average && fail_fast) else {
      raise @mtc.InvalidInput("--check-average cannot be used with --fail-fast")
    }
    if builtin.selected {
      scripts.warnings.push(
        "--compare-func-script overrides built-in criteria, tolerances and matching options",
      )
    }
  }
  let {
    criteria,
    limits,
    equal_inf,
    indices,
    top_k,
    axis,
    metric,
    lpips_model,
    aliases,
    check_shapes,
    name_matching,
    ..
  } = if scripts.compare is Some(_) && builtin.selected {
    BuiltinOptions::new()
  } else {
    builtin
  }
  let atol = limits.atol.fallback
  let atol_by_name = limits.atol.named
  let rtol = limits.rtol.fallback
  let rtol_by_name = limits.rtol.named
  let threshold = limits.threshold.fallback
  let threshold_by_name = limits.threshold.named
  let stat = limits.stat.fallback
  let check_error_stat_by_name = limits.stat.named
  let error_quantile = limits.quantile.fallback
  let error_quantile_by_name = limits.quantile.named
  let index_tolerance = limits.index.fallback
  let index_tolerance_by_name = limits.index.named
  let no_bounds = !equal_inf &&
    limits.stat.is_empty() &&
    limits.quantile.is_empty() &&
    limits.atol.is_empty() &&
    limits.rtol.is_empty()
  let no_thresholds = limits.threshold.is_empty()
  // Preserve the standalone validation report and its NaN-only default.
  // Explicit criteria opt into Polygraphy's combined finite-value check.
  let validation_only = validate &&
    criteria.names.is_empty() &&
    scripts.compare is None
  let matching = if check_shapes && aliases.is_empty() && name_matching is None {
    None
  } else {
    guard !validation_only && !recheck && (runs || paths.length() == 2) else {
      raise @mtc.InvalidInput("output matching requires a tensor comparison")
    }
    let names : @mtc.NameMatching = if !aliases.is_empty() {
      guard name_matching is None else {
        raise @mtc.InvalidInput(
          "choose either --match-output or --match-outputs",
        )
      }
      Explicit(aliases)
    } else if name_matching == Some("polygraphy") {
      Polygraphy
    } else {
      Exact
    }
    Some(@mtc.matching(names~, check_shapes~))
  }
  if save_accuracy is Some(_) && (!runs || validation_only || fail_fast) {
    raise @mtc.InvalidInput(
      "--save-accuracy-results requires a complete run comparison",
    )
  }
  if recheck &&
    (
      paths.length() != 1 ||
      validate ||
      fail_fast ||
      !pairs.is_empty() ||
      equal_inf ||
      !limits.quantile.is_empty() ||
      indices ||
      top_k is Some(_)
    ) {
    raise @mtc.InvalidInput(
      "check accuracy expects one file and only saved-score options",
    )
  }
  if postprocess is Some(_) {
    guard runs && !recheck else {
      raise @mtc.InvalidInput(
        "--postprocess requires raw outputs from --runs or run",
      )
    }
    guard top_k is None else {
      raise @mtc.InvalidInput(
        "choose --postprocess or --top-k to avoid ranking twice",
      )
    }
  }
  let run_options = if runs {
    guard !paths.is_empty() else {
      raise @mtc.InvalidInput("--runs expects a file or iteration directory")
    }
    if validation_only && (!pairs.is_empty() || check_average is Some(_)) {
      raise @mtc.InvalidInput("--pair and --check-average require a comparison")
    }
    Some(RunOptions::{
      sources: paths,
      postprocess,
      scripts,
      recheck,
      save_accuracy,
      checks: if validation_only {
        ValidateOnly
      } else if validate {
        ValidateAndCompare
      } else {
        CompareOnly
      },
      pairs,
      fail_fast,
      check_average,
    })
  } else {
    guard !fail_fast && check_average is None && pairs.is_empty() else {
      raise @mtc.InvalidInput(
        "--fail-fast, --check-average and --pair require --runs",
      )
    }
    None
  }
  let ranking = ranking_options(
    indices || (criteria.names.contains("indices") && top_k is None),
    top_k,
    axis,
    index_tolerance,
    index_tolerance_by_name,
  )
  criteria.check(
    comparing=runs && !validation_only,
    recheck~,
    has_metric=metric is Some(_) || !no_thresholds,
    has_simple=!no_bounds,
    has_ranking=ranking is Some(_),
    average=check_average == Some(true),
    fail_fast~,
    stat~,
    stat_by_name=check_error_stat_by_name,
  )
  if criteria.names.is_empty() &&
    ranking is Some(_) &&
    (validate || !no_bounds || metric is Some(_) || !no_thresholds) {
    raise @mtc.InvalidInput(
      "ranking cannot be combined with other comparison or validation modes",
    )
  }
  if validation_only {
    guard (runs || paths.length() == 1) &&
      no_bounds &&
      metric is None &&
      no_thresholds else {
      raise @mtc.InvalidInput(
        "use --validate alone for values or add --compare NAME for joint run checks",
      )
    }
  } else {
    if metric is Some(_) && !no_bounds {
      raise @mtc.InvalidInput(
        "--metric cannot be combined with error statistics or tolerances",
      )
    }
    if !recheck && metric is None && !no_thresholds {
      raise @mtc.InvalidInput("metric thresholds require --metric")
    }
    guard validate || (!check_inf && check_nan) else {
      raise @mtc.InvalidInput("validation flags require --validate")
    }
    if !runs && top_k is Some(_) && paths.length() == 1 {
      guard limits.index.is_empty() else {
        raise @mtc.InvalidInput("index tolerances require two inputs")
      }
    } else if !runs {
      guard paths.length() == 2 else { raise @mtc.InvalidInput(usage) }
    }
  }
  let plots = PlotCapture::new(
    plot_paths,
    pairs,
    simple=!recheck &&
      !validation_only &&
      (
        criteria.names.contains("simple") ||
        (criteria.names.is_empty() && ranking is None && metric is None)
      ),
  )
  let use_lpips = metric is Some("lpips") ||
    criteria.names.contains("perceptual_metrics")
  let perceptual = if use_lpips && !recheck {
    let path = match lpips_model {
      Some(_) => lpips_model
      None => @env.get_env_var("MTC_LPIPS_MODEL")
    }
    guard path is Some(file) && !file.is_blank() else {
      raise @mtc.InvalidInput(
        "LPIPS requires --lpips-model FILE or MTC_LPIPS_MODEL",
      )
    }
    Some(@lpips.Scorer::new(File(file)))
  } else {
    guard lpips_model is None else {
      raise @mtc.InvalidInput(
        "--lpips-model requires tensor inputs and --metric lpips or --compare perceptual_metrics",
      )
    }
    None
  }
  Some({
    criteria,
    plots,
    perceptual,
    reference: paths[0],
    matching,
    runs: run_options,
    actual: paths.get(1),
    metric,
    ranking,
    threshold,
    threshold_by_name,
    check_error_stat: stat,
    error_quantile,
    check_error_stat_by_name,
    error_quantile_by_name,
    check_nan,
    check_inf,
    atol_by_name,
    rtol_by_name,
    atol,
    rtol,
    equal_inf,
    json,
  })
}
