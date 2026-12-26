// SPDX-License-Identifier: Apache-2.0

///|
let usage =
  #|Usage: moontensorcheck REFERENCE ACTUAL [options]
  #|       moontensorcheck run MODEL.onnx... [--load-inputs PATH...] [--save-outputs PATH]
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
  #|       moontensorcheck data generate|metadata|check|adapt ... (see data --help)
  #|       moontensorcheck data convert|concat|join|merge|split FILE... -o OUTPUT [--polygraphy]
  #|       moontensorcheck inspect data FILE [--all] [--histogram] [--show-values] [--json]
  #|  Tensor files: .json, .npy or .npz. Standalone arrays use the name "array".
  #|       moontensorcheck --runs FILE_OR_DIRECTORY... [--validate] [comparison options]
  #|       moontensorcheck surgeon extract|insert|sanitize MODEL.onnx -o OUTPUT.onnx
  #|       moontensorcheck surgeon prune|weight-strip|weight-reconstruct MODEL.onnx -o OUTPUT.onnx
  #|       moontensorcheck check lint MODEL.onnx [--static] [--output REPORT.json]
  #|       moontensorcheck check accuracy REPORT.json [comparison options]
  #|  --save-accuracy-results FILE  Save a complete run comparison for Polygraphy
  #|  --per-sample   Restore per-sample verdicts when rechecking saved averages
  #|  --postprocess [NAME:]top-K[,axis=N]...  Apply Top-K before all run checks
  #|    --postprocess-func is an alias. Unspecified outputs keep their values.
  #|  --compare NAME...  Apply all criteria to each pair (--compare-func is an alias)
  #|    Add --validate to require finite outputs from every runner in the same pass
  #|    simple, indices, l2, cosine_similarity, psnr, snr, perceptual_metrics
  #|    distance_metrics = l2 + cosine_similarity, quality_metrics = psnr + snr
  #|  --l2-threshold N [NAME:N ...]  Default and/or per-output bounds for --compare
  #|    Also --cosine-similarity-threshold, --psnr-threshold, --snr-threshold,
  #|    --lpips-threshold. Put paths before these variable-length options.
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
  #|  --index-tolerance N  Allow displacement by N ranks (default 0)
  #|  --index-tolerance-for NAME N   Set the allowed displacement for one output
  #|  --check-error-stat MODE   elemwise (default), max, mean, median or quantile
  #|  --check-error-stat-for NAME MODE   Override the mode for one reference output
  #|  --error-quantile Q        Default for quantile outputs in [0, 1] (default 0.99)
  #|  --error-quantile-for NAME Q   Override Q for one output in quantile mode
  #|  --atol-for NAME N   Override absolute tolerance for one reference output
  #|  --rtol-for NAME N   Override relative tolerance for one reference output
  #|  --atol N      Absolute tolerance (default 1e-5)
  #|  --rtol N      Relative tolerance (default 1e-5)
  #|  --equal-inf   Accept infinities with the same sign
  #|  --match-output REF ACTUAL     Pair these names explicitly, repeatable
  #|  --match-outputs polygraphy    Try substrings and output order after exact names
  #|  --no-shape-check              Align equal-size tensors by transpose or reshape
  #|  --json        Write the full report as JSON
  #|  -h, --help    Show this message
  #|Exit codes: 0 pass, 1 comparison or validation failed, 2 invalid arguments or input.

///|
priv struct Options {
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
  let mut fail_fast = false
  let mut check_average = None
  let pairs = []
  let mut indices = false
  let mut top_k = None
  let mut axis = None
  let mut index_tolerance = None
  let index_tolerance_by_name = Map([])
  let criteria = Criteria::new()
  let mut postprocess = None
  let mut metric = None
  let mut lpips_model = None
  let mut threshold = None
  let threshold_by_name = Map([])
  let mut stat = None
  let mut error_quantile = None
  let check_error_stat_by_name = Map([])
  let error_quantile_by_name = Map([])
  let mut validate = false
  let mut check_inf = false
  let mut check_nan = true
  let atol_by_name = Map([])
  let rtol_by_name = Map([])
  let mut atol = None
  let mut rtol = None
  let mut equal_inf = false
  let aliases = Map([])
  let mut name_matching = None
  let mut check_shapes = true
  let mut json = false
  for i = 0; i < args.length(); i = i + 1 {
    let arg = args[i]
    let next = comparison_group_end(args, i)
    if next != i {
      let values = args[i + 1:next]
      if is_postprocess(arg) {
        let config = postprocess.unwrap_or(Postprocess::new())
        for value in values {
          config.add(value)
        }
        postprocess = Some(config)
      } else {
        criteria.consume(arg, values)
      }
      continue next
    }
    match arg {
      "--help" | "-h" => return None
      "--runs" if !recheck => runs = true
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
      "--indices" => indices = true
      "--top-k" => {
        top_k = Some(integer_option(args, i, top_k))
        continue i + 2
      }
      "--axis" => {
        axis = Some(integer_option(args, i, axis))
        continue i + 2
      }
      "--index-tolerance" => {
        index_tolerance = Some(integer_option(args, i, index_tolerance))
        continue i + 2
      }
      "--index-tolerance-for" => {
        guard i + 2 < args.length() else {
          raise @mtc.InvalidInput("\{arg} needs NAME N")
        }
        let name = args[i + 1]
        index_tolerance_by_name[name] = integer_option(
          args,
          i,
          index_tolerance_by_name.get(name),
          offset=2,
        )
        continue i + 3
      }
      "--lpips-model" => {
        guard lpips_model is None &&
          i + 1 < args.length() &&
          !args[i + 1].has_prefix("-") else {
          raise @mtc.InvalidInput("expected one --lpips-model FILE")
        }
        lpips_model = Some(args[i + 1])
        continue i + 2
      }
      "--metric" => {
        guard metric is None && i + 1 < args.length() else {
          raise @mtc.InvalidInput("expected one --metric MODE")
        }
        metric = Some(args[i + 1])
        continue i + 2
      }
      "--threshold" => {
        guard threshold is None else {
          raise @mtc.InvalidInput("duplicate --threshold")
        }
        threshold = Some(parse_bound(args, i + 1, arg))
        continue i + 2
      }
      "--check-error-stat" => {
        guard stat is None && i + 1 < args.length() else {
          raise @mtc.InvalidInput("expected one --check-error-stat MODE")
        }
        stat = Some(args[i + 1])
        continue i + 2
      }
      "--error-quantile" => {
        guard error_quantile is None else {
          raise @mtc.InvalidInput("duplicate --error-quantile")
        }
        error_quantile = Some(parse_bound(args, i + 1, arg))
        continue i + 2
      }
      "--validate" => validate = true
      "--check-inf" => check_inf = true
      "--no-check-nan" => check_nan = false
      "--atol" | "--rtol" => {
        let value = parse_bound(args, i + 1, arg)
        if arg == "--atol" {
          atol = Some(value)
        } else {
          rtol = Some(value)
        }
        continue i + 2
      }
      "--check-error-stat-for" => {
        guard i + 2 < args.length() else {
          raise @mtc.InvalidInput("\{arg} needs NAME MODE")
        }
        let name = args[i + 1]
        guard !check_error_stat_by_name.contains(name) else {
          raise @mtc.InvalidInput("duplicate \{arg} for \{name}")
        }
        check_error_stat_by_name[name] = args[i + 2]
        continue i + 3
      }
      "--atol-for"
      | "--rtol-for"
      | "--error-quantile-for"
      | "--threshold-for" => {
        guard i + 2 < args.length() else {
          raise @mtc.InvalidInput("\{arg} needs NAME N")
        }
        let name = args[i + 1]
        let bounds = match arg {
          "--atol-for" => atol_by_name
          "--rtol-for" => rtol_by_name
          "--threshold-for" => threshold_by_name
          _ => error_quantile_by_name
        }
        guard !bounds.contains(name) else {
          raise @mtc.InvalidInput("duplicate \{arg} for \{name}")
        }
        bounds[name] = parse_bound(args, i + 2, arg)
        continue i + 3
      }
      "--equal-inf" => equal_inf = true
      "--match-output" => {
        guard i + 2 < args.length() &&
          !args[i + 1].has_prefix("-") &&
          !args[i + 2].has_prefix("-") &&
          !args[i + 1].is_blank() &&
          !args[i + 2].is_blank() &&
          !aliases.contains(args[i + 1]) else {
          raise @mtc.InvalidInput(
            "--match-output expects a unique reference and an actual name",
          )
        }
        aliases[args[i + 1]] = args[i + 2]
        continue i + 3
      }
      "--match-outputs" => {
        guard name_matching is None &&
          i + 1 < args.length() &&
          args[i + 1] is ("exact" | "polygraphy") else {
          raise @mtc.InvalidInput("--match-outputs expects exact or polygraphy")
        }
        name_matching = Some(args[i + 1])
        continue i + 2
      }
      "--no-shape-check" => check_shapes = false
      "--json" => json = true
      _ if arg.has_prefix("-") =>
        raise @mtc.InvalidInput("unknown option: \{arg}")
      _ => paths.push(arg)
    }
  }
  let no_bounds = stat is None &&
    error_quantile is None &&
    check_error_stat_by_name.is_empty() &&
    error_quantile_by_name.is_empty() &&
    atol is None &&
    rtol is None &&
    !equal_inf &&
    atol_by_name.is_empty() &&
    rtol_by_name.is_empty()
  let no_thresholds = threshold is None && threshold_by_name.is_empty()
  // Preserve the standalone validation report and its NaN-only default.
  // Explicit criteria opt into Polygraphy's combined finite-value check.
  let validation_only = validate && criteria.names.is_empty()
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
      error_quantile is Some(_) ||
      !error_quantile_by_name.is_empty() ||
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
      guard index_tolerance is None && index_tolerance_by_name.is_empty() else {
        raise @mtc.InvalidInput("index tolerances require two inputs")
      }
    } else if !runs {
      guard paths.length() == 2 else { raise @mtc.InvalidInput(usage) }
    }
  }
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

///|
fn parse_bound(
  args : ArrayView[String],
  index : Int32,
  arg : String,
) -> Double raise @mtc.InputError {
  guard index < args.length() else {
    raise @mtc.InvalidInput("\{arg} needs a number")
  }
  let value = @string.parse_double(args[index]) catch {
    _ => raise @mtc.InvalidInput("invalid number for \{arg}: \{args[index]}")
  }
  guard value.is_finite() else {
    raise @mtc.InvalidInput("\{arg} must be finite")
  }
  guard value >= 0 || arg is ("--threshold" | "--threshold-for") else {
    raise @mtc.InvalidInput("\{arg} must be finite and non-negative")
  }
  value
}
