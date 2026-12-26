# Multiple criteria on the same outputs

[English](#english) · [简体中文](#简体中文)

## English

### Compare once and change the thresholds

An inference engineer wants to bound both the FP16 error magnitude and the change in output direction. The [sample](../examples/runs/three.json) contains three iterations. Compare runner 0 (`reference`) with runner 1 (`fp16`) and check the largest absolute error, L2 distance and cosine similarity. Run from the project root with a fresh `scores.json` path.

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --compare simple distance_metrics --check-error-stat max --atol 0.3 --rtol 0 --l2-threshold 0 scores:0.3 --cosine-similarity-threshold 0.999 --save-accuracy-results scores.json --json
moon run cmd/moontensorcheck -- check accuracy scores.json --compare simple distance_metrics --atol 0.1 --l2-threshold 0 scores:0.1 --check-average --json
moon run cmd/moontensorcheck -- inspect data scores.json --all --json
```

1. All three criteria pass in every iteration. In iteration 1 the second value of `scores` changes from 4 to 4.25. Both the maximum absolute error and L2 distance are 0.25. The `label` tensor remains identical.
2. The second command reuses the saved measurements. Each error now exceeds 0.1 in one iteration, but its three-iteration mean is 0.25 / 3 ≈ 0.0833. The two error reports each show `matched=2`, `total=3` and an average verdict of `passed=true`. Cosine similarity keeps its original lower bound of 0.999. Replace `--check-average` with `--per-sample` to fail the build on the outlier (exit 1).
3. Inspection shows every sample using the **original** bounds. Rechecking leaves the file intact. To keep new bounds, pass another unused path to `--save-accuracy-results` when rechecking.

### Choose criteria

Use `--compare` or `--compare-func` with `--runs`, a multi-runner [live comparison](../README.md#model-tools) or `check accuracy`. List paths first. Each option consumes values until the next flag. Groups expand in order and the first occurrence of each name wins.

| Name | Checks | Options |
| --- | --- | --- |
| `simple` | Elementwise or aggregate error | `--atol`, `--rtol`, `--check-error-stat` and their per-output forms |
| `indices` | Precomputed indices or Top-K from original values | `--top-k`, `--axis`, `--index-tolerance` |
| `distance_metrics` | `l2` then `cosine_similarity` | `--l2-threshold`, `--cosine-similarity-threshold` |
| `quality_metrics` | `psnr` then `snr` | `--psnr-threshold`, `--snr-threshold` |
| `perceptual_metrics` | [LPIPS](PERCEPTUAL.md#english) on image tensors | `--lpips-threshold` and a local model for new scores |

- Individual names such as `--compare l2 snr` also work. Each scalar threshold option takes a default, output overrides or both. The last colon separates the output and the number, so `--l2-threshold 0 logits:0:0.2` sets a maximum of 0.2 for `logits:0`. L2 and LPIPS use upper bounds. Other scalar metrics use lower bounds.
- All criteria see the same outputs. Top-K belongs to the indices comparison only. In [streaming mode](INDEXED_RUNS.md#english), each pair is evaluated before advancing to the next pair. `--fail-fast` finishes every requested criterion on the failing pair. An incomplete report cannot be exported or rechecked.
- `--check-average` makes an independent decision for each criterion. For `simple`, choose a scalar statistic for every output. Set a default with `--check-error-stat max` or cover both outputs in the example with `--check-error-stat-for scores max --check-error-stat-for label mean`. Rank verdicts, elementwise masks and `--fail-fast` are incompatible with averaging. Saved scores can be rechecked without a model. Changing a rank or reconstructing an elementwise mask needs the original tensors.
- `--compare ... --json` returns parallel `criteria` and `comparisons` arrays plus `passed` and `stopped_early`. Exit 0 requires all criteria to pass. The single-metric `--metric` and `--threshold` options keep their existing report format and are mutually exclusive with `--compare`.

### Check finite values and accuracy together

This run compares runners 0 and 1 while checking all three runners for NaN and infinity. A matching infinity pair can pass `--equal-inf` and still fail validation.

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --validate --compare simple l2 --atol 0.3 --l2-threshold 0.3 --json
```

The example passes both checks. Look for nine entries under `validation.checks` and two criteria under `accuracy`. The top-level `passed` requires both groups to pass. The same flags work with live models and `run --load-outputs`.

- Supply explicit `--compare` criteria to enable joint checks. Standalone `--validate` keeps its original NaN check. Add `--check-inf` there for all nonfinite values.
- Both checks use the outputs after `--postprocess`. To detect invalid logits, validate before converting them to indices or use `--top-k` with the indices criterion.
- `--fail-fast` stops after the first failing pair or at the end of a sample with invalid values. `--check-average` only affects accuracy. A single nonfinite value still fails validation.
- `--save-accuracy-results` exports accuracy only. Keep the full JSON report for value diagnostics. Rechecking saved scores cannot recover those diagnostics.
- MoonBit callers can pass the same named functions to `@mtc.evaluate_runs` or `@mtc.evaluation_stream`. Both return a joint verdict and separate reports.

### Postprocess runner outputs

A classifier can keep its winning class while its scores drift. In the same sample, changing 4 to 4.25 leaves the second class ahead. The following command checks all adjacent runner pairs. Every criterion passes because the winning class is unchanged and the original `label` values agree.

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --postprocess scores:top-1 --compare indices simple l2 --json
```

- `--postprocess` (alias `--postprocess-func`) applies to `run` and `--runs`. It transforms each runner's outputs once per visited iteration, before validation, output matching and every criterion. To check original NaNs, validate the raw outputs separately. `--save-outputs` keeps the original tensors. `--save-accuracy-results` stores decisions on the processed outputs.
- `--postprocess top-3,axis=0 scores:top-2 label:top-0` takes the top three along axis 0 by default, selects two from the last axis of `scores` and leaves `label` unchanged. Without a default, unlisted outputs keep their values. Use exact raw names present in every runner. Separate the rule with the final colon, as in `head:0:top-2`. K is clamped to the axis length.
- For a rank check alongside metrics on the **original** scores, use `--compare indices l2 --top-k 1`. The flags `--postprocess` and `--top-k` are mutually exclusive. See [ranking](PORTING.md#ranking) for details.
- In MoonBit, call `stream.with_postprocess(ts => @mtc.top_k(ts, k=1))` and use the returned stream for every `push` and `finish`. The [stream tests](../runs_test.mbt) count each transformation and check early termination.

### MoonBit API

Import `"Miiikuuu/moon_tensor_check" @mtc` in `moon.pkg`. The named callbacks below run in order. The runner pair and thresholds are the same as the second command above for the two distance metrics.

```moonbit
pub fn check_distances(text : String) -> @mtc.AccuracyResults raise @mtc.InputError {
  let runs = @mtc.parse_runs(text)
  @mtc.compare_many(
    runs,
    [
      {
        name: "residual",
        evaluate: (a, b) => @mtc.compare_metric(
          a, b, metric="l2", threshold=0, threshold_by_name={ "scores": 0.1 },
        ),
      },
      {
        name: "direction",
        evaluate: (a, b) => @mtc.compare_metric(a, b, metric="cosine", threshold=0.999),
      },
    ],
    comparisons=[(0, 1)],
    check_average=true,
  )
}
```

For batches, create `@mtc.multi_accuracy_stream`, call `push` for each batch until it returns false, then call `finish` once. A callback error closes the stream. Use `@mtc.accuracy_json(group.comparisons)` for a complete Polygraphy file. Custom labels stay in the native JSON. The [benchmark](../benchmarks/README.md#multiple-criteria) checks every score against Polygraphy. Memory includes the current input batch and diagnostics for each comparison.

## 简体中文

### 比较一次，再调整阈值

推理工程师希望同时检查 FP16 输出的数值偏差和方向变化。[样例文件](../examples/runs/three.json)有三轮输入。选运行器 0（`reference`）和 1（`fp16`），一起检查最大绝对误差、L2 距离和余弦相似度。在仓库根目录执行，确保 `scores.json` 尚不存在。

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --compare simple distance_metrics --check-error-stat max --atol 0.3 --rtol 0 --l2-threshold 0 scores:0.3 --cosine-similarity-threshold 0.999 --save-accuracy-results scores.json --json
moon run cmd/moontensorcheck -- check accuracy scores.json --compare simple distance_metrics --atol 0.1 --l2-threshold 0 scores:0.1 --check-average --json
moon run cmd/moontensorcheck -- inspect data scores.json --all --json
```

1. 三项指标逐轮都通过。第 1 轮中，`scores` 的第二个数从 4 变为 4.25，最大绝对误差和 L2 距离都是 0.25。`label` 始终相同。
2. 第二条命令直接复用保存的分数。两项误差各有一轮超过新上限 0.1，三轮均值为 0.25 / 3 ≈ 0.0833。两份误差报告都会显示 `matched=2`、`total=3`，按均值判定为 `passed=true`。余弦相似度沿用原下限 0.999。把 `--check-average` 换成 `--per-sample`，就会因为这一次超差而返回退出码 1。
3. 第三条命令按**原阈值**显示每轮结果。复查会保留原文件。若要保存新阈值，在复查命令后加 `--save-accuracy-results` 并指定新路径。

### 选择指标

可在 `--runs`、[多运行器推理](../README.md#模型工具)或 `check accuracy` 中使用 `--compare` 或 `--compare-func`。先写文件路径，每个变长选项读取到下一个选项为止。组合名称按顺序展开，重复指标保留第一次出现的位置。

| 名称 | 检查内容 | 选项 |
| --- | --- | --- |
| `simple` | 逐元素或统计误差 | `--atol`、`--rtol`、`--check-error-stat` 及各自按输出设置的选项 |
| `indices` | 已有下标，或从原始输出取 Top-K | `--top-k`、`--axis`、`--index-tolerance` |
| `distance_metrics` | 依次计算 `l2`、`cosine_similarity` | `--l2-threshold`、`--cosine-similarity-threshold` |
| `quality_metrics` | 依次计算 `psnr`、`snr` | `--psnr-threshold`、`--snr-threshold` |
| `perceptual_metrics` | 图像张量的 [LPIPS](PERCEPTUAL.md#简体中文) | `--lpips-threshold`，首次计算分数需本地模型 |

- 也可以单独指定指标，例如 `--compare l2 snr`。标量阈值可以只给默认值、只按输出设值，或两者同时使用。最后一个冒号分隔名称和数值，例如 `--l2-threshold 0 logits:0:0.2` 把 `logits:0` 的上限设为 0.2。L2 和 LPIPS 使用上限，其他标量指标使用下限。
- 所有指标共享同一份输出，只有下标比较会应用 Top-K。[流式模式](INDEXED_RUNS.md#简体中文)每轮按运行器对处理。`--fail-fast` 会先算完首个失败运行器对的全部指标。提前中止的报告无法导出或复查。
- `--check-average` 对每个指标分别判定。使用 `simple` 时，每个输出都要有标量统计量。可以用 `--check-error-stat max` 设置默认值，也可以用 `--check-error-stat-for scores max --check-error-stat-for label mean` 分别指定示例中的两个输出。求均值时不能使用排名、逐元素判定或 `--fail-fast`。复查已保存的分数无需模型，重新排名或恢复逐元素超差位置需要原始张量。
- `--compare ... --json` 返回按位置对应的 `criteria` 和 `comparisons` 数组，以及 `passed` 和 `stopped_early`。全部通过才返回 0。原有单指标选项 `--metric`、`--threshold` 保留原报告格式，与 `--compare` 互斥。

### 同时检查有限值和精度

下面的命令只比较 0 和 1，但会检查三个运行器是否出现 NaN 或无穷值。即使用 `--equal-inf` 允许两个同号无穷值匹配，有限值检查仍会失败。

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --validate --compare simple l2 --atol 0.3 --l2-threshold 0.3 --json
```

本例两项都通过。`validation.checks` 有九条记录，`accuracy` 有两项指标。只有两组检查全部通过，顶层 `passed` 才为真。实时模型和 `run --load-outputs` 都可以使用这组参数。

- 显式传入 `--compare` 选择指标才会联合检查。单独使用 `--validate` 仍默认只查 NaN，加 `--check-inf` 可以检查全部非有限值。
- 两项检查共享 `--postprocess` 的结果。要检查原始分类分数里的异常值，可以先校验再转下标，或者只给 indices 指标指定 `--top-k`。
- `--fail-fast` 在第一对比较失败后停止。如果只有有限值检查失败，处理完该轮就停止。`--check-average` 只对精度取平均，任何一轮出现非有限值仍会失败。
- `--save-accuracy-results` 只导出精度结果。请保留完整 JSON 以查看异常值详情，仅靠分数文件无法恢复这些信息。
- MoonBit 调用方可以把同一组具名函数传给 `@mtc.evaluate_runs` 或 `@mtc.evaluation_stream`，获得总判定和两份独立报告。

### 运行器输出后处理

分类分数有偏差时，第一名仍可能相同。样例中 4 变成了 4.25，第二个类别依旧领先。下面的命令比较所有相邻运行器对。第一名保持不变，原始 `label` 也相同，因此三项指标全部通过。

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --postprocess scores:top-1 --compare indices simple l2 --json
```

- `run` 和 `--runs` 都支持 `--postprocess`，别名是 `--postprocess-func`。每轮每个运行器的输出在校验、名称匹配和各项比较之前只处理一次。若要排查原始 NaN，应单独校验原始值。`--save-outputs` 保存原始张量，`--save-accuracy-results` 保存后处理后的比较结果。
- `--postprocess top-3,axis=0 scores:top-2 label:top-0` 默认沿第 0 轴取前三名，`scores` 单独沿最后一轴取前两名，`label` 保留原值。没有默认规则时，未指定的输出保持不变。请使用各运行器都存在的原始输出名，最后一个冒号分隔名称和规则，例如 `head:0:top-2`。K 超过轴长度时取整条轴。
- 若想比较第一名，同时检查**原始分数**的 L2 距离，可以用 `--compare indices l2 --top-k 1`。`--postprocess` 与 `--top-k` 互斥。详见[排名规则](PORTING.md#ranking)。
- 在 MoonBit 中调用 `stream.with_postprocess(ts => @mtc.top_k(ts, k=1))`，之后在返回的流上调用 `push` 和 `finish`。[流式测试](../runs_test.mbt)会核对处理次数和提前停止的位置。

### MoonBit 接口

在 `moon.pkg` 中导入 `"Miiikuuu/moon_tensor_check" @mtc`。下面的具名回调会按顺序执行，所选运行器和两个距离指标的阈值与第二条命令相同。

```moonbit
pub fn check_distances(text : String) -> @mtc.AccuracyResults raise @mtc.InputError {
  let runs = @mtc.parse_runs(text)
  @mtc.compare_many(
    runs,
    [
      {
        name: "residual",
        evaluate: (a, b) => @mtc.compare_metric(
          a, b, metric="l2", threshold=0, threshold_by_name={ "scores": 0.1 },
        ),
      },
      {
        name: "direction",
        evaluate: (a, b) => @mtc.compare_metric(a, b, metric="cosine", threshold=0.999),
      },
    ],
    comparisons=[(0, 1)],
    check_average=true,
  )
}
```

分批处理时创建 `@mtc.multi_accuracy_stream`，逐批调用 `push`，返回 false 时停止，最后调用一次 `finish`。回调报错后流会关闭。使用 `@mtc.accuracy_json(group.comparisons)` 导出完整的 Polygraphy 报告。自定义标签保留在原生 JSON 中。[性能测试](../benchmarks/README.md#multiple-criteria)会逐项核对 Polygraphy 的分数。内存占用包含当前输入批次和每项比较的诊断信息。
