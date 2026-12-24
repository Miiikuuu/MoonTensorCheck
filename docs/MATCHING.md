# Matching outputs across runtimes

[English](#english) · [简体中文](#简体中文)

## English

Keep the default exact names and shapes for regression tests. Turn on matching if you have verified that two exports describe the same results. Name matching and shape alignment are independent.

### Check a classifier

Our [reference](../examples/matching/reference.json) contains two samples and three class scores per sample, followed by a confidence vector. A second runtime [returns the classes first](../examples/matching/actual.json), renames the scores and adds an axis to the confidence vector. Run these from the repository root.

```sh
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/actual.json --match-output scores HEAD/SCORES:0 --no-shape-check --json
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/actual.json --match-outputs polygraphy --no-shape-check --json
```

Both comparisons pass. The first maps `scores` explicitly and keeps other names exact. The second finds `HEAD/SCORES:0` by substring. In both reports, `checks[0].alignment.permutation` is `[1,0]` and the original `actual.shape` remains `[3,2]`. For `confidence`, the comparator reuses the flat data and changes `[1,2]` to `[2]`. Omitting both matching options reports a missing output, an unexpected output and a shape mismatch.

```sh
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/regression.json --match-output scores HEAD/SCORES:0 --no-shape-check --json
```

This command exits with `1`. The first failure is `scores`. Look at `stats.samples[0].index`, which is `[1,2]` in reference order. The last class score of the second sample changed from 6 to 9, at `[2,1]` in the incoming layout.

### Pick a policy

| Option | Behavior |
| --- | --- |
| `--match-output REF ACTUAL` | Repeat for known aliases. The names must exist. Reusing a candidate or mapping a reference twice is an error. |
| `--match-outputs polygraphy` | Prefer an exact name. Otherwise take the first case-insensitive substring match in either direction, then fall back to the same output position if no substring matched. |
| `--no-shape-check` | For equal element counts, first try a permutation of equal extents, consuming repeated dimensions in their original order. Otherwise reshape in row-major order. Different counts still fail. |

Choose one name policy. All policies reserve exact matches for unchanged names and report unused or missing outputs. Heuristic matches never consume the same candidate twice. A conflicting heuristic leaves the reference unmatched. Inspect `matched_by` before accepting a positional match. A shape alone cannot disambiguate repeated axes or reveal a semantic change. For a known axis order use an explicit [data transformation](WORKFLOWS.md#english).

Use reference names for per-output thresholds, tolerances and ranking settings. The same options apply to `run` and `--runs`, including streamed execution. Averaging requires the same actual name in each iteration. Raw run files retain the original output names and shapes. Saved scalar scores lack the original values, so `check accuracy` cannot realign them.

### Use the library

[Import the library](../README.md#english) as `@mtc`. To enable the fallback policy, replace `Explicit(...)` with `Polygraphy`.

```moonbit
pub fn check_scores(
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> @mtc.Report raise @mtc.InputError {
  let matching = @mtc.matching(
    names=Explicit({ "scores": "HEAD/SCORES:0" }),
    check_shapes=false,
  )
  @mtc.compare(reference, actual, matching~, atol=0, rtol=0)
}
```

All error statistics and the four scalar metrics can read permuted data in reference order without copying the entire tensor. Top-K, index comparisons and LPIPS may materialize a new tensor for random access. See [tests against Polygraphy](../tests/test_matching.py) and [timing and memory](../benchmarks/README.md).

## 简体中文

回归测试默认要求名称和形状精确一致。确认两份输出含义相同后，可以单独开启名称匹配或形状对齐，也可以同时启用。

### 核对分类器输出

[基准文件](../examples/matching/reference.json)包含两条样本，每条有三个类别分数，另有一组置信度。[另一套运行时](../examples/matching/actual.json)把类别放在第一维，改了分数的名称，还给置信度增加了一维。从仓库根目录运行以下命令。

```sh
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/actual.json --match-output scores HEAD/SCORES:0 --no-shape-check --json
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/actual.json --match-outputs polygraphy --no-shape-check --json
```

两次比较都通过。第一条命令明确指定 `scores` 的对应关系，其他名称仍精确匹配。第二条命令通过子串找到 `HEAD/SCORES:0`。两份报告中的 `checks[0].alignment.permutation` 均为 `[1,0]`，`actual.shape` 仍显示原始形状 `[3,2]`。`confidence` 复用原数据，把 `[1,2]` 调整为 `[2]`。不使用这些选项时，报告会列出缺失输出、多余输出和形状不一致。

```sh
moon run cmd/moontensorcheck -- examples/matching/reference.json examples/matching/regression.json --match-output scores HEAD/SCORES:0 --no-shape-check --json
```

这条命令返回 `1`，首个失败输出为 `scores`。查看 `stats.samples[0].index`，基准坐标 `[1,2]` 对应第二条样本最后一类的分数。该值从 6 变为 9，在待测数据中的原坐标是 `[2,1]`。

### 选择匹配方式

| 选项 | 行为 |
| --- | --- |
| `--match-output REF ACTUAL` | 已知对应关系时可多次指定。两侧名称必须存在。重复指定同一个基准，或让多个基准共用同一个输出，都会报错。 |
| `--match-outputs polygraphy` | 优先精确匹配，再按顺序查找第一个忽略大小写且互为包含关系的名称。没有子串匹配时才尝试相同位置。 |
| `--no-shape-check` | 元素数量相同时，先尝试按相同的维度长度换轴。长度重复时按原顺序使用。无法换轴时按行优先重设形状。元素数不同仍会失败。 |

名称策略二选一。两种策略都为未改名的输出保留精确匹配，并报告缺失和多余的张量。自动匹配遇到冲突会保留缺失记录，不重复使用待测张量。接受按位置匹配的结果前，请检查 `matched_by`。仅凭形状不能区分等长轴或判断语义变化。已知轴顺序时可显式执行[数据变换](WORKFLOWS.md#简体中文)。

按基准名称设置各输出的阈值、容差或排名参数。`run` 和 `--runs` 都能使用这些选项，包括流式运行。跨轮求平均要求每一轮匹配到同一个待测名称。保存的原始运行结果保留原始名称和形状。仅保存分数时不含原始张量，`check accuracy` 无法重新对齐。

### 调用库

按 [README](../README.md#简体中文) 的说明将库导入为 `@mtc`。要启用自动匹配，可以把 `Explicit(...)` 换成 `Polygraphy`。

```moonbit
pub fn check_scores(
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> @mtc.Report raise @mtc.InputError {
  let matching = @mtc.matching(
    names=Explicit({ "scores": "HEAD/SCORES:0" }),
    check_shapes=false,
  )
  @mtc.compare(reference, actual, matching~, atol=0, rtol=0)
}
```

五种误差统计和四种标量指标均可按基准顺序读取换轴后的数值，无需完整复制张量。Top-K、索引比较和 LPIPS 随机访问时可能需要生成新的张量。详见 [Polygraphy 对照测试](../tests/test_matching.py)及[耗时与内存记录](../benchmarks/README.md)。
