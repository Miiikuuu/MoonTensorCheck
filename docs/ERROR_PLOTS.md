# Error plots

[English](#english) · [简体中文](#简体中文)

## English

Use the CLI built from this checkout, version 0.41.0 or later. The two options below write static SVG files. They work offline without Python, a desktop session or plotting libraries. Open a file in a browser to see the peak coordinate and the number of failed elements on hover.

### Compare two files

From the repository root, run the FP16 example in a fresh output directory. The first comparison result is a mismatch in `conv`. The expected program exit code is 1. The same three outputs appear in the JSON report and in the charts.

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0 --save-heatmaps target/layer-maps --save-error-metrics-plot target/layer-maps --json
```

- `--save-heatmaps DIR` writes one SVG with two panels per aligned output. Rows stack all axes except the last. Columns follow the last axis. Each block holds the peak error, with NaN taking precedence over infinity and infinity over finite values. The finite maximum on the right uses the entire output. The grid is bounded at 96 columns and 24 rows.
- `--save-error-metrics-plot DIR` plots absolute and relative error against the absolute reference value. Each of at most 144 × 30 regions shows a real sample at its largest error. The plot counts and omits nonfinite coordinates. Both axes are linear. A dashed line marks a tolerance when it falls within the plotted range.
- Red marks an elementwise failure. The overall verdict uses your chosen [error statistic](../README.md#choose-an-error-statistic), so a passing median can still have red cells. A structural mismatch has no aligned values to plot.
- For `run` or `--runs`, choose the default comparison or include `simple` in `--compare`. Use both flags together or either alone. Validation alone, index-only or metric-only comparisons and `check accuracy` lack simple error values. The CLI rejects these combinations.
- In `0000000002-pair-0-1-output-0000-heatmap.svg`, the zero-based iteration is 2, runners 0 and 1 form the comparison pair, and 0 identifies the first aligned output in reference order. Charts are written after each batch, before loading the next batch. The CLI never overwrites a chart. Use another directory for a new run.

### Inspect the MNIST regression

The [ONNX Runtime example](../examples/integrations/onnxruntime-mnist/README.md#english) uses the released v0.23.0 CLI to check ten logits. After its offline run, keep the `RUN` variable and return to this checkout's root. The next command uses the development CLI to visualize the saved arrays.

```sh
moon run cmd/moontensorcheck -- "$RUN/reports/digit-7/reference.npz" "$RUN/reports/digit-7/perturbed.npz" --atol 0.0001 --rtol 0 --save-heatmaps target/digit-7 --save-error-metrics-plot target/digit-7 --json
```

The prediction stays at 7 after adding 0.0005 to the score for 3. One of ten scores fails. The maximum absolute difference from the independent reference is about 0.000494 at `[0,3]`. Use `ort.npz` in place of `perturbed.npz` and a fresh directory for the passing case.

![The red outline at index 3 matches the single failed output](images/mnist-error-map.svg)

### Use the MoonBit library

Import the packages in `moon.pkg`. The callback runs once per aligned output. A view keeps both input tensors alive. Consume it inside the callback, or release it after each batch. Use `view.each` for a custom visitor. Transposed outputs are read in reference order without copying the tensor.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/tools/plot",
}
```

```moonbit
pub fn error_maps(
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> (@mtc.Report, Array[String]) raise @mtc.InputError {
  let charts = []
  let report = @mtc.compare_stat(reference, actual, on_output=view => {
    charts.push(@plot.heatmap(view))
    charts.push(@plot.metrics(view))
  })
  (report, charts)
}
```

## 简体中文

请使用从当前源码构建的 CLI，版本至少为 0.41.0。以下两个选项生成独立的 SVG 文件，离线可用，无需 Python、图形桌面或绘图库。用浏览器打开后，将鼠标移到色块或点上能看到峰值坐标和失败元素数量。

### 比较两份文件

在仓库根目录运行 FP16 示例，使用新的输出目录。第一个不匹配的输出是 `conv`，预期程序退出码为 1。JSON 报告和图中都包含同样的三个输出。

```sh
moon run cmd/moontensorcheck -- examples/layers/fp32.json examples/layers/fp16.json --atol 0.001 --rtol 0 --save-heatmaps target/layer-maps --save-error-metrics-plot target/layer-maps --json
```

- `--save-heatmaps DIR` 为每个已对齐的输出保存一张 SVG，分别显示绝对和相对误差。最后一维作为列，前面各维展开为行。每块保留最大误差，优先标出 NaN，其次为无穷值，最后为有限值。右侧的有限最大值统计整个输出。网格最多 96 列、24 行。
- `--save-error-metrics-plot DIR` 以基准值的绝对值为横轴，分别绘制绝对误差和相对误差。最多划分 144 × 30 个区域，每个区域保留误差最大的真实样本。非有限坐标只计数，不绘制。两个坐标轴都使用线性刻度，范围内的容差用虚线表示。
- 红色表示存在未通过逐元素检查的值。总体结论取决于所选的[误差统计量](../README.md#选择误差统计量)，因此中位数通过时图上仍可能有红色标记。名称或形状不匹配而无法对齐的输出没有对应图表。
- 使用 `run` 或 `--runs` 时，可用默认比较方式，或在 `--compare` 中包含 `simple`。两个选项可以单独或同时使用。仅做数值校验、仅比较索引或指标以及 `check accuracy` 都无法提供逐元素误差，CLI 会拒绝这些组合。
- 文件名 `0000000002-pair-0-1-output-0000-heatmap.svg` 表示从零开始编号的第 2 轮，运行器 0 和 1，按基准顺序排列的首个已对齐输出。每批比较后先写图再读下一批。已有图表不会被覆盖，重复运行请更换目录。

### 查看 MNIST 回归样本

[ONNX Runtime 示例](../examples/integrations/onnxruntime-mnist/README.md#简体中文)使用已发布的 v0.23.0 CLI 检查十个分类分数。完成其中的离线运行后，保留 `RUN` 变量并回到当前仓库根目录。下列命令用开发版 CLI 绘制保存的数组。

```sh
moon run cmd/moontensorcheck -- "$RUN/reports/digit-7/reference.npz" "$RUN/reports/digit-7/perturbed.npz" --atol 0.0001 --rtol 0 --save-heatmaps target/digit-7 --save-error-metrics-plot target/digit-7 --json
```

将类别 3 的分数增加 0.0005 后，预测仍是 7，十个分数中只有一个超限。与独立基准的最大绝对误差约为 0.000494，坐标为 `[0,3]`。要查看通过的样本，将 `perturbed.npz` 换成 `ort.npz` 并使用新目录。

![索引 3 的红框对应唯一未通过的分数](images/mnist-error-map.svg)

### 在 MoonBit 中使用

在 `moon.pkg` 中导入以下包。每个已对齐输出触发一次回调。误差视图会保留两份输入张量的引用，建议在回调内使用或每批结束后释放。用 `view.each` 可以自定义遍历逻辑。即使需要转置，也按基准顺序读取，无需复制整个张量。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/tools/plot",
}
```

```moonbit
pub fn error_maps(
  reference : @mtc.Tensors,
  actual : @mtc.Tensors,
) -> (@mtc.Report, Array[String]) raise @mtc.InputError {
  let charts = []
  let report = @mtc.compare_stat(reference, actual, on_output=view => {
    charts.push(@plot.heatmap(view))
    charts.push(@plot.metrics(view))
  })
  (report, charts)
}
```
