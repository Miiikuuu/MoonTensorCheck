# Python output callbacks

[English](#english) · [简体中文](#简体中文)

## English

Use a model-specific rule when small numeric differences have different meanings for different outputs. The [MNIST example](../examples/ascend/mnist_outputs.py) compares a CPU reference with a recorded Ascend A3 9382 mixed-BF16 run. It computes the winning digit and its softmax probability. Every digit must match and the absolute probability difference must stay within 0.002. This is an example threshold for these recordings.

**Run only trusted scripts.** Importing a file executes its top-level code with your permissions. Use the native Linux CLI with NumPy installed in `MTC_PYTHON` or `python` on PATH. Both callbacks share one interpreter, and a file used for both is imported once. Loader scripts run separately. Diagnostics go to stderr. Generating a [replay command](TEMPLATES.md#replay-a-run-command) leaves callbacks unloaded.

### Replay a recorded model

Run from the repository root. The report should show 11 matches out of 11 with checks named `digit` and `confidence`. No NPU, model runtime or Polygraphy installation is needed.

```sh
moon run cmd/moontensorcheck -- --runs examples/ascend/mnist-a3-9382.json --pair 0 3 --postprocess-func-script examples/ascend/mnist_outputs.py --compare-func-script examples/ascend/mnist_outputs.py --json
```

### Write your own rule

Save this as `classes.py`. The example compares the winning class for `scores` while validation checks every postprocessed output. Both adjacent pairs should pass on all three samples.

```python
import numpy as np


def best_class(row):
    row["scores"] = np.argmax(row["scores"], axis=-1)
    return row


def same_class(left, right):
    return {"winner": np.array_equal(left["scores"], right["scores"])}
```

```sh
moon run cmd/moontensorcheck -- run --load-outputs examples/runs/three.json --postprocess-func-script classes.py:best_class --compare-func-script classes.py:same_class --validate --json
```

- `--postprocess-func-script FILE.py[:FUNC]` defaults to `postprocess_outputs(row)`. Each visited runner is transformed once per sample before validation and comparison. Return a nonempty mapping of unique output names to dense numeric or Boolean arrays. Returning the edited row works. The original runner name, timing and raw `--save-outputs` capture are retained.
- `--compare-func-script FILE.py[:FUNC]` defaults to `compare_outputs(left, right)`. The first runner in a pair is on the left. Return a nonempty ordered mapping of named checks to Python or NumPy booleans or the supported scores below. Each check can use several tensors. A failed comparison exits with 1. Exceptions and malformed results exit with 2.
- A row provides ordered NumPy arrays by name, `runner_name` and `runtime` in seconds or `None`. Each callback gets its own data. Pass a function, a callable object or a callable class with a no-argument constructor. The worker keeps state across iterations. Avoid retaining arrays if memory is limited.
- A script replaces the corresponding built-in stage. The CLI warns if the script overrides explicit options. Use `--validate` with a comparison script for joint checks. With `--fail-fast`, subsequent samples are skipped. With `--use-subprocess`, only the parent invokes output callbacks.
- Polygraphy can load `--save-accuracy-results` files containing booleans, scores or both. Re-run the script on raw outputs to change a boolean decision. Script results lack the raw differences required for error plots.

### Save and recheck scores

Install `polygraphy==0.53.6` in the worker interpreter for this example. Choose a new output file. The first command compares the recorded A3 outputs with the CPU reference and saves two L2 norms per sample. `digit` measures the mask of changed predictions and `confidence` measures the difference in winning probabilities. The second command checks each sample separately using only the saved scores.

```sh
moon run cmd/moontensorcheck -- --runs examples/ascend/mnist-a3-9382.json --pair 0 3 --postprocess-func-script examples/ascend/mnist_outputs.py --compare-func-script examples/ascend/mnist_outputs.py:DigitDrift --check-average --save-accuracy-results drift.json --json
moon run cmd/moontensorcheck -- check accuracy drift.json --metric l2 --threshold 0 --threshold-for confidence 0.002 --per-sample --json
```

All 11 samples pass. The mean confidence difference is about 0.000157. Remove `--threshold-for confidence 0.002` from the second command to see the zero tolerance reject a nonzero drift. The example uses one image per sample. Larger batches combine the differences within each batch using the L2 norm.

Use `L2Result`, `CosineSimilarityResult`, `PsnrResult`, `SnrResult`, `PerceptualMetricsResult` or `OutputCompareResult` from `polygraphy.comparator` with the matching threshold object. Provide numeric measurements. An unavailable error statistic may omit both its absolute and relative values. Only `elemwise` uses the stored boolean. Other decisions follow the score and threshold. Arbitrary objects and dictionaries that mimic results are rejected.

For `--check-average`, implement `thresholds_for(name)` and provide a scalar default for `name=""`. Keep the same measurement and bounds for each output across samples. Booleans, elementwise checks and `--fail-fast` cannot be averaged. To change thresholds offline, use one metric family or one set of error statistics per saved criterion.

### Reuse a threshold rule

To apply the example's current limits to `drift.json`, reuse `DigitDrift`. Change its `thresholds_for` method to try a different policy. The command requests a threshold once per distinct output name. It never invokes the comparison body. An output file can contain multiple criteria. The thresholds must all belong to one family that matches a unique saved criterion.

```sh
moon run cmd/moontensorcheck -- check accuracy drift.json --compare-func-script examples/ascend/mnist_outputs.py:DigitDrift --per-sample --json
```

Use `--per-sample` to reproduce the default of Polygraphy 0.53.6's `check accuracy`, or `--check-average` to evaluate means. Omitting both keeps the saved aggregation in MoonTensorCheck. Use `--save-accuracy-results` with a new file to retain the updated scores. In MoonBit, call `hooks.reevaluate(saved)` or pass a map such as `{ "digit": MetricLimit("l2", 0.0), "confidence": MetricLimit("l2", 0.002) }` to `@mtc.reevaluate_with_thresholds`.

### Use the native library

The [script package](../comparator/script/pkg.generated.mbti) accepts an optional interpreter and a per-request timeout in milliseconds, defaulting to 120000. A MoonBit callback can use `@mtc.from_verdicts` or `@mtc.from_scores({ "drift": Scalar("l2", 0.001, 0.002) })` directly. Combine tensor-only functions and `iteration_functions` in that order. Names must be unique across both groups.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/comparator/script" @script,
}

supported_targets = "-all+native"
```

```moonbit
pub fn check_digits(
  path : String,
  runs : @mtc.RunResults,
) -> @mtc.AccuracyResults raise @mtc.InputError {
  let hooks = @script.open(
    postprocess={ path, function: "postprocess_outputs" },
    compare={ path, function: "compare_outputs" },
  )
  defer hooks.close()
  let stream = @mtc.multi_accuracy_stream(
    [],
    iteration_functions=[
      {
        name: "digits",
        evaluate: (left, a, right, b) => hooks.compare(left, a, right, b),
      },
    ],
  ).with_iteration_postprocess((name, row) => hooks.postprocess(name, row))
  ignore(stream.push(runs))
  stream.finish()
}
```

## 简体中文

当不同输出的微小数值偏差有不同含义时，可以按模型业务规则判定。[MNIST 示例](../examples/ascend/mnist_outputs.py)用 CPU 结果对比已保存的昇腾 A3 9382 混合 BF16 推理结果。脚本提取预测数字和对应的 softmax 概率，要求每个数字一致，概率绝对差不超过 0.002。这里的阈值仅供这组记录演示。

**只运行可信脚本。** 导入 Python 文件会以你的权限执行顶层代码。请使用 Linux 原生 CLI，并在 `MTC_PYTHON` 指定的解释器或 PATH 中的 `python` 安装 NumPy。两个输出回调共用一个解释器，同一文件只导入一次。输入加载器单独运行。日志写入标准错误。生成[回放命令](TEMPLATES.md#回放运行命令)时不会加载回调。

### 回放真实模型记录

在仓库根目录执行。预期 11 组全部通过，每组包含 `digit` 和 `confidence` 两项检查。回放无需 NPU、模型运行时或 Polygraphy。

```sh
moon run cmd/moontensorcheck -- --runs examples/ascend/mnist-a3-9382.json --pair 0 3 --postprocess-func-script examples/ascend/mnist_outputs.py --compare-func-script examples/ascend/mnist_outputs.py --json
```

### 编写自己的规则

把代码保存为 `classes.py`。示例只比较 `scores` 的第一名，校验仍覆盖后处理后的全部输出。预期相邻两对运行器的三个样本均通过。

```python
import numpy as np


def best_class(row):
    row["scores"] = np.argmax(row["scores"], axis=-1)
    return row


def same_class(left, right):
    return {"winner": np.array_equal(left["scores"], right["scores"])}
```

```sh
moon run cmd/moontensorcheck -- run --load-outputs examples/runs/three.json --postprocess-func-script classes.py:best_class --compare-func-script classes.py:same_class --validate --json
```

- `--postprocess-func-script FILE.py[:FUNC]` 默认调用 `postprocess_outputs(row)`。每轮对每个访问到的运行器处理一次，再校验、比较。返回非空映射，键为唯一的输出名，值为数值或布尔稠密数组，也可直接返回修改后的行。保留原来的运行器名称、耗时和 `--save-outputs` 原始记录。
- `--compare-func-script FILE.py[:FUNC]` 默认调用 `compare_outputs(left, right)`。每对运行器按指定顺序传入。返回非空有序映射，键为检查名，值为 Python 或 NumPy 布尔值或下文列出的评分对象。每项可使用多个张量。判定失败返回 1，脚本异常或返回值不合法返回 2。
- 每行可按名称有序访问 NumPy 数组，另有 `runner_name` 和以秒为单位的 `runtime`，未知耗时为 `None`。每次回调收到独立数据。可指定函数、可调用对象或可无参构造的可调用类。脚本跨轮次保留状态，内存有限时请避免存留数组。
- 脚本替代对应的内置步骤，显式选项被覆盖时 CLI 会提示。比较脚本可搭配 `--validate` 联合检查。`--fail-fast` 在首个失败后跳过后续样本。`--use-subprocess` 只在父进程调用输出回调。
- `--save-accuracy-results` 导出的布尔判定、评分及混合结果均可用 Polygraphy 读取。更改布尔判定需要用原始输出重跑脚本。脚本结果缺少绘制误差图所需的逐元素差值。

### 保存评分并复查

在工作进程所用的 Python 环境中安装 `polygraphy==0.53.6`，选择尚不存在的输出文件。第一条命令把 A3 已保存的输出与 CPU 基准进行比较，每个样本保留两个 L2 范数。`digit` 对预测结果是否发生变化的掩码求范数，`confidence` 对获胜类别的概率差求范数。第二条命令仅用评分文件逐个复查样本。

```sh
moon run cmd/moontensorcheck -- --runs examples/ascend/mnist-a3-9382.json --pair 0 3 --postprocess-func-script examples/ascend/mnist_outputs.py --compare-func-script examples/ascend/mnist_outputs.py:DigitDrift --check-average --save-accuracy-results drift.json --json
moon run cmd/moontensorcheck -- check accuracy drift.json --metric l2 --threshold 0 --threshold-for confidence 0.002 --per-sample --json
```

11 个样本全部通过，平均置信度偏差约为 0.000157。从第二条命令中去掉 `--threshold-for confidence 0.002`，即可看到零容差下的失败结果。本例每个样本只有一张图片。使用更大批次时，L2 范数会合并同一批中的偏差。

可返回 `polygraphy.comparator` 中的 `L2Result`、`CosineSimilarityResult`、`PsnrResult`、`SnrResult`、`PerceptualMetricsResult` 或 `OutputCompareResult`，同时提供对应的阈值对象和数值。没有计算的误差统计可成对省略绝对误差和相对误差。只有 `elemwise` 使用保留的布尔判定，其余判定均由分数和阈值计算。接口拒绝任意对象和仿造结果的字典。

使用 `--check-average` 时请实现 `thresholds_for(name)`，并为 `name=""` 提供默认的标量判定规则。同一输出在各轮的指标和阈值需一致。布尔值、逐元素判定和 `--fail-fast` 无法用于平均判定。需要离线调整阈值时，每组结果应使用同一类指标或误差统计。

### 复用阈值规则

复用 `DigitDrift` 可把示例中的当前阈值应用到 `drift.json`。调整 `thresholds_for` 方法即可试验不同规则。每个不同的输出名只查询一次阈值，复查过程不会调用比较函数体。文件可保存多项比较，所有阈值必须属于同一类，且只能匹配其中一项。

```sh
moon run cmd/moontensorcheck -- check accuracy drift.json --compare-func-script examples/ascend/mnist_outputs.py:DigitDrift --per-sample --json
```

用 `--per-sample` 复现 Polygraphy 0.53.6 的 `check accuracy` 默认行为，用 `--check-average` 检查平均值。两项均省略时，MoonTensorCheck 保留文件中的聚合方式。用 `--save-accuracy-results` 指向新文件即可保留复查结果。MoonBit 用户可调用 `hooks.reevaluate(saved)`，或向 `@mtc.reevaluate_with_thresholds` 传入 `{ "digit": MetricLimit("l2", 0.0), "confidence": MetricLimit("l2", 0.002) }` 这样的映射。

### 在原生库中使用

[脚本包](../comparator/script/pkg.generated.mbti)可指定解释器和每次请求的超时毫秒数，默认为 120000。纯 MoonBit 回调可以直接使用 `@mtc.from_verdicts` 或 `@mtc.from_scores({ "drift": Scalar("l2", 0.001, 0.002) })`。混用两类函数时先执行普通张量函数，再执行 `iteration_functions`，两组之间的名称也要唯一。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/comparator/script" @script,
}

supported_targets = "-all+native"
```

```moonbit
pub fn check_digits(
  path : String,
  runs : @mtc.RunResults,
) -> @mtc.AccuracyResults raise @mtc.InputError {
  let hooks = @script.open(
    postprocess={ path, function: "postprocess_outputs" },
    compare={ path, function: "compare_outputs" },
  )
  defer hooks.close()
  let stream = @mtc.multi_accuracy_stream(
    [],
    iteration_functions=[
      {
        name: "digits",
        evaluate: (left, a, right, b) => hooks.compare(left, a, right, b),
      },
    ],
  ).with_iteration_postprocess((name, row) => hooks.postprocess(name, row))
  ignore(stream.push(runs))
  stream.finish()
}
```
