# MoonTensorCheck workflows

[English](#english) · [简体中文](#简体中文)

## English

Run these examples from the repository root using [the native CLI](../README.md#quick-start). Choose fresh output paths for each run.

### Compare a directory of saved iterations

A regression run can produce more data than fits in RAM. Have Polygraphy write the results to a directory, or use the following example to split a small saved run. The two forms of `--runs` produce the same report.

```sh
moon run cmd/moontensorcheck -- data split examples/runs/three.json -o iterations --polygraphy
moon run cmd/moontensorcheck -- --runs iterations --validate --check-inf
moon run cmd/moontensorcheck -- --runs iterations --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
```

The example creates three JSON files starting at `0000000000.json`. Runner 1 passes two of three comparisons against runner 0 and meets the average limit. Omit `--polygraphy` to write native JSON. `data split` writes to an empty or new directory. Use `inspect data iterations --all` to review the directory.

`--runs` accepts several files and directories in argument order. It reads visible `*.json` files in each directory in lexical order. Keep runner names and positions consistent. Each file can contain one or more iterations. All samples have equal weight. `--fail-fast` stops before decoding later files after the first failure and cannot be combined with `--check-average`.

The [streaming API](../runs.mbt) accepts aligned batches from any source. Call `accuracy_stream`, `validation_stream` or `inspection_stream`, pass each batch to `push` and stop if it returns false. Pass `more=true` when later batches are pending. Call `finish` once for the combined report. On error, discard the stream. [Peak memory](../benchmarks/README.md#iteration-directories) depends on the largest decoded batch, retained diagnostics and the [file index](INDEXED_RUNS.md#english).

### Change thresholds without loading tensors

Save scores for runners 0 and 1. Initially both pass in every iteration under a maximum L2 of 0.3. Then lower the limit to 0.1 and evaluate the average across samples.

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.3 --save-accuracy-results l2.json --json
moon run cmd/moontensorcheck -- check accuracy l2.json --metric l2 --threshold 0.1 --check-average --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --atol 0.3 --save-accuracy-results errors.json
moon run cmd/moontensorcheck -- check accuracy errors.json --check-error-stat median --atol-for scores 0.15 --json
```

One iteration now exceeds 0.1, but the average of about 0.0833 passes. Use `--per-sample` to switch back. The last two commands save elementwise results and recheck the median for `scores`. The overlay keeps the previous settings for other outputs.

`--save-accuracy-results` creates a Polygraphy `AccuracyResults` file. `check accuracy` also reads the native `--runs ... --json` report. Use `--metric` or `--check-error-stat` for one comparison. Use [`--compare`](MULTI_COMPARE.md#english) to save or recheck multiple criteria in a single command. Raw outputs are still required to change quantile levels, rerank predictions or recover elementwise mismatches. See the [format notes](PORTING.md#saved-accuracy).

### Generate and reuse inputs

Use [metadata](../examples/inputs/metadata.json) to generate three batches for a token model. Set the shared `batch` dimension to 3, draw token IDs in the inclusive interval 0–30 and keep `scale` fixed. Then reuse the same inputs for a [second runner](../examples/inputs/target.json) that expects `ids` as int64 and `scale` as float16.

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o feeds.json --iters 3 --dim batch 3 --val-range '[0,1]' 'tokens:[0,30]' --values scale 1.25 --seed 42 --polygraphy
moon run cmd/moontensorcheck -- data check examples/inputs/metadata.json feeds.json
moon run cmd/moontensorcheck -- data metadata feeds.json --iteration 0 -o actual-spec.json
moon run cmd/moontensorcheck -- data adapt examples/inputs/target.json feeds.json --map ids tokens --cast -o adapted.json
moon run cmd/moontensorcheck -- data check examples/inputs/target.json adapted.json
moon run cmd/moontensorcheck -- data generate actual-spec.json -o batches --iterations 3 --stream --data-loader-backend-module torch
moon run cmd/moontensorcheck -- data check actual-spec.json batches
```

The three checks print `PASS inputs=3`. Use `--stream` to generate one file per iteration. A generated `feeds.json` in Polygraphy format can be read with `polygraphy.json.load_json`. A saved specification records shapes and types. Repeat the same seed, ranges and constants to regenerate the original values.

Use `--val-range '[0,1]' 'scores:0:[-3.5,2]'` to set a default interval and an override for the input named `scores:0`. The older `--range` and `--range-for` forms still work. Define each range once. Use `--iters` or `--iterations` to set the number of samples.

Both samplers run in MoonBit. The first command uses NumPy draw order and the second generator uses PyTorch CPU draw order. Use `--data-loader-backend-module numpy` (default) to scale floats to a custom interval. With `torch`, integer bounds are inclusive and floats always use [0, 1), as in Polygraphy 0.53.6 with PyTorch 2.16. Specify `--values` for constant tensors in either mode. To reproduce a run, keep the same metadata order, backend and seed, or load the recorded inputs.

Specify a complete shape with `--shape NAME 2,4`. A dimension can be fixed, dynamic (`-1` or `null`), or a shared symbol. For an unspecified dynamic extent the generator prefers a supplied minimum, then a maximum, then one. `--transpose pixels 0,2,3,1` converts NCHW to NHWC. `--reshape` preserves the row-major value sequence and can infer one unknown dimension. [Input contracts](PORTING.md#input-metadata-and-replay) describe conversion checks.

### Inspect inputs and saved scores

A teammate sends a directory of test inputs and a saved comparison. Inspect them on a CPU without rerunning either model. The first and third commands below create examples of these two artifacts.

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o sample-inputs --iterations 3 --dim batch 3 --seed 42 --stream --polygraphy
moon run cmd/moontensorcheck -- inspect data sample-inputs -a -n 2 --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --save-accuracy-results saved-l2.json
moon run cmd/moontensorcheck -- inspect data saved-l2.json --all
moon run cmd/moontensorcheck -- inspect data saved-l2.json --json
```

The first inspection shows three inputs with up to two values per tensor. In the saved comparison, `scores` fails at iteration 1 with L2 of 0.25. Two of three iterations match. The average L2 of 0.0833 passes the saved limit of 0.1. The final JSON shows just the first iteration for each pair. Counts and averages still cover all iterations.

- Pass a directory of visible `*.json` files containing either feeds or run matrices. Files are read in lexical order. A feed can be empty. Each batch is validated, including rows outside the preview. The inspector retains only requested summaries.
- `-a` shows all iterations. For tensors, `-s` previews the first 16 values in flat order, `-n N` selects a prefix and `-n -1` includes all values. Use `--line-width 60` to wrap the text preview or `--line-width -1` for one line. Histogram and value flags require actual tensors.
- A saved [accuracy report](PORTING.md#saved-accuracy) can contain multiple criteria. The inspector reports each one using its own bounds. Bare pass/fail records have no invented scores. Inspection exits with 0 when the file is valid, even if the comparison failed. Use `check accuracy` to set thresholds and gate a build.

In MoonBit, call `@mtc.data_inspector`, push each dataset and call `finish()` once. Use `@mtc.parse_accuracy` and `@mtc.inspect_accuracy` to examine saved comparisons. See the [input](../data_test.mbt) and [score](../accuracy_test.mbt) examples.

### Compare separate result files

An engineer has a reference export and a candidate captured one step at a time. The first three commands recreate these two sources from [the sample run](../examples/runs/three.json). The fourth compares them directly. The fifth checks a new threshold using just the saved scores.

```sh
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --runner 0 --polygraphy -o baseline.json
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --runner 1 -o fp16.json
moon run cmd/moontensorcheck -- data split fp16.json -o fp16-steps
moon run cmd/moontensorcheck -- run --load-outputs baseline.json fp16-steps --compare distance_metrics --l2-threshold 0.1 --check-average --save-accuracy-results distances.json --json
moon run cmd/moontensorcheck -- check accuracy distances.json --metric l2 --threshold 0.3 --per-sample --json
```

The L2 distance for `scores` is 0, 0.25 and 0. Its average passes 0.1 with two individually matching samples. Increasing the per-sample limit to 0.3 makes all three pass. The cosine check also passes. No model or Python installation is required for this replay.

| Goal | Command form |
| --- | --- |
| Read more samples for the same ordered runners | `--runs part1.json part2.json` |
| Compare different runners at the same sample index | `run --load-outputs reference.json candidate.json` |
| Add saved runners after a live one | `run MODEL.onnx --load-inputs feeds.json --load-outputs a.json b.json` |

- Put live models before variable-length options. Repeat `--load-outputs` for separate paths or use its alias `--load-results`. The live input and export aliases are `--load-input-data`, `--save-input-data` and `--save-results`.
- Each path contributes all its runners in order. A single tensor set, input list, NPY or NPZ file contributes one runner named after its path. A directory is one source. Visible JSON, NPY and NPZ files are processed in filename order. Use `--pair I J` to choose runner positions, starting with any live runners.
- All sources must have equal iteration counts. File boundaries can differ. Every source must keep its own runner names and order. Use `--validate` to check a single runner. Input generation, warm-up and raw input or output saving require a live model.
- Replay without a model reads aligned samples on demand. Peak memory includes one active batch per source, the file indexes and accumulated diagnostics. On early failure the CLI checks the tail of each active file and skips unopened files. A full pass is required to verify the entire collection.

## 简体中文

在仓库根目录用[原生命令行](../README.md#简体中文)运行以下示例。每次运行请选择新的输出路径。

### 逐轮比较保存结果

长时间回归测试的全部输出可能装不进内存。可以让 Polygraphy 直接把结果按轮写入目录，也可以先把一份小文件拆分，再核对两种读取方式的报告。

```sh
moon run cmd/moontensorcheck -- data split examples/runs/three.json -o iterations --polygraphy
moon run cmd/moontensorcheck -- --runs iterations --validate --check-inf
moon run cmd/moontensorcheck -- --runs iterations --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
```

示例会生成三个从 `0000000000.json` 开始编号的文件。运行器 1 和运行器 0 相比，三轮中有两轮通过，平均 L2 满足上限。省略 `--polygraphy` 即可输出原生 JSON。`data split` 的目标目录必须为空或尚未创建。用 `inspect data iterations --all` 查看整个目录。

`--runs` 可按传参顺序接收多个文件和目录。每个目录下按文件名字典序读取非隐藏的 `*.json` 文件。各文件中的运行器名称和位置要一致，每个文件可包含一轮或多轮，每轮权重相同。`--fail-fast` 在首次失败后跳过后续文件，不能与 `--check-average` 同用。

在 MoonBit 中用 `accuracy_stream`、`validation_stream` 或 `inspection_stream` 创建[流式比较器](../runs.mbt)，按批调用 `push`，返回 false 时停止。还有后续批次时传入 `more=true`。最后调用一次 `finish` 生成总报告。发生错误后应丢弃当前流。[峰值内存](../benchmarks/README.md#iteration-directories)取决于最大的解码批次、累计诊断信息及[文件索引](INDEXED_RUNS.md#简体中文)。

### 不读原始张量，重新设阈值

先按 L2 上限 0.3 比较运行器 0 和 1，三轮都通过。保存比较报告后，把上限收紧到 0.1，再按全部样本的平均 L2 复查。

```sh
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.3 --save-accuracy-results l2.json --json
moon run cmd/moontensorcheck -- check accuracy l2.json --metric l2 --threshold 0.1 --check-average --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --atol 0.3 --save-accuracy-results errors.json
moon run cmd/moontensorcheck -- check accuracy errors.json --check-error-stat median --atol-for scores 0.15 --json
```

现在有一轮超过 0.1，平均 L2 约为 0.0833，仍然通过。用 `--per-sample` 可以切回逐轮判定。最后两条命令先保存逐元素比较结果，再按中位数复查并单独调整 `scores` 的绝对容差。其他输出沿用原有容差。

`--save-accuracy-results` 创建 Polygraphy 的 `AccuracyResults` 文件。`check accuracy` 也能读取 `--runs ... --json` 输出的原生报告。多指标文件可用 `--metric` 或 `--check-error-stat` 选择一种，也可以用 [`--compare`](MULTI_COMPARE.md#简体中文) 一次保存或复查多项。更换分位点、重新排序或重算逐元素超差情况时需要原始张量。详见[格式说明](PORTING.md#saved-accuracy)。

### 生成并复用输入

根据[输入元数据](../examples/inputs/metadata.json)生成三轮输入。指定共享维度 `batch` 为 3，令 `tokens` 取 0 到 30 之间的整数，固定 `scale`。第二个运行器把 `tokens` 改名为 `ids`，同时要求 int64 的编号和 float16 的缩放值。用[目标元数据](../examples/inputs/target.json)转换并检查同一批数据。

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o feeds.json --iters 3 --dim batch 3 --val-range '[0,1]' 'tokens:[0,30]' --values scale 1.25 --seed 42 --polygraphy
moon run cmd/moontensorcheck -- data check examples/inputs/metadata.json feeds.json
moon run cmd/moontensorcheck -- data metadata feeds.json --iteration 0 -o actual-spec.json
moon run cmd/moontensorcheck -- data adapt examples/inputs/target.json feeds.json --map ids tokens --cast -o adapted.json
moon run cmd/moontensorcheck -- data check examples/inputs/target.json adapted.json
moon run cmd/moontensorcheck -- data generate actual-spec.json -o batches --iterations 3 --stream --data-loader-backend-module torch
moon run cmd/moontensorcheck -- data check actual-spec.json batches
```

三次校验都输出 `PASS inputs=3`。`--stream` 每轮写一个文件。用 `polygraphy.json.load_json` 可直接读取按 Polygraphy 格式写出的 `feeds.json`。元数据记录类型和形状。要重现相同数值，还需沿用种子、范围和常量。

用 `--val-range '[0,1]' 'scores:0:[-3.5,2]'` 设置默认区间，并单独覆盖名为 `scores:0` 的输入。仍可使用 `--range` 和 `--range-for`。每个范围只需指定一次。可用 `--iters` 或 `--iterations` 指定样本数。

两种采样方式都由 MoonBit 实现。上面的第一次生成按 NumPy 的顺序取值，第二次按 PyTorch CPU 的顺序取值。需要缩放浮点范围时，使用默认的 `--data-loader-backend-module numpy`。选择 `torch` 时整数上下界都可取到，浮点数始终落在 [0, 1)，与 Polygraphy 0.53.6 搭配 PyTorch 2.16 的行为一致。两种模式都能用 `--values` 指定常量。复现时请保持输入顺序、采样方式和种子一致，或直接读取保存的输入。

可用 `--shape NAME 2,4` 指定完整形状。维度可为固定数字、动态值（`-1` 或 `null`）或共享符号。动态维度未指定时依次采用下界、上界、1。`--transpose pixels 0,2,3,1` 可把 NCHW 转成 NHWC。`--reshape` 保持行优先顺序，至多推断一个未知维度。详见[输入约束与复用](PORTING.md#input-metadata-and-replay)。

### 查看输入和已保存的精度报告

同事发来一个测试输入目录和一份精度报告时，可以在 CPU 上查看，无需重新运行模型。下面第 1 条和第 3 条命令分别生成这两份示例数据。

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o sample-inputs --iterations 3 --dim batch 3 --seed 42 --stream --polygraphy
moon run cmd/moontensorcheck -- inspect data sample-inputs -a -n 2 --json
moon run cmd/moontensorcheck -- --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --save-accuracy-results saved-l2.json
moon run cmd/moontensorcheck -- inspect data saved-l2.json --all
moon run cmd/moontensorcheck -- inspect data saved-l2.json --json
```

第一次查看会列出三轮输入，每个张量最多展示两个值。精度报告里，`scores` 在第 1 轮（从 0 编号）的 L2 为 0.25，超过阈值。三轮中有两轮匹配，平均 L2 为 0.0833，满足原来的 0.1 上限。最后一条命令的 JSON 只展示每对运行器的首轮详情，匹配数和平均值仍覆盖全部轮次。

- 目录读取可见的 `*.json` 文件，按文件名字典序处理。输入和运行结果需分目录保存。允许空输入。每个批次都会校验，包括预览省略的轮次。查看器只保留所需的摘要。
- `-a` 展示所有轮次。查看张量时，`-s` 默认按展平顺序预览前 16 个值，`-n N` 指定数量，`-n -1` 展示全部。用 `--line-width 60` 控制文本预览换行，`--line-width -1` 让每个张量的值占一行。直方图和数值预览需要实际张量。
- 一份[精度报告](PORTING.md#saved-accuracy)可以包含多个比较方法。查看时逐个使用保存的阈值，只记录了布尔判定的项目会原样展示。只要文件有效，查看命令就返回 0，即使其中有比较失败。若需用精度判定控制 CI 结果，请用 `check accuracy`。

MoonBit 调用方可以用 `@mtc.data_inspector` 逐批传入数据，最后调用一次 `finish()`。用 `@mtc.parse_accuracy` 和 `@mtc.inspect_accuracy` 查看已保存的比较结果。参见[输入示例](../data_test.mbt)和[精度示例](../accuracy_test.mbt)。

### 对齐独立结果文件

工程师手上有一份基准文件和一组逐轮保存的候选输出。前三条命令从[样例结果](../examples/runs/three.json)生成这两份数据，第四条直接按轮对齐比较，第五条只读分数文件复查新阈值。

```sh
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --runner 0 --polygraphy -o baseline.json
moon run cmd/moontensorcheck -- data convert examples/runs/three.json --runner 1 -o fp16.json
moon run cmd/moontensorcheck -- data split fp16.json -o fp16-steps
moon run cmd/moontensorcheck -- run --load-outputs baseline.json fp16-steps --compare distance_metrics --l2-threshold 0.1 --check-average --save-accuracy-results distances.json --json
moon run cmd/moontensorcheck -- check accuracy distances.json --metric l2 --threshold 0.3 --per-sample --json
```

三轮 `scores` 的 L2 距离依次是 0、0.25、0。两轮单独通过，均值也满足 0.1 的上限。把逐轮上限改为 0.3 后，三轮全部通过。余弦相似度同样通过。离线回放无需模型或 Python 环境。

| 目的 | 命令形式 |
| --- | --- |
| 给同一组有序运行器追加样本 | `--runs part1.json part2.json` |
| 按轮对齐不同运行器 | `run --load-outputs reference.json candidate.json` |
| 在实时运行器后追加保存的运行器 | `run MODEL.onnx --load-inputs feeds.json --load-outputs a.json b.json` |

- 模型路径放在变长选项之前。可以重复使用 `--load-outputs`，也可以用别名 `--load-results`。推理输入和导出选项还支持 `--load-input-data`、`--save-input-data`、`--save-results`。
- 每个路径按原顺序提供全部运行器。单份张量、输入列表、NPY 或 NPZ 文件各提供一个以路径命名的运行器。一个目录算一个来源，其中可见的 JSON、NPY、NPZ 文件按文件名排序。用 `--pair I J` 指定运行器位置，实时运行器排在前面。
- 来源之间允许分批位置不同，总轮数必须一致。每个来源内部的运行器名称和顺序也必须固定。单个运行器可以用 `--validate` 校验。生成输入、预热、保存原始输入或输出需要实时模型。
- 没有模型时会按需读取对齐的样本。内存占用包括各来源的一个活动批次、文件索引和累计诊断信息。提前停止时会校验每个当前文件的剩余内容，跳过尚未打开的文件。若要验证整个目录，需完整跑完所有轮次。
