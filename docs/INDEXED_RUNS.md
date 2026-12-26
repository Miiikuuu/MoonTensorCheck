# Reading large input and run files

[English](#english) · [简体中文](#简体中文)

## English

### Compare the same run as a file and a directory

A regression job has saved many iterations from several runners in one JSON file. Use `--runs` to compare them directly. The native CLI indexes large MoonTensorCheck and NumPy-backed Polygraphy files automatically. No conversion is required.

Start at the repository root. Use a new or empty `target/iterations` directory. The [small example](../examples/runs/three.json) demonstrates the workflow. The last command uses the index even on this small file.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
reader=_build/native/release/build/examples/runs/read/read.exe
mkdir -p target
$cli --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
$cli data split examples/runs/three.json -o target/iterations --polygraphy
$cli --runs target/iterations --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
$cli inspect data target/iterations --all --num-items 2 --json
$reader examples/runs/three.json 1
```

The two comparisons produce identical reports. Two of three iterations match, and the average L2 error is about 0.0833, below 0.1. Inspection shows all nine runner/iteration combinations. The last command reads only iteration 1, the second sample from each of the three runners.

### Replay a single file of inputs

Use `cli` and `reader` from the previous example. This generates a Polygraphy list of 512 input dictionaries with a shared batch dimension. Use fresh output paths.

```sh
$cli data generate examples/inputs/metadata.json --iterations 512 --dim batch 8 --seed 42 --values scale 1.25 --polygraphy -o target/feeds.json
$cli data check examples/inputs/metadata.json target/feeds.json
$cli inspect data target/feeds.json -n 3 --json
$reader target/feeds.json 511
$cli data convert target/feeds.json --iteration 511 -o target/last.npz
```

The check prints `PASS inputs=512`. Inspection counts all 512 samples and previews the first. The reader loads only sample 511. The final command validates the file before exporting the last sample, including eight rows of four token IDs and a scalar `scale` of 1.25.

The native `open_data_index` accepts an input list, a native `{"inputs":[...]}` document or a run matrix. A read preserves the `Inputs` or `Runs` variant. Empty feed dictionaries are supported for models without inputs. `open_index` remains available for callers that require run results. For model replay, pass the same file to [`run --stream --load-inputs`](BACKENDS.md#english). See [input checks](../tests/test_indexed_feeds.py) and [ONNX Runtime replay](../tests/backends/test_onnxrt.py).

### Choose what to retain

- **All iterations checked.** `--runs`, `inspect data`, `data check`, `data split`, `data metadata`, `data convert --iteration` and [TensorRT measurements](TRT_TENSOR_INFO.md#english) validate the selected run file, including rows omitted from the report. `--fail-fast` stops comparisons after the first failure and skips later files. A malformed tail in the active file still produces exit code 2. A failed indexed split removes the files it created.
- **Random access.** The native [reader](../json/reader/pkg.generated.mbti) scans the envelope and stores offsets. `read(i)` validates only the requested payloads. To group small iterations, call `read(i, max_iterations=128)` and advance by the returned `iteration_count()`. Keep the file unchanged and call `close()` when finished. See the [executable example](../examples/runs/read/main.mbt).
- **In-memory batches.** The portable `@mtc.inspection_stream` accepts validated runs from any source. Use `push` and `finish` as in [the stream test](../runs_test.mbt). By default the summary retains the first sample of each runner and counts all iterations.

### Memory limits

The CLI considers single files from 256 KiB and multi-file batches from 4 MiB per file. The first 128 KiB must contain a top-level array opening, an initial `"inputs"` array field or the `"runners"` or `"lst"` key. It scans 128 KiB blocks and keeps an offset and length for each runner and iteration. A batch holds up to 128 adjacent iterations within a 128 KiB encoded data budget, or one larger aligned iteration. A single large tensor still needs to fit in memory together with its decoding and comparison buffers. Reports, requested previews and the index grow with the number of samples.

Small files, unrecognized envelopes and unrelated objects at the same depth as iteration records use the ordinary full-file decoder. Converting a whole file, concatenating or joining runs, and calling `parse_data_bytes` or `parse_runs_bytes` also materialize results. Use `run --stream` to compare a live model with a saved matrix via `--load-outputs`. Cached inference retains its results.

See [time and peak RSS](../benchmarks/README.md#iteration-directories) and [cross-format tests](../tests/test_indexed_runs.py). The reader works on regular files. It does not modify them or create a sidecar index.

## 简体中文

### 用整文件和分轮目录比较同一组结果

回归任务可能把多个运行器的多轮结果保存在一个 JSON 文件中。直接用 `--runs` 比较即可。原生命令行会自动为较大的 MoonTensorCheck 和 NumPy 版 Polygraphy 结果文件建立索引，无需预先转换。

在仓库根目录执行，使用新的或空的 `target/iterations` 目录。[小型示例](../examples/runs/three.json)用于演示流程。最后一条命令对这个小文件也会使用索引。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
reader=_build/native/release/build/examples/runs/read/read.exe
mkdir -p target
$cli --runs examples/runs/three.json --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
$cli data split examples/runs/three.json -o target/iterations --polygraphy
$cli --runs target/iterations --pair 0 1 --metric l2 --threshold 0.1 --check-average --json
$cli inspect data target/iterations --all --num-items 2 --json
$reader examples/runs/three.json 1
```

两次比较应生成相同的报告。三轮中两轮通过，平均 L2 误差约为 0.0833，低于 0.1。数据检查会列出三个运行器各三轮，共九项结果。最后一条命令仅读取第 1 轮，即每个运行器的第二个样本。

### 回放单个输入文件

沿用上一节的 `cli` 和 `reader`。下面生成一份 Polygraphy 格式的输入列表，共 512 轮，每轮使用相同的批大小。请使用新的输出路径。

```sh
$cli data generate examples/inputs/metadata.json --iterations 512 --dim batch 8 --seed 42 --values scale 1.25 --polygraphy -o target/feeds.json
$cli data check examples/inputs/metadata.json target/feeds.json
$cli inspect data target/feeds.json -n 3 --json
$reader target/feeds.json 511
$cli data convert target/feeds.json --iteration 511 -o target/last.npz
```

校验输出 `PASS inputs=512`。查看时统计全部 512 轮，只预览首轮。读取示例仅解码第 511 轮。最后一条命令会先校验整个文件，再导出最后一轮，其中有 8 行、每行 4 个词元编号，以及值为 1.25 的标量 `scale`。

原生 `open_data_index` 支持输入列表、原生 `{"inputs":[...]}` 文件和运行结果矩阵，读取结果保留 `Inputs` 或 `Runs` 类型。没有输入的模型可以使用空字典。只读运行结果时仍可用 `open_index`。模型回放时，把同一个文件传给 [`run --stream --load-inputs`](BACKENDS.md#简体中文)。参见[输入校验测试](../tests/test_indexed_feeds.py)和 [ONNX Runtime 回放测试](../tests/backends/test_onnxrt.py)。

### 选择读取方式

- **检查全部轮次。** `--runs`、`inspect data`、`data check`、`data split`、`data metadata`、`data convert --iteration` 和 [TensorRT 实测标注](TRT_TENSOR_INFO.md#简体中文)都会校验所选的整个结果文件，包括报告中省略的轮次。`--fail-fast` 在首个失败后停止比较、跳过后续文件。当前文件末尾若有损坏，仍返回退出码 2。按索引拆分失败时会清理本次创建的文件。
- **按位置读取。** 原生[读取器](../json/reader/pkg.generated.mbti)扫描外层结构并记录偏移。`read(i)` 只校验请求的轮次。需要批量读取时，用 `read(i, max_iterations=128)`，按返回结果的 `iteration_count()` 推进。读取期间保持文件不变，结束后调用 `close()`。参见[可执行示例](../examples/runs/read/main.mbt)。
- **处理内存中的批次。** 跨平台的 `@mtc.inspection_stream` 接受任意来源的已验证运行结果。按[测试示例](../runs_test.mbt)调用 `push` 和 `finish`。默认保留每个运行器的首轮统计，并累计所有轮次。

### 内存边界

单个文件达到 256 KiB 时尝试建索引，多文件批次对每个文件使用 4 MiB 的门槛。索引会在开头 128 KiB 内识别顶层数组、作为首字段的 `"inputs"` 数组，或 `"runners"`、`"lst"` 键，以 128 KiB 为单位扫描，记录各运行器每轮的偏移和长度。每批在 128 KiB 编码数据预算内最多合并 128 轮。若单轮更大，则一次读取各运行器对齐后的一整轮。内存仍需容纳单轮张量及解码、比较缓冲区。报告、用户请求的预览和索引也会随样本数量增长。

小文件、无法识别的外层结构或与轮次记录处于同一深度的额外对象会走完整文件解码。整份转换、串联或合并结果，以及直接调用 `parse_data_bytes` 或 `parse_runs_bytes` 时，也会保留完整结果。用 `run --stream` 配合 `--load-outputs` 可将模型的实时输出与已保存的矩阵逐轮比较。缓存推理会保留运行结果。

参见[时间与峰值内存](../benchmarks/README.md#iteration-directories)和[跨格式测试](../tests/test_indexed_runs.py)。读取器仅操作普通文件，不修改原始数据，也不会额外写入索引文件。
