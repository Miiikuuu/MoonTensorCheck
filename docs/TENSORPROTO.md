# ONNX TensorProto

[English](#english) · [简体中文](#简体中文)

## English

Use a standalone ONNX `TensorProto` (`.pb`) to exchange a single tensor with ONNX or replay a saved model test. File conversion, inspection and comparison work without Python or a model runtime.

### Convert one tensor

Run from the repository root with fresh destinations. Select the 2 × 2 `conv` output, inspect the four numbers, convert to NPZ and compare. The last command should exit with code 0.

```sh
moon run cmd/moontensorcheck -- convert examples/layers/fp32.json conv.pb --name conv
moon run cmd/moontensorcheck -- inspect data conv.pb --show-values --json
moon run cmd/moontensorcheck -- data convert conv.pb -o conv.npz
moon run cmd/moontensorcheck -- conv.pb conv.npz --atol 0 --rtol 0 --json
```

An embedded tensor name wins. An unnamed tensor uses `array` by default. In `convert`, `--name` supplies a missing name or selects an existing tensor. Use NPZ or JSON for several tensors. Generic iteration directories skip `.pb` files to avoid reading inputs and outputs as successive samples.

### Replay a named input and output

After [setting up ONNX Runtime](BACKENDS.md#set-up-onnx-runtime), use a model with one named input and one named reference output. Replace `target/case` with its directory. `--pair 1 0` puts the saved reference first and the live result second. The absolute tolerance is 0.0001. For a real test directory see the [MNIST integration](../examples/integrations/onnxruntime-mnist/README.md#english).

```sh
moon run cmd/moontensorcheck -- run target/case/model.onnx --threads 1 --stream --load-inputs target/case/test_data_set_0/input_0.pb --load-outputs target/case/test_data_set_0/output_0.pb --pair 1 0 --atol 1e-4 --rtol 0 --json
```

### Import a model test directory

The model directory contains `model.onnx` and numbered `test_data_set_N` subdirectories. Replace `target/case` with that directory and use a fresh destination for each import. When using the built CLI, replace `moon run cmd/moontensorcheck --` with the executable path.

```sh
moon run cmd/moontensorcheck -- data import-onnx target/case -o target/replay --model target/case/model.onnx --polygraphy
moon run cmd/moontensorcheck -- run target/case/model.onnx --threads 1 --stream --load-inputs target/replay/inputs --load-outputs target/replay/expected --pair 1 0 --atol 1e-4 --rtol 0 --json
```

- Pass one case or the parent of several cases. Each `input_N.pb` belongs to its case's feed. Optional `output_N.pb` files form the reference runner `expected`. For input-only suites omit `--load-outputs` and `--pair`, and use `--validate`. All cases must agree on whether references are present.
- Cases and files sort by **number**, so 2 precedes 10. `manifest.json` maps each original case to an iteration. The importer reads one case at a time and publishes the directory after all files pass. It rejects duplicates such as `input_1.pb` and `input_01.pb`, nonregular tensor files and symlinks used as cases.
- Without `--model`, each tensor must be named. With it, anonymous tensors use the zero-based port index after excluding input initializers. Names in the files take precedence. The importer checks names, dtypes, ranks, fixed extents and shared symbols, including symbols shared by inputs and outputs. It requires known ranks for the ports being checked. A graph with no external inputs can use output-only cases.
- `--polygraphy` writes directories readable by `StreamingDataLoader` and `RunResults.load_streaming`. Omit it for native JSON. Both formats support streamed comparison. Importing alone needs neither a Python interpreter nor an inference provider.

[Tests with ONNX 1.24.0](../tests/backends/test_onnx_cases.py) read 17 numeric model suites back through Polygraphy. Of those, 15 also run with ONNX Runtime 1.32.0 on CPU. The other two need a preview training operator. Six additional string suites exercise rejection.

### Export an ONNX test directory

Use the two directories from the previous example. `target/restored` must be new. Its `model.onnx` and `test_data_set_0/input_0.pb`, `test_data_set_0/output_0.pb`, … can be used with ONNX Runtime’s own [test helper](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/tools/python/ort_test_dir_utils.py#L194-L270).

```sh
moon run cmd/moontensorcheck -- data export-onnx target/replay/inputs --expected target/replay/expected --model target/case/model.onnx --copy-model -o target/restored
```

- Feed an input file or iteration directory. Add `--expected FILE_OR_DIR` for aligned reference outputs. To select one column of a multi-runner result add `--runner I` (zero-based). A zero-input model needs reference outputs. Feed and result counts must match, even when the files have different batch boundaries.
- Port numbers follow model order with `--model`, otherwise the stored order. Tensor names stay inside the protobuf. Cases get consecutive numbers starting at zero. The interchange preserves tensor values in the declared storage type. It omits runner names, runtimes and original case numbers.
- `--model` checks the contract without copying weights. Only `--copy-model` includes the supplied file as `model.onnx`. The model must be self-contained to copy. No external weights are opened. A failed export leaves the source and any existing destination intact.

[Conversion benchmarks](../benchmarks/README.md#onnx-test-directory-conversion) measure import and export latency and peak process memory with fixed-size inputs and growing case counts.

### Verify the MNIST run

Finish the [original integration](../examples/integrations/onnxruntime-mnist/README.md#run-on-linux-x86-64), keep the absolute `RUN` path and return to this checkout. Use Python 3.11 or newer for this [offline verification script](../examples/integrations/onnxruntime-mnist/verify_native.py) and configure the native ONNX Runtime library. The published v0.23.0 CLI can create the original reports. The replay commands require the development version with `data import-onnx`.

```sh
moon build --release cmd/moontensorcheck
CLI=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python3 examples/integrations/onnxruntime-mnist/verify_native.py --mtc "$CLI" --run "$RUN" --output target/mnist-replay
```

Each reference must match its saved NPZ file exactly. Live CPU inference must pass all 110 logits at the original tolerance. Compare per-case errors in `summary.json`. CPU and runtime differences can affect the last digits. A successful verification also requires exit 1 for the deliberately changed logit at `[0,3]`. Inspect both SVGs and the failing report in `control/`.

To check compatibility with the unmodified upstream helper, keep the integration's `PY` interpreter and its verified cache next to `RUN`. The [round-trip check](../examples/integrations/onnxruntime-mnist/verify_roundtrip.py) uses only that cache, the existing run and the development CLI. It verifies the original Python files and model by SHA-256, restores each suite through both JSON formats in a temporary directory and invokes the original `run_test_dir()`. Each route should report 11 passes and 22 byte-identical tensors.

```sh
"$PY" -I -B examples/integrations/onnxruntime-mnist/verify_roundtrip.py --mtc "$CLI" --run "$RUN"
```

With `polygraphy==0.53.6` also installed, append `--compare-polygraphy` to verify the streamed references against the saved NPZ files and run all cases through Polygraphy’s CPU runner. Each `matches_recording` field reports whether the live scores equal the original candidate bytes. The numerical check uses the same absolute tolerance of 0.0001.

### Keep integer bits in MoonBit

Import the two packages in `moon.pkg` and call the functions in a `.mbt` file. The packed API preserves all 64 integer bits. CLI tensor operations and `unpack()` use Double and reject magnitudes above 2⁵³ − 1.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/backend/onnx",
}
```

```moonbit
pub fn normalize_tensor(data : Bytes) -> Bytes raise @mtc.InputError {
  let tensor = @onnx.load_tensor(data, fallback_name="scores")
  @onnx.save_tensor(tensor)
}
```

The reader accepts dense inline data in `raw_data` or typed repeated fields for bool, signed and unsigned 8/16/32/64-bit integers, float16, bfloat16, float32 and float64. It rejects noncanonical Boolean bytes, ambiguous data fields, external payloads and segments. The writer uses little-endian `raw_data`. It keeps the tensor name, type, shape and payload, and drops optional annotations. An ONNX model or TensorFlow graph is a different message even if the extension is `.pb`.

## 简体中文

一个 ONNX `TensorProto` 文件（`.pb`）保存一个张量。可直接读取 ONNX 的测试数据，或把已有输出交给其他工具。文件转换、查看和比较均不依赖 Python 或模型运行时。

### 转换一个张量

在仓库根目录使用尚未存在的输出文件。先选择形状为 2 × 2 的 `conv` 层，查看四个数值，再转为 NPZ 做零容差对比。最后一条命令应返回 0。

```sh
moon run cmd/moontensorcheck -- convert examples/layers/fp32.json conv.pb --name conv
moon run cmd/moontensorcheck -- inspect data conv.pb --show-values --json
moon run cmd/moontensorcheck -- data convert conv.pb -o conv.npz
moon run cmd/moontensorcheck -- conv.pb conv.npz --atol 0 --rtol 0 --json
```

优先使用文件中的张量名。匿名张量的默认名称为 `array`。使用 `convert` 时，`--name` 可为匿名张量命名，或从多个张量中选择一个已有名称。需要保存多个张量时使用 NPZ 或 JSON。通用迭代目录会跳过 `.pb`，避免把同一组输入和预期输出误当作连续两轮样本。

### 回放一个具名输入和预期输出

[配置 ONNX Runtime](BACKENDS.md#set-up-onnx-runtime) 后，将 `target/case` 换成模型目录，再执行以下命令。测试用例应包含一个具名输入和一个具名预期输出。`--pair 1 0` 把保存的结果作为参考值，把现场推理结果作为待测值。绝对容差为 0.0001。实际用例可参考 [MNIST 接入](../examples/integrations/onnxruntime-mnist/README.md#简体中文)。

```sh
moon run cmd/moontensorcheck -- run target/case/model.onnx --threads 1 --stream --load-inputs target/case/test_data_set_0/input_0.pb --load-outputs target/case/test_data_set_0/output_0.pb --pair 1 0 --atol 1e-4 --rtol 0 --json
```

### 导入模型测试目录

假设模型目录中有 `model.onnx` 和多个 `test_data_set_N` 子目录。将 `target/case` 换成模型目录，每次导入都使用新目录。使用独立可执行文件时，将 `moon run cmd/moontensorcheck --` 换成可执行文件路径。

```sh
moon run cmd/moontensorcheck -- data import-onnx target/case -o target/replay --model target/case/model.onnx --polygraphy
moon run cmd/moontensorcheck -- run target/case/model.onnx --threads 1 --stream --load-inputs target/replay/inputs --load-outputs target/replay/expected --pair 1 0 --atol 1e-4 --rtol 0 --json
```

- 可以传入一个测试用例，也可以传入包含多组用例的目录。每组的所有 `input_N.pb` 组成一轮输入。可选的 `output_N.pb` 构成名为 `expected` 的参考结果。各组必须都带参考结果或都不带。只有输入时去掉 `--load-outputs` 和 `--pair`，改用 `--validate`。
- 按数字排序，2 排在 10 前面。`manifest.json` 记录用例与轮次的对应关系。导入时逐组读取，全部检查通过后才生成最终目录。`input_1.pb` 和 `input_01.pb` 等重复编号、非常规张量文件和指向用例的符号链接会被拒绝。
- 未指定 `--model` 时，每个张量都需要名称。指定模型后，匿名张量按从零开始的端口编号绑定，输入侧跳过初始化器。文件中的名称优先。导入时检查名称、数据类型、秩、固定维度及跨输入输出共享的符号维度。待检查的端口需有已知的秩。没有外部输入的模型可以只有预期输出。
- `--polygraphy` 生成可由 `StreamingDataLoader` 和 `RunResults.load_streaming` 直接读取的目录。省略时使用原生 JSON。两种格式都支持流式比较。单独导入数据无需 Python 或推理后端。

[ONNX 1.24.0 自带用例测试](../tests/backends/test_onnx_cases.py)中，17 组数值数据通过 Polygraphy 读回校验，其中 15 组在 ONNX Runtime 1.32.0 CPU 上完成推理对比。其余两组依赖预览版训练算子。另有 6 组字符串数据用于验证不支持的类型会被明确拒绝。

### 导出 ONNX 测试目录

复用上一节生成的两个目录。目标 `target/restored` 必须尚未存在。导出的 `model.onnx` 和 `test_data_set_0/input_0.pb`、`test_data_set_0/output_0.pb` 等文件可直接交给 ONNX Runtime 的[测试工具](https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/tools/python/ort_test_dir_utils.py#L194-L270)。

```sh
moon run cmd/moontensorcheck -- data export-onnx target/replay/inputs --expected target/replay/expected --model target/case/model.onnx --copy-model -o target/restored
```

- 输入可以是一个文件或一个迭代目录。使用 `--expected 文件或目录` 提供逐轮对应的参考输出。多运行器结果用 `--runner I` 选择从零开始的列号。无输入模型需要参考输出。两侧文件分批方式可以不同，总轮数必须一致。
- 指定 `--model` 时按模型端口顺序编号，否则保留文件内顺序。张量名只写入 protobuf 内部。用例从零开始连续编号。导出时按声明的存储类型保留张量数值，省略运行器名、耗时和原用例编号。
- `--model` 校验接口，不复制权重。只有指定 `--copy-model` 才会将模型文件原样复制为 `model.onnx`，且仅接受权重内嵌的模型。导出不会打开引用的外置权重文件。失败时源数据和已有的目标目录保持不变。

[转换基准](../benchmarks/README.md#onnx-测试目录转换)固定单个张量大小，增加用例数量，分别记录导入和导出的耗时及进程峰值内存。

### 复核 MNIST 接入结果

先按[原接入说明](../examples/integrations/onnxruntime-mnist/README.md#在-linux-x86-64-上运行)跑完示例，保留 `RUN` 绝对路径，再回到当前仓库。使用 Python 3.11 或更新版本运行[离线复核脚本](../examples/integrations/onnxruntime-mnist/verify_native.py)，并配置本机 ONNX Runtime 动态库。正式版 v0.23.0 可生成原始报告。下列回放步骤需要支持 `data import-onnx` 的开发版本。

```sh
moon build --release cmd/moontensorcheck
CLI=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python3 examples/integrations/onnxruntime-mnist/verify_native.py --mtc "$CLI" --run "$RUN" --output target/mnist-replay
```

每份参考输出必须和保存的 NPZ 文件完全一致。现场 CPU 推理的 110 个分数都要通过原容差检查。可在 `summary.json` 中逐组查看误差，处理器和运行时差异可能影响末位。复核还要求故意改动的 `[0,3]` 位置触发退出码 1。两张 SVG 和失败报告保存在 `control/`。

要用未经修改的上游工具验证兼容性，请保留原接入步骤的 `PY` 解释器和与 `RUN` 同级的下载缓存。[往返检查脚本](../examples/integrations/onnxruntime-mnist/verify_roundtrip.py)只使用本地缓存、已有运行目录和开发版 CLI。它先校验原始 Python 文件和模型的 SHA-256，再通过两种 JSON 格式在临时目录中重建测试集，调用原版 `run_test_dir()`。两条路径各应通过 11 个用例，22 个张量的数据逐字节相同。

```sh
"$PY" -I -B examples/integrations/onnxruntime-mnist/verify_roundtrip.py --mtc "$CLI" --run "$RUN"
```

如果已安装 `polygraphy==0.53.6`，可追加 `--compare-polygraphy` 逐轮核对参考值与保存的 NPZ 文件，并用 Polygraphy 的 CPU 运行器执行全部用例。`matches_recording` 表示当前分数与原始待测结果是否逐字节一致。数值检查沿用 0.0001 的绝对容差。

### 在 MoonBit 中保留整数位

将两条包导入写入 `moon.pkg`，在 `.mbt` 文件中调用以下函数。打包接口可保留整数的全部 64 位。命令行处理数值和 `unpack()` 使用 Double，整数绝对值超过 2⁵³ − 1 时会报错。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/backend/onnx",
}
```

```moonbit
pub fn normalize_tensor(data : Bytes) -> Bytes raise @mtc.InputError {
  let tensor = @onnx.load_tensor(data, fallback_name="scores")
  @onnx.save_tensor(tensor)
}
```

支持内嵌的稠密数据，包括 `raw_data` 和按类型存储的重复字段。支持 bool、有符号和无符号 8/16/32/64 位整数、float16、bfloat16、float32 和 float64。非规范布尔字节、冲突的数据字段、外置数据和分段张量会被拒绝。写出时使用小端 `raw_data`，保留名称、类型、形状和数值，省略可选的注释。扩展名为 `.pb` 的 ONNX 模型或 TensorFlow 计算图采用不同的消息格式。
