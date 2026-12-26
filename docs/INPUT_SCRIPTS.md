# Python input loaders

[English](#english) · [简体中文](#简体中文)

## English

Use a trusted preprocessing function when synthetic inputs miss a real failure. `--data-loader-script FILE.py[:FUNC]` calls the zero-argument function once. It defaults to `load_data`. Return an iterable of dictionaries or yield one dictionary per iteration. Each entry maps a model input name to a dense numeric or Boolean NumPy array.

**Only use scripts you trust.** Importing a Python file runs its top-level code with your permissions. The command starts a separate interpreter on Linux, using `MTC_PYTHON` or `python` on PATH with NumPy installed. It makes sibling modules importable, directs loader logs to stderr and transfers tensors in binary. Generating a [replay script](TEMPLATES.md#replay-a-run-command) does not import the loader.

### Save inputs without a model

Run from the repository root with unused destinations. The [example loader](../examples/inputs/load_data.py) has two functions. `tokens()` yields integer token IDs, a Boolean mask and a scalar scale. The two batches have two rows and one row. The following commands validate the names, types and shapes against [metadata](../examples/inputs/metadata.json) and print `PASS inputs=2`.

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o token-feeds.json --data-loader-script examples/inputs/load_data.py:tokens --polygraphy
moon run cmd/moontensorcheck -- data check examples/inputs/metadata.json token-feeds.json
```

### Compare model outputs

Set up [ONNX Runtime](BACKENDS.md#set-up-onnx-runtime). The default `load_data()` supplies three FP32 batches of shape `[1,2]`, `[3,2]` and `[2,2]`. First lint the model. Then save the original inputs and outputs while checking for NaNs. Replay them in a fresh process. Both comparisons should match all three rows of results.

```sh
python examples/onnxrt/generate.py target/input_scripts-demo
moon run cmd/moontensorcheck -- check lint target/input_scripts-demo/baseline.onnx --data-loader-script examples/inputs/load_data.py --threads 1 --json
moon run cmd/moontensorcheck -- run target/input_scripts-demo/baseline.onnx --name recorded --threads 1 --data-loader-script examples/inputs/load_data.py --stream --save-inputs target/input_scripts-demo/inputs --save-outputs target/input_scripts-demo/golden --validate --json
moon run cmd/moontensorcheck -- run target/input_scripts-demo/baseline.onnx --name replay --threads 1 --load-inputs target/input_scripts-demo/inputs --load-outputs target/input_scripts-demo/golden --use-subprocess --validate --compare simple l2 --json
```

- Select exactly one source. A loader cannot be combined with `--load-inputs`, generation flags or `check lint --static`. A loader yielding no samples is an input error. A model with no inputs can receive one empty dictionary per iteration.
- Cached inference materializes inputs for reuse across runners. With `--stream`, the CLI reads one sample ahead to align iterations, so a generator can yield one extra sample before `--fail-fast` stops. Already saved rows stay on disk. [Process isolation](BACKENDS.md#isolate-model-processes) shares a temporary copy across workers.
- `convert --int8` can [calibrate from a script](CALIBRATION.md#inputs-and-constraints). When `run` builds an INT8 engine and uses the same script for inference, it snapshots the inputs first. The builder and runners then read identical values. An explicit `--calibration-data` keeps calibration separate from inference.
- The optional [native library](../data/script/pkg.generated.mbti) pulls one sample per `next()`. Use `collect(metadata=contract)` to validate and cache the remaining samples. `open` accepts a custom `function`, `interpreter` and `timeout_ms`. The default 120-second limit applies separately to startup and each sample.

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/data/script" @loader,
}

supported_targets = "-all+native"
```

```moonbit
pub fn first_feed(path : String) -> @mtc.Tensors? raise @mtc.InputError {
  let stream = @loader.open(path)
  defer stream.close()
  stream.next()
}
```

## 简体中文

当随机输入无法复现真实问题时，可以直接使用已有的预处理函数。`--data-loader-script FILE.py[:FUNC]` 调用一次无参函数，默认名为 `load_data`。函数可返回由字典组成的可迭代对象，也可逐轮 `yield` 一个字典。键是模型输入名，值是数值或布尔类型的稠密 NumPy 数组。

**只使用可信脚本。** 导入 Python 文件会以你的权限执行顶层代码。Linux 下使用安装了 NumPy 的独立解释器，优先选 `MTC_PYTHON`，否则在 PATH 中查找 `python`。脚本可以导入同目录的模块，日志写到标准错误，张量以二进制传输。生成[回放脚本](TEMPLATES.md#回放运行命令)时不会导入加载器。

### 不加载模型，先保存输入

从仓库根目录执行命令，使用尚未占用的输出路径。[示例脚本](../examples/inputs/load_data.py)提供两个函数。`tokens()` 生成整数词元编号、布尔掩码和标量系数，两批分别有两行和一行。下列命令根据[元数据](../examples/inputs/metadata.json)检查名称、类型和形状，预期输出 `PASS inputs=2`。

```sh
moon run cmd/moontensorcheck -- data generate examples/inputs/metadata.json -o token-feeds.json --data-loader-script examples/inputs/load_data.py:tokens --polygraphy
moon run cmd/moontensorcheck -- data check examples/inputs/metadata.json token-feeds.json
```

### 对比模型输出

先配置 [ONNX Runtime](BACKENDS.md#准备-onnx-runtime)。默认函数 `load_data()` 提供三批 FP32 输入，形状分别是 `[1,2]`、`[3,2]`、`[2,2]`。先检查模型，再逐轮检测 NaN，同时保存原始输入和输出。最后在独立进程中回放，两种比较方式都应通过三轮检查。

```sh
python examples/onnxrt/generate.py target/input_scripts-demo
moon run cmd/moontensorcheck -- check lint target/input_scripts-demo/baseline.onnx --data-loader-script examples/inputs/load_data.py --threads 1 --json
moon run cmd/moontensorcheck -- run target/input_scripts-demo/baseline.onnx --name recorded --threads 1 --data-loader-script examples/inputs/load_data.py --stream --save-inputs target/input_scripts-demo/inputs --save-outputs target/input_scripts-demo/golden --validate --json
moon run cmd/moontensorcheck -- run target/input_scripts-demo/baseline.onnx --name replay --threads 1 --load-inputs target/input_scripts-demo/inputs --load-outputs target/input_scripts-demo/golden --use-subprocess --validate --compare simple l2 --json
```

- 每次只选择一种输入来源。脚本不能与 `--load-inputs`、随机生成参数或 `check lint --static` 一起使用。未产生任何样本会报输入错误。无输入的模型每轮可以接收一个空字典。
- 默认模式缓存输入，供多个运行器复用。`--stream` 为对齐各轮结果会预读一个样本，因此 `--fail-fast` 提前结束时，生成器可能已经多产生了一批数据。已经写出的结果会保留。[进程隔离模式](BACKENDS.md#隔离模型进程)通过临时文件在不同进程间共享输入。
- `convert --int8` 可[使用脚本校准](CALIBRATION.md#输入与限制)。当 `run` 构建 INT8 引擎并用同一脚本提供推理输入时，先保存临时副本，确保校准与推理使用相同的数值。指定 `--calibration-data` 可以单独提供校准集。
- 在 MoonBit 中，可用[原生接口](../data/script/pkg.generated.mbti)的 `next()` 每次取一个样本。用 `collect(metadata=contract)` 检查并缓存剩余样本。`open` 允许指定函数 `function`、解释器 `interpreter` 和超时 `timeout_ms`。启动和每次取样分别限时，默认各 120 秒。

```moonbit
import {
  "Miiikuuu/moon_tensor_check" @mtc,
  "Miiikuuu/moon_tensor_check/data/script" @loader,
}

supported_targets = "-all+native"
```

```moonbit
pub fn first_feed(path : String) -> @mtc.Tensors? raise @mtc.InputError {
  let stream = @loader.open(path)
  defer stream.close()
  stream.next()
}
```
