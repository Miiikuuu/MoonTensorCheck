# Model execution

[English](#english) · [简体中文](#简体中文)

## English

### Set up ONNX Runtime

The native executable dynamically loads ONNX Runtime C API 23 when a model session opens. To use an existing installation, set `MTC_ONNXRUNTIME_LIBRARY` to its absolute shared library path. The CLI and the [in-memory example](../examples/onnxrt/main.mbt) need no Python interpreter. The example evaluates `Relu([-1, 2, 3, -4])` and prints `[0, 2, 3, 0]` in a 2×2 tensor.

The following Linux setup uses Python 3.14 for a pinned CPU runtime, a model generator and the Polygraphy oracle. Run it from the repository root. An explicit path also avoids picking up an older or conflicting system library.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r tests/backends/requirements.txt
export "$(python tests/backends/find_runtime.py)"
moon build --release --deny-warn
moon run examples/onnxrt
moon run examples/onnxrt -- --packed
```

### Create a baseline and replay it

Generate the two regression models and two graph surgery examples in a **new** directory. The regression models take `x` of shape `[batch, 2]` and return a rectified matrix `y` and the sum of each row. Inspection saves a contract usable by `data generate`. Run seven batches of three rows, with two unrecorded warm-ups. Replay exactly the saved inputs and compare the new outputs to the saved baseline. All seven comparisons should pass.

```sh
python examples/onnxrt/generate.py target/mtc-demo
moon run cmd/moontensorcheck -- inspect model target/mtc-demo/baseline.onnx --threads 1 --json --save-input-metadata target/mtc-demo/input.json
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --threads 1 --name baseline --sequential-runners --warm-up 2 --dim batch 3 --range -3 2 --seed 42 --iterations 7 --save-inputs target/mtc-demo/feeds.json --save-input-blob target/mtc-demo/blobs --save-outputs target/mtc-demo/golden.json --polygraphy
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --threads 1 --name replay --load-inputs target/mtc-demo/feeds.json --load-outputs target/mtc-demo/golden.json --json
```

For existing preprocessing code, pass [`--data-loader-script FILE.py[:FUNC]`](INPUT_SCRIPTS.md#english). A trusted Python function supplies one mapping of input names to NumPy arrays per iteration. Use `--stream` to bound the number of pending inputs.

### Capture input bytes

To reproduce an input in a device test harness, read `target/mtc-demo/blobs/0000000000/x.bin` from the preceding example as six little-endian float32 values in row-major order. Its shape is `[3, 2]` and it occupies 24 bytes. There are seven numbered directories. Warm-up calls produce no files.

- `--save-input-blob [DIR]` writes `DIR/0000000000/NAME.bin` and increments the ten-digit index per sample. Omit `DIR` to use the current directory. Each numbered directory must be new. Input names must be single filename components. Keep `--save-inputs` alongside the raw files to retain dtype and shape, including dynamic shapes.
- `--load-inputs A B` reads all samples in A, then B. Each path can be a file or an iteration directory. Put model paths first. Use distinct source and output locations.
- `--sequential-runners` makes the default cached mode explicit. Give `--save-inputs` or `--save-outputs` a new `.json` file or an extensionless directory for one file per iteration. With `--stream` both paths always denote directories, even when they end in `.json`. A streamed early exit saves through the failing iteration.

### Isolate model processes

Use a fresh process for each live runner when a backend holds on to resources until it exits. This follows Polygraphy's `Comparator.run(use_subprocess=True)`. Using the files from the baseline example, run two CPU sessions with a 30-second limit per session. Both runners should agree on all seven samples.

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --provider cpu --provider cpu --name first --name second --threads 1 --use-subprocess --subprocess-timeout 30 --load-inputs target/mtc-demo/feeds.json --warm-up 2 --validate --compare simple l2 --json
```

- The first process generates or loads the inputs once. Later processes replay those values. Each runner finishes its warm-ups and all measured iterations before the next starts. The parent then performs any postprocessing, validation and comparisons. `--fail-fast` can shorten comparison only. Choose `--stream` separately to stop inference early.
- Allow space under `TMPDIR` for raw JSON results and, when needed, a copy of the inputs. The parent removes the private directory on return, including a worker error or timeout. Comparisons without captures read the saved rows incrementally. Requesting a capture or printing a complete unchecked run can materialize the batch in memory.
- `--subprocess-timeout` takes positive whole seconds and includes model loading, warm-ups and writing the temporary files. It defaults to no limit. A failed worker returns a CLI error (exit 2) before publishing input or output captures. Engine builds can still write their own artifacts. Use trusted models and loaders. Process isolation does not sandbox code.

### Reproduce a real change

The changed graph adds 0.125 to every element after Relu. The first command below **exits 1** and reports `y` as the first failure. Rechecking the saved L2 scores with a limit of 1 passes without opening a model. The final command validates every saved result for nonfinite values.

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx target/mtc-demo/changed.onnx --threads 1 --name baseline --name changed --load-inputs target/mtc-demo/feeds.json --stream --save-outputs target/mtc-demo/runs --metric l2 --threshold 0.01 --save-accuracy-results target/mtc-demo/accuracy.json --json
moon run cmd/moontensorcheck -- check accuracy target/mtc-demo/accuracy.json --threshold 1 --json
moon run cmd/moontensorcheck -- --runs target/mtc-demo/runs --validate --check-inf --json
```

Cached runs open one model at a time. `--stream` keeps the active sessions open, reads one file at a time and writes each iteration to a separate JSON file in an empty directory. Large JSON input lists and saved run matrices in `--load-inputs` or `--load-outputs` use the [indexed reader](INDEXED_RUNS.md#replay-a-single-file-of-inputs). The active batch and the largest sample still need to fit in memory. Use `--fail-fast` with streamed directories to skip later files after a failure. Streaming excludes warm-up. A single unchecked runner emits one JSON document per line in streaming JSON mode.

### Provider priority

Use `--providers tensorrt cuda cpu` or `--execution-providers tensorrt cuda cpu` to give each ONNX Runtime session one ordered list. TensorRT gets first choice of supported nodes, then CUDA, then CPU. To compare two independent sessions, keep using `--provider cpu --provider cuda`. Choose one form per command.

```sh
moon run cmd/moontensorcheck -- inspect runtime --providers CPU --json
moon run cmd/moontensorcheck -- run examples/ascend/changed.onnx --load-inputs examples/ascend/inputs.json --execution-providers cpu --graph-optimization-level ORT_ENABLE_EXTENDED --threads 1 --json
```

`inspect runtime` resolves the requested names against the loaded library. The extra `selected_providers` field shows the plan. It does not initialize devices or report node placement. Exact names win, then the first advertised name containing the fragment, ignoring case. Unknown and duplicate providers fail. The four optimization levels are `ORT_DISABLE_ALL`, `ORT_ENABLE_BASIC`, `ORT_ENABLE_EXTENDED` and `ORT_ENABLE_ALL` (default). The short names `disabled`, `basic`, `extended` and `all` also work.

MoonBit callers can use `let opts = @onnxrt.options(providers=["cuda", "cpu"], device=0)` and preview the priority with `opts.resolve_providers(available)`. The runtime supplies CPU last by default. Placing it earlier requires the runtime's CPU registration export. With `--no-cpu-fallback`, omit CPU from the priority list. Unavailable libraries or registration failures stop the run.

Add `--verify` to try registration on temporary session options without opening a graph. For example, run `moon run cmd/moontensorcheck -- inspect runtime --providers cann cpu --verify --device 0 --json`. Success adds `registration_checked: true`. A missing provider library can fail here even when the build advertises the provider. Only an actual model run checks operator support and device execution.

For a registration check, `device_id` in the JSON report records the requested logical ID. To compare sessions on distinct devices, [use `run --devices`](DEVICES.md#english). Place the IDs after the model paths. Each live runner takes one ID. The mapping also applies to AscendCL, TensorRT and TensorRT-RTX.

#### ONNX Runtime CANN

For an ONNX graph on Ascend, select a CANN build via `MTC_ONNXRUNTIME_LIBRARY` and use `--providers cann cpu --device 0`. The [CANN provider](https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#device_id) receives the same device index. Use `--providers cann --no-cpu-fallback` to require full acceleration. For compiled OM models use [AscendCL](ASCEND.md#english).

On Linux x86_64 or aarch64 with a built CLI, `PYTHONPATH=tests python tests/backends/cann_wheel.py --download` verifies the [1.24.4 wheel](https://pypi.org/project/onnxruntime-cann/1.24.4/) and checks five CPU outputs without installing it. Use `--wheel PATH` for an offline copy. CI adds `--expect-missing-sdk` on a host without AscendCL to check the error path. NPU execution through this provider still needs hardware verification. On a configured host run `PYTHONPATH=tests python tests/backends/accelerator.py cann`.

### Use an accelerator

For a compiled Huawei Ascend model, [run the OM file with AscendCL](ASCEND.md#english). Pass the original ONNX file first to compare the same inputs with ONNX Runtime, or bring saved CPU outputs to the NPU host.

Use a GPU build of ONNX Runtime with its matching driver and provider libraries. Select one provider for all models, one per model, or several for a single model. `--device` sets the accelerator index. A missing or unloadable provider is an error. With `--no-cpu-fallback` a GPU session must handle the whole graph. The hardware test compares five iterations against CPU at zero tolerance in both execution modes and replays the results.

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --provider cpu --provider cuda --no-cpu-fallback --name host --name gpu --iterations 5 --threads 1 --json
PYTHONPATH=tests python tests/backends/accelerator.py cuda
```

Use `--provider tensorrt` for the TensorRT execution provider inside ONNX Runtime. Run `PYTHONPATH=tests python tests/backends/accelerator.py tensorrt` with a compatible installation. A serialized TensorRT engine requires a separate backend.

Hardware check on a GeForce RTX 4060 Laptop GPU with ONNX Runtime GPU 1.32.0, TensorRT 10.16.1.11 and cuDNN 9.29.0.40 passed both CUDA and TensorRT runs with CPU fallback disabled. The [FP16 graph](GRAPH.md#convert-fp32-operators-to-fp16) also passed five streamed FP32 comparisons on each provider with batch 128, inputs in [−2, 2], `atol=0.005` and `rtol=0`. This covers the example graphs only.

### Library and limits

- Import [backend/base](../backend/base/pkg.generated.mbti) for a custom `Runner`. Its activation callback returns input metadata, an inference function and a cleanup function. `with_session` owns only sessions it opens. `run` reuses a cache and `activate_all` creates a streaming group.
- [backend/onnxrt](../backend/onnxrt/pkg.generated.mbti) accepts `File(path)` or `Memory(bytes)`. Use a file for external weights. `runner` returns ordinary tensors. `open_packed` accepts validated little-endian `PackedTensor` buffers and returns independently owned bytes. Call `close` when finished. Timing in seconds covers the runtime call, excluding conversions.
- Models may have zero inputs and must have at least one output. Use dense numeric or boolean tensors. A constant graph has one empty feed per iteration, serialized as `{}` in a Polygraphy input list. Strings, sequences, sparse values and complex numbers are unsupported. Raw storage can preserve all integer bits. Comparison values must fit the [exact numeric range](../README.md#input-format). Input names and types are strict. Use [data adapt](WORKFLOWS.md#generate-and-reuse-inputs) for explicit conversions.
- See [test coverage](../tests/backends/test_onnxrt.py), [performance methodology](../benchmarks/README.md) and the [source map](PORTING.md). CPU verification uses the same environment as the setup above.

```sh
PYTHONPATH=tests python -m unittest discover -s tests/backends -v
python benchmarks/runner.py --repeats 101
```

## 简体中文

### 准备 ONNX Runtime

原生程序在创建模型会话时动态加载 ONNX Runtime C API 23。已有安装时，可将 `MTC_ONNXRUNTIME_LIBRARY` 指向动态库的绝对路径。CLI 和[内存模型示例](../examples/onnxrt/main.mbt)都可以脱离 Python 运行。示例将 `[-1, 2, 3, -4]` 输入 Relu，得到 2×2 张量 `[0, 2, 3, 0]`。

下面的 Linux 命令用 Python 3.14 安装指定版本的 CPU 运行库、模型生成器和 Polygraphy 对照工具。在仓库根目录执行。显式指定库路径也能避免系统中旧版库或重复注册算子的问题。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r tests/backends/requirements.txt
export "$(python tests/backends/find_runtime.py)"
moon build --release --deny-warn
moon run examples/onnxrt
moon run examples/onnxrt -- --packed
```

### 生成并回放基准

在**新目录**中生成两个用于回归测试的模型和两个计算图编辑示例。回归模型输入 `x` 形状为 `[batch, 2]`，输出分别是经过 Relu 的矩阵 `y` 和每行的和。检查命令保存的输入说明也可供 `data generate` 使用。先预热两次，再执行 7 轮，每轮 3 行。用保存的同一批输入重新运行，预期 7 轮都和基准相同。

```sh
python examples/onnxrt/generate.py target/mtc-demo
moon run cmd/moontensorcheck -- inspect model target/mtc-demo/baseline.onnx --threads 1 --json --save-input-metadata target/mtc-demo/input.json
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --threads 1 --name baseline --sequential-runners --warm-up 2 --dim batch 3 --range -3 2 --seed 42 --iterations 7 --save-inputs target/mtc-demo/feeds.json --save-input-blob target/mtc-demo/blobs --save-outputs target/mtc-demo/golden.json --polygraphy
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --threads 1 --name replay --load-inputs target/mtc-demo/feeds.json --load-outputs target/mtc-demo/golden.json --json
```

已有预处理代码时，可以用 [`--data-loader-script FILE.py[:FUNC]`](INPUT_SCRIPTS.md#简体中文) 指定可信的 Python 函数。每轮返回一个以输入名为键、NumPy 数组为值的字典。使用 `--stream` 可限制预读样本数。

### 导出原始输入字节

要在设备测试程序里重现同一份输入，可以读取上例的 `target/mtc-demo/blobs/0000000000/x.bin`。它包含六个按行优先排列的小端 float32 元素，形状为 `[3, 2]`，共 24 字节。七轮推理生成七个编号目录，预热不写文件。

- `--save-input-blob [DIR]` 从 `DIR/0000000000/NAME.bin` 开始逐轮递增十位编号。省略 `DIR` 时使用当前目录。编号目录必须尚未存在，输入名应为单个文件名。二进制文件没有头部，建议同时用 `--save-inputs` 保存每轮的数据类型和实际形状。
- `--load-inputs A B` 先读完 A 再读 B，两者均可为单个文件或分轮目录。请将模型路径放在前面，分开指定读写位置。
- `--sequential-runners` 显式选择默认的顺序运行模式。`--save-inputs` 和 `--save-outputs` 可以指定新建的 `.json` 文件，也可以指定无扩展名的目录来逐轮写文件。使用 `--stream` 时两个路径都表示目录，即使以 `.json` 结尾也是如此。流式提前退出时会保存到失败的那一轮。

### 隔离模型进程

有些后端在进程退出后才会释放资源。可以按 Polygraphy 的 `Comparator.run(use_subprocess=True)` 方式，为每个运行器单独启动进程。下面复用基准示例的数据，依次运行两个 CPU 会话，每个会话限时 30 秒。预期 7 轮结果全部一致。

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --provider cpu --provider cpu --name first --name second --threads 1 --use-subprocess --subprocess-timeout 30 --load-inputs target/mtc-demo/feeds.json --warm-up 2 --validate --compare simple l2 --json
```

- 首个进程生成或加载一次输入，后续进程逐轮回放。每个运行器完成预热和全部推理后，才启动下一个。父进程统一做后处理、校验和比较。`--fail-fast` 只能提前结束比较。如果需要提前停止推理，请单独选用 `--stream`。
- 在 `TMPDIR` 所在磁盘上为原始 JSON 结果和必要的输入副本预留空间。正常结束、运行器出错或超时后，父进程都会删除此次创建的临时目录。无导出时按轮读取结果并比较。请求导出或打印单个未校验运行器的完整结果时，可能要将整批数据读入内存。
- `--subprocess-timeout` 取正整数秒，包含模型加载、预热和临时文件写入，默认不限时。运行器出错时命令返回 2，不写出用户指定的输入或结果文件。引擎构建仍可能写入自己的产物。进程隔离不提供安全沙箱，请只使用可信模型和加载脚本。

### 复现一次真实的模型变更

第二个模型在 Relu 后给每个元素加 0.125。下列第一条命令**预期退出码为 1**，首个失败输出是 `y`。第二条命令只加载已保存的 L2 得分，放宽阈值后通过。最后一条检查所有已保存的输出中是否存在 NaN 或 Inf。

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx target/mtc-demo/changed.onnx --threads 1 --name baseline --name changed --load-inputs target/mtc-demo/feeds.json --stream --save-outputs target/mtc-demo/runs --metric l2 --threshold 0.01 --save-accuracy-results target/mtc-demo/accuracy.json --json
moon run cmd/moontensorcheck -- check accuracy target/mtc-demo/accuracy.json --threshold 1 --json
moon run cmd/moontensorcheck -- --runs target/mtc-demo/runs --validate --check-inf --json
```

缓存模式每次打开一个模型。`--stream` 同时保持多个模型会话，逐文件读取输入，并在空目录中为每一轮单独写入 JSON。`--load-inputs` 或 `--load-outputs` 传入的大型 JSON 输入列表和运行结果矩阵采用[索引读取](INDEXED_RUNS.md#回放单个输入文件)。内存仍需容纳当前批次和最大单个样本。配合 `--fail-fast` 即可在失败后跳过后续文件。流式模式不预热。单个运行器不执行校验时，流式 JSON 每行输出一个结果。

### 执行提供程序优先级

用 `--providers tensorrt cuda cpu` 或 `--execution-providers tensorrt cuda cpu` 给每个 ONNX Runtime 会话设置同一份优先级列表。TensorRT 先选择支持的节点，再由 CUDA 和 CPU 依次接手。要对照两个独立会话，请继续用 `--provider cpu --provider cuda`。两种写法互斥。

```sh
moon run cmd/moontensorcheck -- inspect runtime --providers CPU --json
moon run cmd/moontensorcheck -- run examples/ascend/changed.onnx --load-inputs examples/ascend/inputs.json --execution-providers cpu --graph-optimization-level ORT_ENABLE_EXTENDED --threads 1 --json
```

`inspect runtime` 根据已加载的动态库解析名称。新增的 `selected_providers` 字段只展示计划，不初始化设备，也不代表节点实际分配。先按全名精确匹配，再忽略大小写，选取运行库列表中第一个包含指定片段的名称。缺失或重复的提供程序都会报错。四档图优化为 `ORT_DISABLE_ALL`、`ORT_ENABLE_BASIC`、`ORT_ENABLE_EXTENDED` 和默认的 `ORT_ENABLE_ALL`，也可简写为 `disabled`、`basic`、`extended` 和 `all`。

MoonBit 中可用 `let opts = @onnxrt.options(providers=["cuda", "cpu"], device=0)` 配置会话，用 `opts.resolve_providers(available)` 预览优先级。运行库默认把 CPU 放在末尾。要把 CPU 提前，运行库须导出 CPU 注册函数。使用 `--no-cpu-fallback` 时请从优先级列表移除 CPU。动态库缺失或注册失败都会中止执行。

加 `--verify` 可在不加载计算图时，用临时会话配置检查注册。例如执行 `moon run cmd/moontensorcheck -- inspect runtime --providers cann cpu --verify --device 0 --json`。成功后返回 `registration_checked: true`。即使安装包列出了提供程序，缺少其依赖库也会在注册时被发现。确认具体算子支持和设备执行仍需运行模型。

注册检查成功时，JSON 中的 `device_id` 记录请求的逻辑编号。可用 [`run --devices`](DEVICES.md#简体中文) 比较不同设备的会话。在模型路径后按顺序为每个实际运行器指定一个编号。同样适用于 AscendCL、TensorRT 和 TensorRT-RTX。

#### 通过 ONNX Runtime 使用 CANN

要在昇腾上跑 ONNX 模型，先将 `MTC_ONNXRUNTIME_LIBRARY` 指向带 CANN 支持的运行库，再用 `--providers cann cpu --device 0` 将设备编号传给 [CANN 执行提供程序](https://onnxruntime.ai/docs/execution-providers/community-maintained/CANN-ExecutionProvider.html#device_id)。要求全图加速时用 `--providers cann --no-cpu-fallback`。已编译的 OM 模型使用 [AscendCL](ASCEND.md#简体中文)。

在 Linux x86_64 或 aarch64 上构建 CLI 后，运行 `PYTHONPATH=tests python tests/backends/cann_wheel.py --download` 校验 [1.24.4 安装包](https://pypi.org/project/onnxruntime-cann/1.24.4/)，免安装核对 5 轮 CPU 输出。离线时可用 `--wheel PATH`。CI 在没有 AscendCL 的机器上加 `--expect-missing-sdk` 验证错误路径。该提供程序的 NPU 推理仍待实机验证，可在已配置的机器上执行 `PYTHONPATH=tests python tests/backends/accelerator.py cann`。

### 使用加速器

华为昇腾模型可以[直接用 AscendCL 运行 OM 文件](ASCEND.md#简体中文)。把原始 ONNX 文件放在第一位即可用相同输入对照 ONNX Runtime，也可以先在 CPU 机器上保存输出再到 NPU 机器上比较。

使用带 GPU 支持的 ONNX Runtime，准备对应的驱动和执行库。可以给所有模型指定一个后端、按模型顺序逐个指定，或用多个后端运行同一个模型。`--device` 指定 GPU 编号。后端缺失或加载失败会报错。`--no-cpu-fallback` 要求 GPU 会话完整执行计算图。硬件测试在缓存和流式模式下各跑 5 轮，与 CPU 逐值对照并回放结果。

```sh
moon run cmd/moontensorcheck -- run target/mtc-demo/baseline.onnx --provider cpu --provider cuda --no-cpu-fallback --name host --name gpu --iterations 5 --threads 1 --json
PYTHONPATH=tests python tests/backends/accelerator.py cuda
```

`--provider tensorrt` 使用 ONNX Runtime 内置的 TensorRT 执行后端。安装匹配的依赖后运行 `PYTHONPATH=tests python tests/backends/accelerator.py tensorrt`。独立的 TensorRT 序列化引擎需要单独的后端。

本地实测使用 GeForce RTX 4060 Laptop GPU、ONNX Runtime GPU 1.32.0、TensorRT 10.16.1.11 和 cuDNN 9.29.0.40。禁用 CPU 回退时，示例模型的 CUDA 和 TensorRT 对照均通过。两个后端也分别通过 [FP16 图](GRAPH.md#将-fp32-算子转换为-fp16)与 FP32 的 5 轮流式比较，批大小 128，输入范围 [−2, 2]，`atol=0.005`、`rtol=0`。结论仅适用于此次测试的计算图。

### 库接口和边界

- 使用 [backend/base](../backend/base/pkg.generated.mbti) 自定义 `Runner`。激活函数提供输入说明、推理函数和释放函数。`with_session` 只关闭它自己打开的会话。`run` 复用缓存，`activate_all` 批量激活流式会话。
- [backend/onnxrt](../backend/onnxrt/pkg.generated.mbti) 支持 `File(path)` 和 `Memory(bytes)`。带外部权重的模型使用文件路径。`runner` 返回普通张量，`open_packed` 直接接收经过校验的小端 `PackedTensor` 缓冲区，输出字节独立保存。使用结束后调用 `close`。耗时以秒表示，只统计运行库执行时间。
- 模型允许零个输入，至少要有一个输出。仅支持稠密数值和布尔张量。常量图每轮保存一份空输入，在 Polygraphy 输入列表中写为 `{}`。暂不支持字符串、序列、稀疏值和复数。原始字节能保留全部整数位，进入数值比较时需符合[精确范围](../README.md#input-format)。名称和类型须严格匹配，可通过 [data adapt](WORKFLOWS.md#生成并复用输入) 显式转换。
- 参阅[集成测试](../tests/backends/test_onnxrt.py)、[基准方法](../benchmarks/README.md)和[源码映射](PORTING.md)。以下 CPU 验证使用开头配置的环境。

```sh
PYTHONPATH=tests python -m unittest discover -s tests/backends -v
python benchmarks/runner.py --repeats 101
```
