# Compare PyTorch, TensorFlow and ONNX Runtime

[English](#english) · [简体中文](#简体中文)

## English

### Reproduce a model export

Suppose a model engineer wants to check a framework port before deployment. The [PyTorch factory](../examples/frameworks/torch_model.py), [TensorFlow graph](../examples/frameworks/generate.py) and [ONNX baseline](../examples/onnxrt/generate.py) all take a float32 matrix `x` with two columns. They return its positive part `y` and a row total `sum`. A shared set of signed inputs exercises both sides of ReLU.

Use a Linux native build, the [MoonBit toolchain](../README.md#quick-start) and a new Python 3.12 virtual environment. **Use only trusted models and loaders.** Python factories, serialized programs and custom operators can execute code with your account's permissions. The worker process separates runtimes and logs. It provides no security sandbox. Plain tensor comparison requires none of these packages.

```bash
python3.12 -m venv .local/frameworks
source .local/frameworks/bin/activate
python -m pip install -r tests/frameworks/requirements.txt
export "$(python tests/backends/find_runtime.py)"
export MTC_PYTHON="$(command -v python)"
moon build --release --deny-warn
PYTHONPATH=tests python -m unittest discover -s tests/frameworks -v
```

From the repository root with a new `target/framework-demo` directory, run the following commands.

```sh
python examples/onnxrt/generate.py target/framework-demo
python examples/frameworks/generate.py target/framework-demo/model.pb
moon run cmd/moontensorcheck -- inspect model --pyt examples/frameworks/torch_model.py --save-input-metadata target/framework-demo/x.json --json
moon run cmd/moontensorcheck -- inspect model --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --json
moon run cmd/moontensorcheck -- run target/framework-demo/baseline.onnx --pyt examples/frameworks/torch_model.py --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --iterations 5 --dim batch 9 --range -2 2 --atol 0 --rtol 0 --save-inputs target/framework-demo/feeds.json --save-outputs target/framework-demo/runs.json --polygraphy --json
moon run cmd/moontensorcheck -- run target/framework-demo/baseline.onnx --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --load-inputs target/framework-demo/feeds.json --stream --save-timeline target/framework-demo/timeline --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- --runs target/framework-demo/runs.json --pair 0 2 --atol 0 --rtol 0 --json
moon run examples/frameworks
```

Inspection shows `x` with shape `["batch", 2]` for PyTorch. The TensorFlow bindings give `x:0`, `y:0` and `sum:0` the public names `x`, `y` and `sum`. Expect two adjacent pairs with `matched: 5` and no mismatches. The next command replays the same five inputs one at a time and writes Chrome trace files `run-0` through `run-4`. The saved report checks the other pair using only the output file. The [MoonBit example](../examples/frameworks/main.mbt) round-trips both Int64 limits and an empty tensor without conversion to double precision.

### Supply your own model

- `--pyt FILE.py` calls `load_model()` or the factory named by `--pyt-loader`. Return a `torch.nn.Module`. Define `INPUT_METADATA` and `OUTPUT_NAMES` as in the example, or provide `--pyt-input-metadata x.json --pyt-outputs y sum`. Tensors are bound in input metadata order. A tensor, tuple, list or dictionary must match the declared output names or count.
- A trusted [torch.export](https://docs.pytorch.org/docs/stable/export.html) program (`.pt2`) or a legacy TorchScript file requires explicit metadata and outputs. Capture exported programs in inference mode. The runner calls `eval()` on ordinary modules, disables gradient tracking and synchronizes CUDA around forward timing. `--pyt-device cuda:0` requires a CUDA-enabled PyTorch installation.
- `--tf` accepts a frozen GraphDef, a `.keras` or `.h5` model or a SavedModel directory. Use `--tf-signature NAME` for a non-default signature. For a v1 checkpoint use `--tf DIRECTORY --ckpt BASE_NAME` or `--tf-format checkpoint` for the latest one. Use `--tf-outputs '*'` to inspect the first numeric output of each operation. Select individual slots with `alias=op:port`.
- `--freeze-graph` applies TensorFlow inference optimization. `--save-pb` and `--save-tensorboard` create graph artifacts. `--tf-threads` defaults to one. `--tf-device cuda:N`, `--gpu-memory-fraction`, `--allow-growth` and `--xla` depend on the installed runtime and device. The tested TensorFlow 2.22.1 environment is CPU-only. Legacy TF-TRT conversion is outside this path.
- Positional ONNX models and engines come first, followed by `--pyt` and `--tf`. For a comparison, give all runners the same input and output names. Use `--name` once per runner to customize labels. With `--stream` all models are active at once. Otherwise runners reuse the cached feeds in sequence.

### Session lifetime and measurements

[PyTorch](../backend/pyt) and [TensorFlow](../backend/tf) expose `options`, `inspect`, `runner` and `open_packed`. Activation starts one Python process per runner. Set `MTC_PYT_PYTHON` or `MTC_TF_PYTHON` to override `MTC_PYTHON`, which defaults to `python`. Pass executable paths, without shell flags. Each activation and inference has a separate `--worker-timeout-ms` deadline, default 120000. A failed exchange closes the worker. Deactivate and activate the runner to retry.

[Transport](../internal/worker) sends names and shapes as JSON and numeric data as little-endian bytes. Linux can use two anonymous shared regions of 16 MiB per worker for large frames. Overflow uses the socket. Set `MTC_WORKER_SHM=0` for socket-only runs. Packed outputs own their contents even after the session closes. Model times exclude transport. Compare wall time for end-to-end [benchmarks](../benchmarks/README.md#framework-runners).

The optional [CUDA check](../tests/frameworks/check_cuda.py) uses an independent environment with CUDA-enabled PyTorch 2.16.0, NumPy 2.5.5 and Polygraphy 0.53.6. Set `MTC_PYT_PYTHON` to that interpreter, then use it to run `PYTHONPATH=tests python tests/frameworks/check_cuda.py`. The CPU test suite supplies a TensorFlow 2 compatibility session to Polygraphy's v1 runner.

## 简体中文

### 复现模型导出验证

假设模型工程师要在部署前验证一次框架迁移。[PyTorch 工厂](../examples/frameworks/torch_model.py)、[TensorFlow 图](../examples/frameworks/generate.py)和 [ONNX 基准](../examples/onnxrt/generate.py)都接收两列的 float32 矩阵 `x`，输出经 ReLU 处理的 `y` 及逐行求和结果 `sum`。三者共用一组包含正负数的输入，覆盖 ReLU 的两个分支。

使用 Linux 原生构建、[MoonBit 工具链](../README.md#简体中文)和全新的 Python 3.12 虚拟环境。**只加载可信的模型和脚本。** Python 工厂、序列化程序和自定义算子可能以当前账号的权限执行代码。独立进程用于分隔运行库和日志，不提供安全沙箱。普通张量比较无需安装这些包。

```bash
python3.12 -m venv .local/frameworks
source .local/frameworks/bin/activate
python -m pip install -r tests/frameworks/requirements.txt
export "$(python tests/backends/find_runtime.py)"
export MTC_PYTHON="$(command -v python)"
moon build --release --deny-warn
PYTHONPATH=tests python -m unittest discover -s tests/frameworks -v
```

从仓库根目录运行，确保 `target/framework-demo` 尚未创建。

```sh
python examples/onnxrt/generate.py target/framework-demo
python examples/frameworks/generate.py target/framework-demo/model.pb
moon run cmd/moontensorcheck -- inspect model --pyt examples/frameworks/torch_model.py --save-input-metadata target/framework-demo/x.json --json
moon run cmd/moontensorcheck -- inspect model --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --json
moon run cmd/moontensorcheck -- run target/framework-demo/baseline.onnx --pyt examples/frameworks/torch_model.py --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --iterations 5 --dim batch 9 --range -2 2 --atol 0 --rtol 0 --save-inputs target/framework-demo/feeds.json --save-outputs target/framework-demo/runs.json --polygraphy --json
moon run cmd/moontensorcheck -- run target/framework-demo/baseline.onnx --tf target/framework-demo/model.pb --tf-inputs x=x:0 --tf-outputs y=y:0 sum=sum:0 --load-inputs target/framework-demo/feeds.json --stream --save-timeline target/framework-demo/timeline --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- --runs target/framework-demo/runs.json --pair 0 2 --atol 0 --rtol 0 --json
moon run examples/frameworks
```

检查结果中，PyTorch 输入 `x` 的形状为 `["batch", 2]`。TensorFlow 的绑定将 `x:0`、`y:0`、`sum:0` 分别对齐到 `x`、`y`、`sum`。两组相邻比较应各有 `matched: 5`，没有失败。接着逐轮回放同一组输入，生成 `run-0` 至 `run-4` 五个 Chrome 时间线文件。读取已保存的输出即可复核第 0 和第 2 个运行器。[MoonBit 示例](../examples/frameworks/main.mbt)还验证了原始字节接口能准确保留 Int64 两个极值和空张量。

### 接入自己的模型

- `--pyt FILE.py` 默认调用 `load_model()`，可通过 `--pyt-loader` 指定返回 `torch.nn.Module` 的工厂。按示例定义 `INPUT_METADATA` 和 `OUTPUT_NAMES`，或传入 `--pyt-input-metadata x.json --pyt-outputs y sum`。按输入元数据的顺序传参，检查单张量、元组、列表的输出个数或字典键名。
- 使用可信的 [torch.export](https://docs.pytorch.org/docs/stable/export.html) 程序（`.pt2`）或旧版 TorchScript 文件时，需显式提供输入元数据和输出名。请先切到推理模式再导出。常规模块会调用 `eval()`，推理时关闭梯度追踪，CUDA 前向计时前后均同步设备。`--pyt-device cuda:0` 需安装支持 CUDA 的 PyTorch。
- `--tf` 接受冻结 GraphDef、`.keras`、`.h5` 或 SavedModel 目录。用 `--tf-signature NAME` 指定签名。旧版检查点用 `--tf 目录 --ckpt 基名`，或用 `--tf-format checkpoint` 读取最新检查点。用 `--tf-outputs '*'` 查看各节点的第一个数值输出。用 `别名=算子名:端口号` 选取具体端口。
- `--freeze-graph` 应用 TensorFlow 推理优化。`--save-pb` 和 `--save-tensorboard` 导出图文件与可视化数据。`--tf-threads` 默认为 1，`--tf-device cuda:N`、`--gpu-memory-fraction`、`--allow-growth` 和 `--xla` 的效果取决于运行库和硬件。本次 TensorFlow 2.22.1 在 CPU 上验证，暂未接入旧版 TF-TRT 转换。
- 运行顺序为位置参数指定的 ONNX 模型和引擎、`--pyt`、`--tf`。比较前对齐输入和输出名。按运行器顺序逐次传入 `--name` 可自定义标签。`--stream` 会同时保持所有模型活跃，默认模式则依次复用缓存输入。

### 会话和性能

[PyTorch](../backend/pyt) 和 [TensorFlow](../backend/tf) 均提供 `options`、`inspect`、`runner`、`open_packed`。每次激活会为该运行器启动独立的 Python 进程。解释器按 `MTC_PYT_PYTHON` 或 `MTC_TF_PYTHON`、`MTC_PYTHON`、`python` 的顺序选择，传入可执行文件路径即可。激活与每次推理各有独立的 `--worker-timeout-ms` 限时，默认 120000 毫秒。通信失败会关闭进程，重新激活前先停用运行器。

[传输模块](../internal/worker)用 JSON 传递名称和形状，数值单独按小端字节传递。Linux 每个进程可使用两块 16 MiB 匿名共享内存传输较大张量，超出容量后通过套接字传输。设置 `MTC_WORKER_SHM=0` 可关闭共享内存。会话关闭后，原始字节输出仍然有效。模型计时不含进程通信，比较端到端性能时请使用[完整调用耗时](../benchmarks/README.md#framework-runners)。

可选的 [CUDA 检查](../tests/frameworks/check_cuda.py)使用独立环境，包含 CUDA 版 PyTorch 2.16.0、NumPy 2.5.5 和 Polygraphy 0.53.6。将 `MTC_PYT_PYTHON` 设为该环境的解释器，再用该环境运行 `PYTHONPATH=tests python tests/frameworks/check_cuda.py`。CPU 测试向 Polygraphy 的 v1 运行器传入 TensorFlow 2 兼容会话。
