# TensorRT-RTX

[English](#english) · [简体中文](#简体中文)

## English

### Environment

A deployment engineer can compile an ONNX model for specific GPUs on a CPU host, then compare an engine against the original model on a supported device. Use the [NVIDIA TensorRT-RTX installation guide](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html) and a Linux native build. The [tested dependencies](../tests/rtx/requirements.txt) use CPython 3.13 and TensorRT-RTX 1.8.2.18. The optional [standard TensorRT module](TENSORRT.md#english) has its own SDK and engine format.

```bash
python3.13 -m venv .local/rtx
source .local/rtx/bin/activate
python -m pip install -r tests/rtx/requirements.txt
export MTC_RTX_PYTHON="$VIRTUAL_ENV/bin/python"
export "$(python tests/backends/find_runtime.py)"
export POLYGRAPHY_USE_TENSORRT_RTX=1
```

`MTC_RTX_PYTHON` selects the isolated RTX process. The fallback is `MTC_PYTHON`, then `python` on PATH. The final environment variable selects the RTX bindings for the upstream Polygraphy checks. Use trusted local engines and caches only. The worker runs under your account.

### Compile offline

Use a fresh `target/rtx-demo` directory. The generated model accepts float32 `x` of shape [batch, 2] and returns the positive values `y` and their row sums `sum`. These commands print the SDK targets and layer metadata, build a plan for SM89 and SM120, and compile a second plan with the default targets through the [MoonBit API](../examples/rtx/main.mbt). The offline tests run with `CUDA_VISIBLE_DEVICES` empty.

```sh
python examples/onnxrt/generate.py target/rtx-demo/models
moon run cmd/moontensorcheck -- inspect runtime --rtx --json
moon run cmd/moontensorcheck -- inspect model --rtx target/rtx-demo/models/baseline.onnx --show layers --save-input-metadata target/rtx-demo/inputs.json --json
moon run cmd/moontensorcheck -- convert target/rtx-demo/models/baseline.onnx -o target/rtx-demo/targets.rtx --compute-capabilities 8.9 12.0 --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[8,2]' --json
moon run examples/rtx
```

Use `--compute-capabilities` for explicit major.minor pairs or `--use-gpu` for the current device. The two choices are mutually exclusive. Omit both to use SDK defaults. A profile gives lower, typical and upper input shapes. Repeat the three option groups for additional profiles and select a zero-based `--optimization-profile` at inference. Shape inputs use actual values. Without a profile, `--input-shapes` supplies fixed shapes and unspecified dynamic dimensions default to 1. Provide external weights next to the ONNX model as referenced by its external data locations.

### Check on a GPU

The [MoonBit example](../examples/rtx/main.mbt) calls `inspect(Memory(data))` and `build_bytes(data)` with a self-contained ONNX model. For a model with external weights use `build(path)`. The `--memory` command below compiles ONNX bytes in a lazy runner and a packed session. [TensorFlow conversion](FRAMEWORKS.md#english) uses the same binary transfer.

Use a compatible device and driver. The following commands select the current GPU, compare three identical batches against ONNX Runtime at zero tolerance, save the inputs, and replay them with a runtime compilation cache. The [packed example](../examples/rtx) then checks that the first result survives a batch size change.

```sh
moon run cmd/moontensorcheck -- run target/rtx-demo/models/baseline.onnx --onnxrt --rtx --use-gpu --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[8,2]' --input-shapes 'x:[4,2]' --range -2 2 --iterations 3 --rtx-specialization eager --save-engine target/rtx-demo/gpu.rtx --save-runtime-cache target/rtx-demo/jit.cache --save-inputs target/rtx-demo/feeds.json --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- inspect model target/rtx-demo/gpu.rtx --show layers --json
moon run cmd/moontensorcheck -- run target/rtx-demo/models/baseline.onnx target/rtx-demo/gpu.rtx --stream --load-inputs target/rtx-demo/feeds.json --load-runtime-cache target/rtx-demo/jit.cache --rtx-specialization eager --atol 0 --rtol 0 --json
moon run examples/rtx -- --gpu
moon run examples/rtx -- --gpu --memory
```

Both comparisons should report three matches. Change the baseline path in the replay to `changed.onnx` to detect a 0.125 bias. Use a fresh cache destination with `--save-runtime-cache`. A runtime cache belongs to an engine and its device environment. `--rtx-specialization` selects `lazy` (default), `eager` or `none` for dynamic shapes. Files ending in `.rtx` select this backend automatically. Use `--convert-to rtx` for a different output suffix and select `--rtx` explicitly for a plan with a standard engine suffix. The example uses linear host and device ports. Apply ONNX edits to a separate file before building. The session releases its buffers and CUDA stream on close.

For repeated transfers on Linux the worker can fill shared output buffers directly. Each session registers at most 4 MiB per direction with CUDA. Larger batches and unsupported registrations use ordinary transfers. Set `MTC_WORKER_SHM=0` to use only the local socket. [Hardware tests](../tests/rtx/check_shapes.py) compare both paths across the size boundary and exercise zero-length and growing slices.

The pinned SDK accepts shape-controlled outputs, including an empty slice. It rejects ONNX `NonZero` during parsing with the default plugins. Both MoonTensorCheck and Polygraphy report that failure in the [offline test](../tests/rtx/test_build.py). See [NVIDIA's operator support discussion](https://github.com/NVIDIA/TensorRT-RTX/issues/36). Use ONNX Runtime or a compatible backend for this operator.

### Reproduce the checks

After `moon build --release --deny-warn`, run `PYTHONPATH=tests:tests/backends python -m unittest discover -s tests/rtx -v` for offline builds. With a GPU also run `PYTHONPATH=tests:tests/backends:tests/rtx python -m unittest check_gpu check_shapes -v`. The tests load plans in both directions, compare outputs across profile sizes and check wrong shapes and cache errors. [CPU tests](../tests/test_rtx_options.py) validate arguments without loading the SDK. [Benchmark instructions](../benchmarks/README.md#tensorrt-rtx) include model and measurement details.

For an optional three-way check, set `MTC_TRT_BRIDGE` to the [native library](TENSORRT.md#english) and `MTC_LPIPS_MODEL` to the exported [perceptual metric](../examples/perceptual). Run `PYTHONPATH=tests:tests/backends:tests/rtx python -m unittest check_mixed -v`. The test compares two image batches across ONNX Runtime, TensorRT and TensorRT-RTX in both cached and streaming mode.

## 简体中文

### 环境

部署工程师可以先在 CPU 主机上为指定架构编译 ONNX 模型，再在支持的 GPU 上用原模型核对引擎输出。请使用 Linux 原生构建，参考 [NVIDIA TensorRT-RTX 安装说明](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/installing-tensorrt-rtx/installing.html)。[实测依赖](../tests/rtx/requirements.txt)使用 CPython 3.13 和 TensorRT-RTX 1.8.2.18。[标准 TensorRT 模块](TENSORRT.md#简体中文)独立安装，两者的引擎格式不同。

```bash
python3.13 -m venv .local/rtx
source .local/rtx/bin/activate
python -m pip install -r tests/rtx/requirements.txt
export MTC_RTX_PYTHON="$VIRTUAL_ENV/bin/python"
export "$(python tests/backends/find_runtime.py)"
export POLYGRAPHY_USE_TENSORRT_RTX=1
```

`MTC_RTX_PYTHON` 指定独立的 RTX 解释器，未设置时依次使用 `MTC_PYTHON` 和 PATH 中的 `python`。最后一个环境变量用于让上游 Polygraphy 对照程序加载 RTX 绑定。工作进程使用当前账号的权限，请仅加载可信引擎和缓存。

### 离线编译

使用全新的 `target/rtx-demo` 目录。示例模型接收形状为 [batch, 2] 的 float32 输入 `x`，输出取正值后的 `y` 和逐行总和 `sum`。以下命令会列出 SDK 支持的架构及模型层信息，生成面向 SM89 和 SM120 的引擎，再通过 [MoonBit API](../examples/rtx/main.mbt) 为默认架构编译第二份引擎。离线测试将 `CUDA_VISIBLE_DEVICES` 设为空。

```sh
python examples/onnxrt/generate.py target/rtx-demo/models
moon run cmd/moontensorcheck -- inspect runtime --rtx --json
moon run cmd/moontensorcheck -- inspect model --rtx target/rtx-demo/models/baseline.onnx --show layers --save-input-metadata target/rtx-demo/inputs.json --json
moon run cmd/moontensorcheck -- convert target/rtx-demo/models/baseline.onnx -o target/rtx-demo/targets.rtx --compute-capabilities 8.9 12.0 --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[8,2]' --json
moon run examples/rtx
```

`--compute-capabilities` 接受“主版本.次版本”形式的目标架构，`--use-gpu` 选用当前 GPU，两个选项互斥。都不设置时沿用 SDK 默认值。按最小、常用、最大形状设置一组配置，重复三组选项可定义多组配置。推理时用从零开始的 `--optimization-profile` 选择。形状张量使用实际取值。缺省配置下，`--input-shapes` 固定给出的形状，其余动态维度默认为 1。外部权重按 ONNX 文件记录的相对路径放置。

### GPU 对照

[MoonBit 示例](../examples/rtx/main.mbt)通过 `inspect(Memory(data))` 和 `build_bytes(data)` 读取包含全部权重的 ONNX 字节。外置权重模型请用 `build(path)`。下方 `--memory` 命令会把模型字节分别交给延迟加载的 Runner 和原始字节会话编译。[TensorFlow 转换](FRAMEWORKS.md#简体中文)也采用同样的二进制传输。

以下示例使用当前 GPU，给 ONNX Runtime 和 RTX 提供相同的三批输入，按零容差核对。保存输入和运行时编译缓存后，流式复现同一组结果。最后的[原始字节示例](../examples/rtx)检查切换批量后先前输出是否仍有效。

```sh
moon run cmd/moontensorcheck -- run target/rtx-demo/models/baseline.onnx --onnxrt --rtx --use-gpu --trt-min-shapes 'x:[1,2]' --trt-opt-shapes 'x:[4,2]' --trt-max-shapes 'x:[8,2]' --input-shapes 'x:[4,2]' --range -2 2 --iterations 3 --rtx-specialization eager --save-engine target/rtx-demo/gpu.rtx --save-runtime-cache target/rtx-demo/jit.cache --save-inputs target/rtx-demo/feeds.json --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- inspect model target/rtx-demo/gpu.rtx --show layers --json
moon run cmd/moontensorcheck -- run target/rtx-demo/models/baseline.onnx target/rtx-demo/gpu.rtx --stream --load-inputs target/rtx-demo/feeds.json --load-runtime-cache target/rtx-demo/jit.cache --rtx-specialization eager --atol 0 --rtol 0 --json
moon run examples/rtx -- --gpu
moon run examples/rtx -- --gpu --memory
```

两次比较都应匹配三轮。将回放命令中的原模型换成 `changed.onnx` 可复现 0.125 的偏差。`--save-runtime-cache` 使用新路径，缓存要与引擎和设备环境匹配。`--rtx-specialization` 支持 `lazy`（默认）、`eager` 和 `none` 三种动态形状编译策略。`.rtx` 文件自动选用此后端。其他文件名可用 `--convert-to rtx` 指定转换类型，使用普通引擎扩展名时推理需显式传 `--rtx`。示例使用线性布局的主机或设备端口。需要修改 ONNX 图时，先将改动保存到独立文件。会话关闭时释放缓冲区和 CUDA 流。

Linux 下重复传输时，工作进程可以直接写入共享输出缓冲区。每个会话向 CUDA 注册的锁页内存上限为输入和输出各 4 MiB。超过上限或驱动不支持注册时使用常规传输。设置 `MTC_WORKER_SHM=0` 可仅使用本地套接字。[硬件测试](../tests/rtx/check_shapes.py)对照了大小临界值两侧的两条路径，也覆盖了长度为零和逐轮变化的切片。

指定的 SDK 版本支持由形状输入控制的输出，包括长度为零的切片。默认插件无法解析 ONNX 的 `NonZero`。[离线测试](../tests/rtx/test_build.py)验证了 MoonTensorCheck 和 Polygraphy 都会报告这一错误，详见 [NVIDIA 的算子支持讨论](https://github.com/NVIDIA/TensorRT-RTX/issues/36)。包含该算子的模型可选用 ONNX Runtime 等兼容后端。

### 复现测试

执行 `moon build --release --deny-warn`，再用 `PYTHONPATH=tests:tests/backends python -m unittest discover -s tests/rtx -v` 验证离线编译。有可用 GPU 时，再运行 `PYTHONPATH=tests:tests/backends:tests/rtx python -m unittest check_gpu check_shapes -v`。测试覆盖双向加载、不同批量的输出、形状越界与错误缓存。[参数测试](../tests/test_rtx_options.py)无需 SDK。[基准说明](../benchmarks/README.md#tensorrt-rtx)记录输入与测量方法。

还可以将 `MTC_TRT_BRIDGE` 指向 [TensorRT 原生库](TENSORRT.md#简体中文)，将 `MTC_LPIPS_MODEL` 指向[导出的感知指标模型](../examples/perceptual)，执行 `PYTHONPATH=tests:tests/backends:tests/rtx python -m unittest check_mixed -v`。测试用两批图像，分别按缓存和流式模式核对 ONNX Runtime、TensorRT、TensorRT-RTX 的输出。
