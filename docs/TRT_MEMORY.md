# TensorRT execution memory

[English](#english) · [简体中文](#简体中文)

## English

Use [the direct TensorRT backend](TENSORRT.md#build-the-optional-module) to choose how a context allocates GPU memory. Rebuild the optional module after updating. These options apply to `--trt` and TensorRT plans. TensorRT-RTX and ONNX Runtime have separate allocators.

**Keep host memory in mind.** Streaming weights can increase CPU RAM use and transfer time. If the machine is short of host RAM, leave weight streaming off and try `--allocation-strategy runtime` with small input batches. Engine file [streaming reads](TENSORRT.md#streaming-engine-files) work independently. None of these options sets a limit on total process RAM or VRAM.

### Measure a small engine

Install the [optional packages](../tests/accelerators/requirements.txt), use a trusted CUDA device and an unused `target/memory` directory. The [generator](../examples/trt/memory/generate.py) creates two FP32 matrices with about 128 KiB of weights in total. Run from the repository root.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
mkdir target/memory
python examples/trt/memory/generate.py target/memory/stream.onnx
$cli convert target/memory/stream.onnx -o target/memory/stream.engine --strongly-typed --weight-streaming --preview-features runtime_activation_resize_10_10 --trt-min-shapes 'x:[1,128]' --trt-opt-shapes 'x:[8,128]' --trt-max-shapes 'x:[64,128]' --builder-optimization-level 0 --memory-pool-limit workspace:32M --json
$cli inspect model target/memory/stream.engine --weight-streaming-budget 50% --allocation-strategy runtime --json
$cli run target/memory/stream.engine --shape x 4,128 --iterations 2 --weight-streaming-budget 0% --allocation-strategy runtime --json
_build/native/release/build/examples/trt/memory/memory.exe target/memory/stream.engine runtime
```

Check `weight_streaming.streamable_bytes` and `resident_bytes` in the inspection report. A 50% budget keeps half the streamable bytes on the GPU. The following `run` command uses the same engine with the minimum budget. The [MoonBit example](../examples/trt/memory/main.mbt) uses 50%, verifies every output at batch sizes 1, 8, 64 and 1, and prints live activation statistics. Each weight matrix has column sums of one, so each output should equal its all-ones input.

### Choose the allocation strategy

| `--allocation-strategy` | Activation storage | When to use it |
| --- | --- | --- |
| `static` (default) | TensorRT reserves enough for all profiles when it creates the context | Fixed shapes or stable workloads |
| `profile` | Allocate the selected profile's bound on first use | A plan contains several profiles and this session needs one |
| `runtime` | Ask the context for the current size after resolving input shapes | Most batches are smaller than the maximum |

Build with `--preview-features runtime_activation_resize_10_10` to let the SDK resize internal activation storage. Without it, `runtime` can return the full profile size on every batch. A listed set replaces the mutable previews, an empty list disables them, and omitting the flag keeps SDK defaults. `ALIASED_PLUGIN_IO_10_03` and `MULTIDEVICE_RUNTIME_10_16` are also recognized as build options. The example uses only activation resizing on one GPU.

Call `@trt.options(allocation_strategy=Runtime, weight_streaming_budget=Percent(50.0))` when opening a packed session. Query `session.memory_stats()` after inference, including in a trusted [Python plugin worker](PYTHON_PLUGINS.md#english). `required_bytes` covers the latest input shape, `reserved_bytes` includes retained capacity and `managed_allocations` counts allocations made by the bridge. The bridge releases the smaller buffer before growing and reuses it on later small batches. When the SDK returns zero for a profile with a nonzero bound, the runtime path falls back to that bound and sets `profile_fallback`. Close the session to release its capacity.

`inspect model` reports `static_bytes` and `profile_bytes` for the chosen profile and budget. It does not create an execution context, so `context_active` is false and `reserved_bytes` is zero. These counters describe context storage only. They exclude I/O buffers, model weights and other runtime allocations.

See the [batch-by-batch measurements](../benchmarks/README.md#tensorrt-context-memory) for the difference between required storage and retained capacity.

### Choose the weight budget

Build with `--strongly-typed --weight-streaming` or `@trt.config(strongly_typed=true, weight_streaming=true)`. Set `--weight-streaming-budget` on `run` or engine inspection before context creation. The amount is the budget for **GPU-resident streamable weights**. TensorRT may also need `scratch_bytes` of temporary GPU storage.

| Value | MoonBit | Meaning |
| --- | --- | --- |
| Omitted or `-2` | Omit the option or use `Disabled` | Keep all weights on the GPU |
| `-1` | `Automatic` | Ask TensorRT to choose a budget |
| `0%` to `100%` | `Percent(37.5)` | Resident fraction of streamable bytes |
| `0B`, `16K`, `0.5M`, `1G` | `Limit(16384L)` for 16 KiB | Exact byte budget, with binary suffixes and fractional bytes truncated |

A budget on a plan with no streamable weights or a byte value above the streamable total is rejected. [GPU tests](../tests/accelerators/test_memory.py) compare the SDK memory counters, dynamic batches and outputs with Polygraphy and ONNX Runtime. The same tests cover native and Python plugin sessions.

## 简体中文

先按[直接运行 TensorRT](TENSORRT.md#构建可选模块)的步骤准备环境，更新代码后重新编译可选模块。以下选项适用于 `--trt` 和 TensorRT 引擎。TensorRT-RTX 与 ONNX Runtime 使用各自的内存管理机制。

**注意主机内存。** 流式加载权重可能增加 CPU 内存占用和传输耗时。主机 RAM 紧张时，建议保持权重流式加载关闭，先用较小的批次和 `--allocation-strategy runtime`。读取引擎文件时的[流式读入](TENSORRT.md#流式加载引擎文件)可以独立使用。这些选项都不能限制整个进程的 RAM 或显存总量。

### 测试小型引擎

安装[可选依赖](../tests/accelerators/requirements.txt)，准备 CUDA 设备，确保 `target/memory` 目录尚不存在。[生成器](../examples/trt/memory/generate.py)创建两个 FP32 矩阵，权重合计约 128 KiB。在仓库根目录执行以下命令。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target
mkdir target/memory
python examples/trt/memory/generate.py target/memory/stream.onnx
$cli convert target/memory/stream.onnx -o target/memory/stream.engine --strongly-typed --weight-streaming --preview-features runtime_activation_resize_10_10 --trt-min-shapes 'x:[1,128]' --trt-opt-shapes 'x:[8,128]' --trt-max-shapes 'x:[64,128]' --builder-optimization-level 0 --memory-pool-limit workspace:32M --json
$cli inspect model target/memory/stream.engine --weight-streaming-budget 50% --allocation-strategy runtime --json
$cli run target/memory/stream.engine --shape x 4,128 --iterations 2 --weight-streaming-budget 0% --allocation-strategy runtime --json
_build/native/release/build/examples/trt/memory/memory.exe target/memory/stream.engine runtime
```

先看检查结果中的 `weight_streaming.streamable_bytes` 和 `resident_bytes`。预算为 50% 时，可流式加载的权重中有一半常驻显存。下一条 `run` 命令对同一引擎使用最低预算。[MoonBit 示例](../examples/trt/memory/main.mbt)使用 50% 的预算，按 1、8、64、1 的批次顺序执行，逐元素验证结果并打印当前内存统计。矩阵每列之和均为 1，所以输入全为 1 时输出也应全为 1。

### 选择激活值分配策略

| `--allocation-strategy` | 分配方式 | 适用场景 |
| --- | --- | --- |
| `static`（默认） | 创建执行上下文时按所有优化配置的最大需求分配 | 形状固定或较稳定 |
| `profile` | 首次执行时按所选优化配置的上限分配 | 一个引擎有多套配置，本次只用其中一套 |
| `runtime` | 输入形状确定后向 SDK 查询当前所需大小 | 通常使用小批次，偶尔使用大批次 |

构建时加上 `--preview-features runtime_activation_resize_10_10`，允许 SDK 根据形状调整内部激活值内存。缺少这个选项时，`runtime` 可能对所有批次都返回整套配置的内存上限。指定列表会替换可调的预览功能，空列表会关闭这些功能，省略参数则保留 SDK 默认值。构建还可识别 `ALIASED_PLUGIN_IO_10_03` 和 `MULTIDEVICE_RUNTIME_10_16`。本示例在单块 GPU 上仅启用动态调整。

打开原始字节会话时传入 `@trt.options(allocation_strategy=Runtime, weight_streaming_budget=Percent(50.0))`。推理后调用 `session.memory_stats()`，[可信 Python 插件进程](PYTHON_PLUGINS.md#简体中文)同样支持。`required_bytes` 表示本次需求，`reserved_bytes` 包括保留的容量，`managed_allocations` 统计桥接层申请内存的次数。需要增长时先释放旧缓冲区，后续小批次复用已有缓冲区。若 SDK 返回零而当前配置的上限非零，运行时会采用该上限并标记 `profile_fallback`。关闭会话即可释放容量。

`inspect model` 按所选配置和预算报告 `static_bytes` 和 `profile_bytes`。检查引擎时不创建执行上下文，因此 `context_active` 为假，`reserved_bytes` 为零。这些值只描述上下文内存，不包括输入输出缓冲区、模型权重或运行时的其他分配。

参阅[逐批次实测](../benchmarks/README.md#tensorrt-上下文内存)，对照当前需要和实际保留的容量。

### 选择常驻权重预算

构建时传 `--strongly-typed --weight-streaming` 或 `@trt.config(strongly_typed=true, weight_streaming=true)`。运行或检查引擎时，通过 `--weight-streaming-budget` 在创建上下文前设置**常驻 GPU 的可流式权重**预算。TensorRT 还可能需要 `scratch_bytes` 字节的临时显存。

| 参数值 | MoonBit | 含义 |
| --- | --- | --- |
| 省略或 `-2` | 省略或 `Disabled` | 权重全部常驻 GPU |
| `-1` | `Automatic` | 由 TensorRT 决定 |
| `0%` 至 `100%` | `Percent(37.5)` | 可流式权重的常驻比例 |
| `0B`、`16K`、`0.5M`、`1G` | `Limit(16384L)` 表示 16 KiB | 指定字节数，后缀按 1024 进位，丢弃不足一个字节的部分 |

引擎无可流式权重或指定字节数超过总量时会报错。[GPU 测试](../tests/accelerators/test_memory.py)对照 Polygraphy 和 ONNX Runtime，验证 SDK 内存统计、动态批次与输出，并覆盖原生会话和 Python 插件进程。
