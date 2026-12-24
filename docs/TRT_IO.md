# TensorRT tensor datatypes and formats

[English](#english) · [简体中文](#简体中文)

## English

Set the types and allowed layouts of network inputs and outputs independently of the precision used for layer computations. Apply [output selection](NETWORK.md#select-intermediate-tensorrt-outputs) first. The names must be ports of that final parsed network. A layer name or an unmarked intermediate is an error.

### Inspect, build and check

[Build the optional TensorRT module](TENSORRT.md#build-the-optional-module) first. From the repository root, use a new `target/ports` directory. The first command that inspects a model exposes `positive` for inspection. The conversion uses the model's original outputs, `y` and `sum`.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/onnxrt/generate.py target/ports
$cli inspect model target/ports/changed.onnx --trt --trt-outputs positive sum --tensor-datatypes positive:float16 --tensor-formats 'x:[linear]' 'positive:[linear]' --json
$cli convert target/ports/changed.onnx -o target/ports/half.engine --fp16 --all-tensor-datatypes float16 --all-tensor-formats linear --input-shapes 'x:[5,2]' --json
$cli inspect model target/ports/half.engine --json
$cli run target/ports/half.engine --iterations 2 --json
```

Look for `io_constraints` in the parsed network and build reports. It records types and format sets read back from the SDK. Check the engine's `inputs` and `outputs` to see the chosen `dtype`, `format_name` and `vectorized_dim`. The example engine should have FP16 ports, linear storage and no vectorized dimension (`-1`). The last command runs two batches. An SDK build can still fail if no tactic supports a requested combination.

### Choose constraints

| Scope | CLI | MoonBit argument to `@trt.io_constraints` |
| --- | --- | --- |
| Selected types | `--tensor-datatypes x:float16 y:float32` | `datatypes={"x": "float16", "y": "float32"}` |
| All types | `--all-tensor-datatypes float16` | `all_datatypes="float16"` |
| Selected layouts | `--tensor-formats 'x:[linear,chw2]'` | `formats={"x": ["linear", "chw2"]}` |
| All layouts | `--all-tensor-formats linear chw2` | `all_formats=["linear", "chw2"]` |

Pass the result as `io~` to `@trt.network(File(path), io~)` or `@trt.config(io~)`. Use a single scope per property. A global datatype can be combined with per-port formats. Duplicate tensor names in one property are rejected. Names are case sensitive and may contain colons. The last colon separates the value. Format names are case insensitive. A format list is a set, with no preference order.

On strongly typed networks, TensorRT infers output types. A conflicting request fails. Shape tensors require linear storage. `--fp16` controls the builder's internal precision choices. To change a model's internal ONNX types, see [FP16 conversion](GRAPH.md#english). A serialized engine cannot be edited in place.

The parser accepts TensorRT 10.16 format names, including layouts for specialized hardware. [GPU tests](../tests/accelerators/test_io.py) compare SDK metadata and engine outputs with Polygraphy and exercise a trusted Python plugin.

### Run channel layouts

A network still sees dimensions in logical order, such as `[N,C,H,W]`. Give `run` and `@trt.open_packed` ordinary contiguous values in that order. The native module reads the engine's actual format for the selected profile, reorders the input, zeroes unused lanes and converts the result back to logical order. A saved engine works without repeating any format flags.

[Build the module](TENSORRT.md#build-the-optional-module) first. Run these commands from the repository root with a fresh `target/layout` directory and the Python ONNX package installed.

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target/layout
python examples/trt/layout/generate.py target/layout/bias.onnx
$cli convert target/layout/bias.onnx -o target/layout/bias.plan --tensor-formats 'x:[hwc]' 'y:[chw32]' --trt-min-shapes 'x:[1,3,91,257]' --trt-opt-shapes 'x:[2,3,91,257]' --trt-max-shapes 'x:[3,3,91,257]' --builder-optimization-level 0 --json
$cli inspect model target/layout/bias.plan --json
_build/native/release/build/examples/trt/layout/layout.exe target/layout/bias.plan
```

Inspect the plan for input `hwc` and output `chw32`. The [MoonBit example](../examples/trt/layout/main.mbt) checks every element of `Relu(x + channel_index)` at batch sizes 1, 3 and 1. The plan stores 32 components per output vector. The caller receives three channels. Expect `channel_staging_bytes` of 524288 after inference. These two reusable 256 KiB pinned blocks are shared across all formatted ports in a session. A session using only linear buffers reserves zero bytes for this step. The count excludes device buffers, the model and the logical input and output arrays.

| Device layout | Channel axis | Storage |
| --- | --- | --- |
| `chw2`, `chw4`, `chw16`, `chw32` | Third from last | Channel groups before H and W, lanes last |
| `hwc`, `hwc8`, `hwc16` | Third from last | Channels after H and W |
| `cdhw32` | Fourth from last | Channel groups before D, H and W, lanes last |
| `dhwc`, `dhwc8` | Fourth from last | Channels after D, H and W |

The SDK determines valid format, datatype and hardware combinations. Only dense vector strides and byte-addressable types supported by the runner are accepted. Shape I/O and host bindings require `linear`. `dla_linear`, `dla_hwc4` and extra row padding are unsupported. Packed device storage must fit within 2³¹ − 1 bytes per tensor including padding. [CPU checks](../tests/native/trt_layout.cpp) cover all lane sizes, including `chw16` arithmetic. See [host packing timings](../benchmarks/README.md#tensorrt-channel-packing). Execution on DLA hardware remains unverified. [Hardware tests](../tests/accelerators/test_layouts.py) check mixed layouts, batch changes, ONNX Runtime parity and Python plugins.

## 简体中文

可以分别指定网络输入输出的类型、允许的存储布局以及层计算精度。若同时[选择中间输出](NETWORK.md#选择-tensorrt-中间输出)，会先完成选择，再按最终的输入输出名称设置约束。使用层名或未被标为输出的中间张量会报错。

### 检查、构建和执行

先[构建可选 TensorRT 模块](TENSORRT.md#构建可选模块)。从仓库根目录执行，确保 `target/ports` 尚不存在。第一次检查临时暴露 `positive`，构建引擎时则使用原模型的 `y` 和 `sum`。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
python examples/onnxrt/generate.py target/ports
$cli inspect model target/ports/changed.onnx --trt --trt-outputs positive sum --tensor-datatypes positive:float16 --tensor-formats 'x:[linear]' 'positive:[linear]' --json
$cli convert target/ports/changed.onnx -o target/ports/half.engine --fp16 --all-tensor-datatypes float16 --all-tensor-formats linear --input-shapes 'x:[5,2]' --json
$cli inspect model target/ports/half.engine --json
$cli run target/ports/half.engine --iterations 2 --json
```

解析网络和构建引擎的报告中，`io_constraints` 记录 SDK 回读的类型和格式集合。再看引擎的 `inputs` 和 `outputs`，核对实际采用的 `dtype`、`format_name` 和 `vectorized_dim`。示例中所有输入输出均为 FP16、线性布局，向量维度为 `-1`。最后一条命令执行两轮推理。若 SDK 找不到满足指定组合的实现，构建仍可能失败。

### 选择约束

| 范围 | 命令行 | `@trt.io_constraints` 的 MoonBit 参数 |
| --- | --- | --- |
| 指定类型 | `--tensor-datatypes x:float16 y:float32` | `datatypes={"x": "float16", "y": "float32"}` |
| 全部类型 | `--all-tensor-datatypes float16` | `all_datatypes="float16"` |
| 指定布局 | `--tensor-formats 'x:[linear,chw2]'` | `formats={"x": ["linear", "chw2"]}` |
| 全部布局 | `--all-tensor-formats linear chw2` | `all_formats=["linear", "chw2"]` |

将返回值传给 `@trt.network(File(path), io~)` 或 `@trt.config(io~)`。同一属性只能选择一种范围，可对所有张量设置类型，再给单独的输入输出设置布局。重复指定同一个张量的同一个属性会报错。张量名区分大小写，可以包含冒号，最后一个冒号用作分隔符。格式名不区分大小写，各选项没有优先顺序。

强类型网络的输出类型由 TensorRT 推断，冲突时会报错。形状张量只能采用线性布局。`--fp16` 控制构建时内部计算精度的选择。修改 ONNX 图内部类型可参阅 [FP16 转换](GRAPH.md#简体中文)。这些选项不能就地修改已有引擎。

解析阶段支持 TensorRT 10.16 的格式名，包括专用硬件布局。[GPU 测试](../tests/accelerators/test_io.py)与 Polygraphy 对照元数据和引擎输出，并验证可信 Python 插件参与的混合运行。

### 执行通道布局转换

网络维度保持逻辑顺序，例如 `[N,C,H,W]`。向 `run` 和 `@trt.open_packed` 传入按该顺序连续存储的数据即可。原生模块读取选中配置的实际格式，对输入重排并为未用的分量补零，返回结果时恢复逻辑顺序。加载已保存的引擎时无需重复指定格式。

先[构建可选模块](TENSORRT.md#构建可选模块)，并安装 Python 的 ONNX 包。在仓库根目录执行以下命令，使用新的 `target/layout` 目录。

```sh
moon build --release -j 1
cli=_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe
mkdir -p target/layout
python examples/trt/layout/generate.py target/layout/bias.onnx
$cli convert target/layout/bias.onnx -o target/layout/bias.plan --tensor-formats 'x:[hwc]' 'y:[chw32]' --trt-min-shapes 'x:[1,3,91,257]' --trt-opt-shapes 'x:[2,3,91,257]' --trt-max-shapes 'x:[3,3,91,257]' --builder-optimization-level 0 --json
$cli inspect model target/layout/bias.plan --json
_build/native/release/build/examples/trt/layout/layout.exe target/layout/bias.plan
```

检查引擎的输入格式为 `hwc`、输出格式为 `chw32`。[MoonBit 示例](../examples/trt/layout/main.mbt)按 1、3、1 的顺序改变批大小，逐元素验证 `Relu(x + 通道编号)`。显存中的每个输出向量含 32 个分量，调用方只收到 3 个通道。推理后 `channel_staging_bytes` 应为 524288。同一会话的所有非线性端口复用两块 256 KiB 锁页内存。纯线性会话为此分配 0 字节。这个数字不含设备缓冲区、模型和输入输出逻辑数组。

| 设备布局 | 通道轴 | 存储顺序 |
| --- | --- | --- |
| `chw2`、`chw4`、`chw16`、`chw32` | 倒数第三维 | 通道组在 H、W 之前，组内分量在最后 |
| `hwc`、`hwc8`、`hwc16` | 倒数第三维 | 通道位于 H、W 之后 |
| `cdhw32` | 倒数第四维 | 通道组在 D、H、W 之前，组内分量在最后 |
| `dhwc`、`dhwc8` | 倒数第四维 | 通道位于 D、H、W 之后 |

SDK 决定可用的布局、类型和硬件组合。执行时仅接受连续向量步长和运行器支持的可按字节访问类型。形状输入输出和主机端口要求 `linear`。不支持 `dla_linear`、`dla_hwc4` 或额外的行填充。单个张量包括填充在内最多占用 2³¹ − 1 字节。[CPU 检查](../tests/native/trt_layout.cpp)覆盖各种向量宽度，包括 `chw16` 的排列计算。另见[主机端打包性能](../benchmarks/README.md#tensorrt-通道打包)。尚未在 DLA 硬件上运行。[硬件测试](../tests/accelerators/test_layouts.py)覆盖混合布局、批大小变化、ONNX Runtime 对照和 Python 插件。
