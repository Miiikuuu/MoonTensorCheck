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

The parser accepts TensorRT 10.16 layout names, including formats for specialized hardware. This release executes linear I/O with byte-addressable supported dtypes and rejects incompatible bindings before inference. [GPU tests](../tests/accelerators/test_io.py) compare SDK metadata and engine outputs with Polygraphy and test mixed runs with a trusted Python plugin.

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

解析阶段支持 TensorRT 10.16 的格式名，包括专用硬件布局。本版本执行时支持可按字节访问且已适配的线性输入输出，遇到不兼容的绑定会在推理前报错。[GPU 测试](../tests/accelerators/test_io.py)与 Polygraphy 对照元数据和引擎输出，并验证了可信 Python 插件参与的混合运行。
