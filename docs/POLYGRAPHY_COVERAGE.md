# Polygraphy 0.53.6

[English](#english) · [简体中文](#简体中文)

## English

This inventory links each upstream command to a behavior test and describes what still needs a runtime or hardware. Use the [migration history](MIGRATION.md#english) for milestones and the [source map](PORTING.md#source-map) for algorithms.

### Reproduce the inventory

From the repository root, use a Python 3.14 environment and the MoonBit toolchain. The [inventory script](../tests/polygraphy_inventory.py) uses the [pinned wheel](../tests/requirements.txt) locally. Its JSON output includes every parser, alias group and decorated definition with source locations.

```sh
python -m pip install -r tests/requirements.txt
moon build --release -j 1 cmd/moontensorcheck
python tests/polygraphy_inventory.py
python tests/polygraphy_inventory.py --json
python -m unittest discover -s tests -p 'test_inventory.py' -v
```

### Command checks

The [upstream registry](https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/registry.py) yields 31 leaf commands and 8 parent groups. [CI](../tests/test_inventory.py) calls each leaf with `--help` and checks its path and evidence links. A successful help request confirms routing only. The linked tests exercise individual behaviors. Device tests are opt-in. See the [device guide](DEVICES.md#english) for capture and CPU replay.

| Upstream command | Behavior and limits | Test |
| --- | --- | --- |
| `run` | Compare iterations and replay ONNX Runtime CPU outputs. Accelerator providers need their SDKs. | [test_onnxrt](../tests/backends/test_onnxrt.py) |
| `convert` | Compare FP16 graph conversion with Polygraphy. Engine builds need their own runtime. | [test_fp16](../tests/backends/test_fp16.py) |
| `inspect model` | Read graph structure, attributes and weights offline. Export HTML for interactive inspection. | [test_graph](../tests/backends/test_graph.py) |
| `inspect data` | Check streaming feeds and summaries with nonfinite values. Text formatting varies. | [test_inspect_data](../tests/test_inspect_data.py) |
| `inspect tactics` | Read recorded layouts and exact 64-bit tactic IDs. Collection needs a build. | [test_tactics](../tests/test_tactics.py) |
| `inspect capability` | Device test. Check the TensorRT parser on accepted and rejected graphs. Validate engine builds separately. | [test_tensorrt](../tests/accelerators/test_tensorrt.py) |
| `inspect diff-tactics` | Compare good and bad tactic sets. Reproduce candidate differences on hardware. | [test_tactics](../tests/test_tactics.py) |
| `inspect sparsity` | Inspect eligible weights for 2:4 sparsity and reject dense weights in strict mode. | [test_sparse](../tests/backends/test_sparse.py) |
| `check lint` | Check valid, invalid and runtime-dependent graphs. Execution requires ONNX Runtime. | [test_graph](../tests/backends/test_graph.py) |
| `check accuracy` | Exchange saved scores. Rechecking needs the relevant statistics from the first run. | [test_accuracy](../tests/test_accuracy.py) |
| `surgeon extract` | Cut graphs on symbolic axes. Supply unresolved boundary metadata explicitly. | [test_surgeon](../tests/backends/test_surgeon.py) |
| `surgeon sanitize` | Fold constants and recover from errors in individual branches. | [test_fold_partitions](../tests/backends/test_fold_partitions.py) |
| `surgeon insert` | Insert or replace a node and preserve other consumers. | [test_surgeon](../tests/backends/test_surgeon.py) |
| `surgeon prune` | Compare 2:4 pruning with Polygraphy and verify idempotence. | [test_sparse](../tests/backends/test_sparse.py) |
| `surgeon weight-strip` | Remove selected weights and preserve markers and unrelated initializers. | [test_sparse](../tests/backends/test_sparse.py) |
| `surgeon weight-reconstruct` | Build proxy weights from markers. Original trained values cannot be recovered. | [test_sparse](../tests/backends/test_sparse.py) |
| `template trt-network` | Check parser flags in a Python network template. Parsing requires TensorRT. | [test_trt_parser](../tests/test_trt_parser.py) |
| `template trt-config` | Compare recorded configuration calls. Actual builds depend on SDK and hardware. | [test_trt_controls](../tests/test_trt_controls.py) |
| `template onnx-gs` | Export a GraphSurgeon script and run it in a separate Python process. | [test_template_onnx](../tests/backends/test_template_onnx.py) |
| `template shard-hints` | Exchange hints for supported projection and attention patterns. Check metadata on CPU. | [test_shard](../tests/backends/test_shard.py) |
| `debug build` | Device test. Repeat TensorRT builds and classify outcomes with a check command. | [test_debug_trt](../tests/accelerators/test_debug_trt.py) |
| `debug precision` | Device test. Search layer precision, resume and compare with Polygraphy. | [test_debug_trt](../tests/accelerators/test_debug_trt.py) |
| `debug reduce` | Reduce an ONNX failure with an external check and retest the final reproducer. | [test_reduce](../tests/backends/test_reduce.py) |
| `debug repeat` | Classify exit codes and output patterns, save artifacts and resume a cross-tool replay. | [test_debug](../tests/test_debug.py) |
| `data concat` | Append iterations in input order for feeds and saved runner output. | [test_data](../tests/test_data.py) |
| `data merge` | Combine tensors in each iteration. Replacing a duplicate name is opt-in. | [test_data](../tests/test_data.py) |
| `plugin match` | Match subgraphs using native rules or explicitly enabled Python hooks. | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin list` | List matches and filter native rules for the graph. | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin replace` | Apply verified rewrites and reject stale or unsafe matches. | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin autotune` | Reject inaccurate results before comparing latency. CPU timings apply to the test host. | [test_plugin](../tests/backends/test_plugin.py) |
| `multi-device shard` | Generate ranks and simulate two ranks on CPU. Device collectives need a capable runtime. | [test_shard](../tests/backends/test_shard.py) |

### Option spellings to review

The command parsers declare 277 distinct long options, including `--help`. The root version flag is outside this tree. A scan of quoted long options in non-test MoonBit CLI files leaves 32 spellings in 29 alias groups with no matching long form. Names can occur in unrelated commands. These counts measure spelling only and cannot establish compatibility.

| Area | Long options with no matching group |
| --- | --- |
| Logging and verbosity | `--log-file`, `--log-format`, `--quiet`, `--silent`, `--verbose`, `--verbosity` |
| Model selection and export | `--model-type`, `--save-onnx` |
| Interactive plots and graph server | `--show-error-metrics-plot`, `--show-heatmaps`, `--visual`, `--visual-port` |
| TF-TRT conversion | `--tftrt`, `--use-tftrt`, `--dynamic-op`, `--minimum-segment-size` |
| DLA and GPU fallback | `--allow-gpu-fallback`, `--dla-workspace-allocation-strategy`, `--enable-uint8-asymmetric-quantization-dla`, `--use-dla` |
| TensorRT building and deployment | `--engine-capability`, `--load-runtime`, `--quantization-flags`, `--runtime-platform`, `--strip-plan`, `--trt-safety-restricted` |
| TensorRT configuration and network hooks | `--trt-config-script`, `--trt-config-postprocess-script`, `--trt-cpps`, `--trt-network-postprocess-script`, `--trt-npps` |
| Parser partitioning | `--with-partitioning` |

[TensorRT aliases](TENSORRT.md#polygraphy-aliases) have separate [tests](../tests/test_trt_aliases.py). The tests compare generated Polygraphy scripts, verify the workspace limit and render the same offline report through all three model display options.

Some workflows already have an offline path. Use `--save-heatmaps` or `--save-error-metrics-plot` for [SVG reports](../tests/test_plots.py), and `inspect model --save-visual` for [HTML](../tests/backends/test_graph.py).

### Library source map

The script finds 210 top-level classes and functions decorated with `@mod.export(...)` or `@export(...)` in 17 source directories outside `tools`. Re-exports, dynamically generated helpers and undecorated APIs are outside this count. The last two columns identify related MoonBit code and limits. See the [pinned source tree](https://github.com/NVIDIA/TensorRT/tree/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy) to inspect an entry in the JSON listing.

| Upstream directory | Definitions | MoonBit code | Scope |
| --- | ---: | --- | --- |
| `backend/base` | 2 | [backend/base](../backend/base) | Runner lifecycle, activation, metadata and inference. |
| `backend/common` | 3 | [data/script](../data/script) | Byte I/O uses MoonBit libraries. Trusted hooks have defined argument contracts. |
| `backend/onnx` | 12 | [backend/onnx](../backend/onnx) | Load, save and edit graphs. Certain shape and folding passes use optional runtimes. |
| `backend/onnxrt` | 2 | [backend/onnxrt](../backend/onnxrt) | Native sessions and provider selection use the ONNX Runtime C API. |
| `backend/pluginref` | 1 | [backend/pluginref](../backend/pluginref) | Reference execution covers registered operations. |
| `backend/pyt` | 1 | [backend/pyt](../backend/pyt) | The PyTorch runner uses an optional Python worker. |
| `backend/tensorrt_rtx` | 1 | [backend/tensorrt_rtx](../backend/tensorrt_rtx) | Build and cache controls for TensorRT-RTX. Execution needs compatible hardware. |
| `backend/tf` | 10 | [backend/tf](../backend/tf) | Run graphs and export selected models. TF-TRT conversion is outside this adapter. |
| `backend/trt` | 33 | [backend/trt](../backend/trt) | Optional native bridge for parsing, building, plans, plugins and execution. SDK versions affect support. |
| `common` | 2 | [common](../common) | Tensor metadata and storage. Layouts have explicit constraints. |
| `comparator` | 33 | [comparator](../comparator) | Per-element checks, aggregates, metrics, ranking and iterations. The root package exposes the common workflows. |
| `cuda` | 6 | [cuda](../cuda) | Optional streams, buffers and device transfers. GPU checks run separately. |
| `datatype` | 2 | [datatype](../datatype) | Numeric type names and encodings. Each file format limits the accepted types. |
| `exception` | 3 | [lib.mbt](../lib.mbt) | MoonBit uses typed errors such as `InputError`. Callers handle them with `raise` and `catch`. |
| `func` | 2 | [comparator/script](../comparator/script) | Functions and explicit script hooks cover selected workflows. Python decorators have no direct API here. |
| `json` | 7 | [json](../json) | Document parsers and writers support defined formats. No generic Python object codec. |
| `util` | 90 | [data](../data) | Array, file and iteration operations are split across packages. No general Python utility namespace. |

## 简体中文

这份清单为每个上游命令提供行为测试入口，并指出需要运行时或设备的部分。各阶段成果见[迁移记录](MIGRATION.md#简体中文)，算法对应关系见[源码映射](PORTING.md#source-map)。

### 复现清单

在仓库根目录使用 Python 3.14 环境和 MoonBit 工具链。[统计脚本](../tests/polygraphy_inventory.py)在本地读取[锁定版本的依赖](../tests/requirements.txt)。JSON 输出列出每个解析器、参数别名组、带导出装饰器的定义及其源码位置。

```sh
python -m pip install -r tests/requirements.txt
moon build --release -j 1 cmd/moontensorcheck
python tests/polygraphy_inventory.py
python tests/polygraphy_inventory.py --json
python -m unittest discover -s tests -p 'test_inventory.py' -v
```

### 命令验证

[上游注册表](https://github.com/NVIDIA/TensorRT/blob/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy/tools/registry.py)包含 31 个末级命令和 8 个父分组。[CI](../tests/test_inventory.py) 逐一运行末级命令的 `--help`，核对命令路径和测试链接。帮助页可打开只能确认命令分发成功，具体行为要看表内测试。设备测试按需单独执行，采集和 CPU 回放方法见[设备指南](DEVICES.md#简体中文)。

| 上游命令 | 验证内容与边界 | 测试 |
| --- | --- | --- |
| `run` | 对照 ONNX Runtime CPU 的逐轮输出并回放。加速器执行提供程序需要相应 SDK。 | [test_onnxrt](../tests/backends/test_onnxrt.py) |
| `convert` | 与 Polygraphy 对照 FP16 图转换。构建引擎需要相应运行时。 | [test_fp16](../tests/backends/test_fp16.py) |
| `inspect model` | 离线读取图结构、属性和权重，导出交互式 HTML。 | [test_graph](../tests/backends/test_graph.py) |
| `inspect data` | 检查流式输入和含非有限值的摘要，文本排版有差异。 | [test_inspect_data](../tests/test_inspect_data.py) |
| `inspect tactics` | 读取已记录的布局和精确的 64 位策略编号。采集需构建引擎。 | [test_tactics](../tests/test_tactics.py) |
| `inspect capability` | 设备测试。检查 TensorRT 解析器对正常图和异常图的判定，引擎构建另行验证。 | [test_tensorrt](../tests/accelerators/test_tensorrt.py) |
| `inspect diff-tactics` | 比较正常和异常策略集合。候选差异仍需在设备上复现。 | [test_tactics](../tests/test_tactics.py) |
| `inspect sparsity` | 检查可处理权重的 2:4 稀疏性，严格模式下拒绝稠密权重。 | [test_sparse](../tests/backends/test_sparse.py) |
| `check lint` | 检查正常、异常及依赖运行时判定的图。执行阶段需要 ONNX Runtime。 | [test_graph](../tests/backends/test_graph.py) |
| `check accuracy` | 交换已保存的评分。复查依赖首次运行保存的相关统计量。 | [test_accuracy](../tests/test_accuracy.py) |
| `surgeon extract` | 按符号维度裁剪图，必要时提供无法推断的边界元数据。 | [test_surgeon](../tests/backends/test_surgeon.py) |
| `surgeon sanitize` | 折叠常量，验证某一分支失败时的恢复路径。 | [test_fold_partitions](../tests/backends/test_fold_partitions.py) |
| `surgeon insert` | 插入或替换节点，并保留其他消费者。 | [test_surgeon](../tests/backends/test_surgeon.py) |
| `surgeon prune` | 对照 Polygraphy 的 2:4 剪枝结果，验证幂等性。 | [test_sparse](../tests/backends/test_sparse.py) |
| `surgeon weight-strip` | 去除指定权重，保留标记及无关初始化器。 | [test_sparse](../tests/backends/test_sparse.py) |
| `surgeon weight-reconstruct` | 依据标记生成替代权重，无法还原原始训练值。 | [test_sparse](../tests/backends/test_sparse.py) |
| `template trt-network` | 检查 Python 网络模板中的解析器标志。实际解析依赖 TensorRT。 | [test_trt_parser](../tests/test_trt_parser.py) |
| `template trt-config` | 对照配置模板的调用记录。实际构建取决于 SDK 和硬件。 | [test_trt_controls](../tests/test_trt_controls.py) |
| `template onnx-gs` | 导出 GraphSurgeon 脚本并在独立 Python 进程中复跑。 | [test_template_onnx](../tests/backends/test_template_onnx.py) |
| `template shard-hints` | 交换已支持的投影和注意力模式的切分提示，在 CPU 上检查元数据。 | [test_shard](../tests/backends/test_shard.py) |
| `debug build` | 设备测试。重复构建 TensorRT 引擎并用检查命令分类结果。 | [test_debug_trt](../tests/accelerators/test_debug_trt.py) |
| `debug precision` | 设备测试。搜索逐层精度，恢复检查点并与 Polygraphy 对照。 | [test_debug_trt](../tests/accelerators/test_debug_trt.py) |
| `debug reduce` | 用外部检查缩减 ONNX 失败样本，重新验证最终复现文件。 | [test_reduce](../tests/backends/test_reduce.py) |
| `debug repeat` | 按退出码和输出模式分类，保存产物并跨工具恢复回放。 | [test_debug](../tests/test_debug.py) |
| `data concat` | 按顺序追加输入样本或已保存的逐轮结果。 | [test_data](../tests/test_data.py) |
| `data merge` | 按轮次合并具名张量。替换同名张量需显式指定。 | [test_data](../tests/test_data.py) |
| `plugin match` | 用原生规则或显式启用的 Python 钩子匹配子图。 | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin list` | 列出选定图中的匹配结果并过滤原生规则。 | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin replace` | 验证改写，拒绝过期或不安全的匹配。 | [test_plugin](../tests/backends/test_plugin.py) |
| `plugin autotune` | 先排除输出错误再比较延迟。CPU 性能结果仅适用于测试主机。 | [test_plugin](../tests/backends/test_plugin.py) |
| `multi-device shard` | 生成分片并在 CPU 上模拟两个进程。设备集合通信仍需相应运行时。 | [test_shard](../tests/backends/test_shard.py) |

### 待核对的参数拼写

命令解析器共声明 277 种长参数，含 `--help`，不含根命令的版本参数。扫描 MoonBit 命令行实现中带引号的长参数，排除测试后，有 29 个别名组的全部长参数均未匹配，共 32 种拼写。同名参数可能出现在无关命令中，这些数字仅反映拼写，无法证明兼容性。

| 范围 | 整组未匹配的长参数 |
| --- | --- |
| 日志与详细程度 | `--log-file`, `--log-format`, `--quiet`, `--silent`, `--verbose`, `--verbosity` |
| 模型类型与导出 | `--model-type`, `--save-onnx` |
| 交互式绘图与图查看服务 | `--show-error-metrics-plot`, `--show-heatmaps`, `--visual`, `--visual-port` |
| TF-TRT 转换 | `--tftrt`, `--use-tftrt`, `--dynamic-op`, `--minimum-segment-size` |
| DLA 与 GPU 回退 | `--allow-gpu-fallback`, `--dla-workspace-allocation-strategy`, `--enable-uint8-asymmetric-quantization-dla`, `--use-dla` |
| TensorRT 构建与部署 | `--engine-capability`, `--load-runtime`, `--quantization-flags`, `--runtime-platform`, `--strip-plan`, `--trt-safety-restricted` |
| TensorRT 配置和网络钩子 | `--trt-config-script`, `--trt-config-postprocess-script`, `--trt-cpps`, `--trt-network-postprocess-script`, `--trt-npps` |
| 解析器分区 | `--with-partitioning` |

[TensorRT 参数别名](TENSORRT.md#polygraphy-参数别名)有单独的[行为测试](../tests/test_trt_aliases.py)，对照 Polygraphy 生成的脚本，核对工作区大小，并验证三种模型查看方式生成相同的离线报告。

部分需求已有离线实现。`--save-heatmaps` 和 `--save-error-metrics-plot` 可保存 [SVG 报告](../tests/test_plots.py)，`inspect model --save-visual` 可保存 [HTML](../tests/backends/test_graph.py)。

### 库源码对应关系

脚本在 `tools` 以外的 17 个目录找到 210 个带 `@mod.export(...)` 或 `@export(...)` 装饰器的顶层类和函数。再次导出、动态生成的辅助函数及无装饰器的接口不计入。后两列指出相关 MoonBit 代码及实现边界。可根据 JSON 中的路径在[固定版本源码](https://github.com/NVIDIA/TensorRT/tree/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy/polygraphy)核对定义。

| 上游目录 | 定义数 | MoonBit 代码 | 范围 |
| --- | ---: | --- | --- |
| `backend/base` | 2 | [backend/base](../backend/base) | 运行器生命周期、激活、元数据及推理。 |
| `backend/common` | 3 | [data/script](../data/script) | 字节读写使用 MoonBit 库。受信任的脚本钩子具有明确的参数约定。 |
| `backend/onnx` | 12 | [backend/onnx](../backend/onnx) | 读写和编辑图。部分形状推断和折叠步骤依赖可选运行时。 |
| `backend/onnxrt` | 2 | [backend/onnxrt](../backend/onnxrt) | 通过 ONNX Runtime C API 创建原生会话并选择执行提供程序。 |
| `backend/pluginref` | 1 | [backend/pluginref](../backend/pluginref) | 参考执行覆盖已注册的算子。 |
| `backend/pyt` | 1 | [backend/pyt](../backend/pyt) | PyTorch 运行器通过可选的 Python 工作进程运行。 |
| `backend/tensorrt_rtx` | 1 | [backend/tensorrt_rtx](../backend/tensorrt_rtx) | TensorRT-RTX 构建和缓存控制。执行需要兼容硬件。 |
| `backend/tf` | 10 | [backend/tf](../backend/tf) | 运行图并导出特定模型。适配器尚未提供 TF-TRT 转换。 |
| `backend/trt` | 33 | [backend/trt](../backend/trt) | 通过可选原生桥接进行解析、构建、引擎读写、插件加载和执行。支持情况取决于 SDK 版本。 |
| `common` | 2 | [common](../common) | 张量元数据与存储。数据布局有明确约束。 |
| `comparator` | 33 | [comparator](../comparator) | 逐元素比较、统计量、指标、排名及多轮结果。根包提供常见用法。 |
| `cuda` | 6 | [cuda](../cuda) | 可选的流、缓冲区和设备间传输。GPU 验证单独执行。 |
| `datatype` | 2 | [datatype](../datatype) | 数值类型名称及编码。每种文件格式都有支持范围。 |
| `exception` | 3 | [lib.mbt](../lib.mbt) | MoonBit 用 `InputError` 等类型表达错误，调用方使用 `raise` 和 `catch` 处理。 |
| `func` | 2 | [comparator/script](../comparator/script) | 通过函数和显式脚本钩子实现部分流程。没有直接对应的 Python 装饰器接口。 |
| `json` | 7 | [json](../json) | 按约定的文档格式解析和写入，不提供任意 Python 对象编解码。 |
| `util` | 90 | [data](../data) | 数组、文件和迭代操作分布在各个包内，没有通用的 Python 工具命名空间。 |
