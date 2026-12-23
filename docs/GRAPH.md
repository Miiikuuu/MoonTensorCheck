# ONNX graph tools

[English](#english) · [简体中文](#简体中文)

## English

### Inspect and check a graph

Use the [example environment](BACKENDS.md#english) and a fresh directory. To inspect your own model, replace the model path and skip generation. Only the last two commands need ONNX Runtime.

```sh
python examples/onnxrt/generate.py target/graph-demo
moon run cmd/moontensorcheck -- inspect model target/graph-demo/baseline.onnx --show layers attrs weights
moon run cmd/moontensorcheck -- inspect model target/graph-demo/baseline.onnx --graph --json --save-visual target/graph-demo/model.html
moon run cmd/moontensorcheck -- check lint target/graph-demo/baseline.onnx --static --json
moon run cmd/moontensorcheck -- inspect runtime --json
moon run cmd/moontensorcheck -- check lint target/graph-demo/baseline.onnx --dim batch 3 --threads 1 --output target/graph-demo/lint.json
```

Expect three nodes in order, Relu, Add and ReduceSum. The bias is a scalar and `axes` contains the integer 1. Open `model.html` locally, search for `ReduceSum` and press Enter. Follow `y` back to its producer and inspect `bias`. The HTML contains tensor names, attributes and shapes. Treat it as model information when sharing.

- `--graph` decodes the ONNX protobuf in MoonBit. `--show weights` materializes all dense inline initializers and can require significant memory. The static reader never follows external weight paths. Ordinary `inspect model` uses the runtime's view of the input and output contracts.
- `check lint --static` checks top-level graph definitions, required metadata, domain imports, node order, unique tensor producers, attributes and supported initializer payloads. It preserves scalar shapes (`[]`), unknown rank (absent `shape`), anonymous dynamic axes (`-1`) and named dimensions.
- Default lint also opens a session and executes generated inputs or `--load-inputs`. One execution cannot cover unvisited conditional branches. Static inspection alone does not validate operator schemas. `inspect runtime` lists the installed build's providers. Confirm hardware support by [executing a model](BACKENDS.md#use-an-accelerator).
- The CLI returns 0 for a pass including warnings, 1 for a reported model failure and 2 for invalid arguments, I/O or an unavailable runtime. Reports retain `summary` and `lint_entries`. Blocked dependants appear in `summary.skipped`. If a runtime error cannot be attributed to a specific node, the report keeps a graph-level diagnostic.

The [MoonBit API](../backend/onnx/pkg.generated.mbti) exposes `parse`, `Model::info`, `Model::lint`, `Model::weight` and `Model::visualize`. The parser retains opaque fields and reads length-delimited data through byte views. It accepts standard ONNX wire types 0, 1, 2 and 5 and rejects malformed lengths, duplicate scalar fields it decodes and dimensions outside Int32. [Examples and differential tests](../tests/backends/test_graph.py) run against ONNX and Polygraphy.

## 简体中文

### 查看并检查计算图

按[示例环境](BACKENDS.md#简体中文)准备依赖，选择一个新目录。已有 ONNX 模型时可以跳过生成步骤并替换路径。只有最后两条命令需要 ONNX Runtime。

```sh
python examples/onnxrt/generate.py target/graph-demo
moon run cmd/moontensorcheck -- inspect model target/graph-demo/baseline.onnx --show layers attrs weights
moon run cmd/moontensorcheck -- inspect model target/graph-demo/baseline.onnx --graph --json --save-visual target/graph-demo/model.html
moon run cmd/moontensorcheck -- check lint target/graph-demo/baseline.onnx --static --json
moon run cmd/moontensorcheck -- inspect runtime --json
moon run cmd/moontensorcheck -- check lint target/graph-demo/baseline.onnx --dim batch 3 --threads 1 --output target/graph-demo/lint.json
```

示例图按顺序包含 Relu、Add 和 ReduceSum 三个节点。偏置为标量，`axes` 包含整数 1。在本地打开 `model.html`，搜索 `ReduceSum` 后按回车。点击输入 `y` 可以回溯到生成它的 Add 节点并查看 `bias`。页面包含张量名称、算子属性和形状，分享时请按模型信息处理。

- `--graph` 直接用 MoonBit 解析 ONNX。`--show weights` 会展开全部内嵌稠密权重，大模型可能需要较多内存。静态检查不会访问模型指向的外部权重文件。普通 `inspect model` 通过运行库获取模型的输入和输出要求。
- `check lint --static` 检查顶层图定义、元数据、算子集、节点顺序、张量生产者是否唯一、属性和支持的权重内容。标量为 `[]`，未知秩省略 `shape`，未命名的动态维度用 `-1` 表示，符号维度保留名称。
- 默认检查还会打开会话，执行自动生成的输入或由 `--load-inputs` 传入的数据。单次运行无法覆盖未选择的条件分支，静态检查也不覆盖全部算子语义。`inspect runtime` 列出当前运行库提供的后端，验证硬件还需[实际运行模型](BACKENDS.md#使用加速器)。
- 包含警告的通过结果返回 0，模型检查失败返回 1，参数、文件或运行库不可用等错误返回 2。报告保留 `summary` 和 `lint_entries`，受上游失败影响的节点列在 `summary.skipped` 中。运行时错误无法定位到单个节点时，会记录整图错误。

[MoonBit 接口](../backend/onnx/pkg.generated.mbti)提供 `parse`、`Model::info`、`Model::lint`、`Model::weight` 和 `Model::visualize`。解析器保留未知字段，通过字节视图读取变长数据，支持 ONNX 使用的 0、1、2、5 四种编码。字段长度错误、已解析的单值字段重复或维度超出 Int32 范围时会报错。[测试](../tests/backends/test_graph.py)使用 ONNX 和 Polygraphy 对照。
