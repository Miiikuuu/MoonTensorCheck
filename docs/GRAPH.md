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

### Trace and edit intermediate tensors

Use the models generated above. These commands keep the source intact and refuse to overwrite a destination. The first run includes `positive` alongside `y` and `sum`. The next two commands split the graph at `positive`. The head now returns the exact input required by the tail. Inserting `Neg` on `y` changes both `y` and its downstream row sums. The last command sets the batch size to three.

```sh
moon run cmd/moontensorcheck -- run target/graph-demo/baseline.onnx --threads 1 --onnx-outputs mark all --dim batch 3 --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --outputs positive:auto -o target/graph-demo/head.onnx --verify
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --inputs positive:auto:auto -o target/graph-demo/tail.onnx --verify
moon run cmd/moontensorcheck -- surgeon insert target/graph-demo/baseline.onnx --op Neg --name flip --inputs y --outputs y -o target/graph-demo/negated.onnx --verify
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/baseline.onnx --shape x 3,2 --toposort --cleanup --verify -o target/graph-demo/fixed.onnx
```

- Select just the activations with `--onnx-outputs-by-type Relu`, or use quoted globs such as `--onnx-outputs '*' --onnx-exclude-outputs 's*'`. Marking all skips Constant nodes and omitted optional outputs. Only top-level outputs are exposed.
- Use `--no-shape-inference` with explicit input metadata such as `--inputs 'positive:[batch,2]:float32'` for offline cuts. When metadata is missing, the default probes a temporary model with ONNX Runtime. Use `--shape-inference` after changing an operator's output type or shape. `--verify` opens the edited model before writing. Check numerical equivalence separately.
- `--cleanup` removes unreachable producers. Add `--trim-inputs` to remove unused inputs. Dependencies from nested graphs are preserved. Insertion rejects rewiring a capture that would require rewriting the nested graph. `--attrs alpha=0.25` supplies a float attribute. Integers, text and homogeneous lists are supported.

### Infer shapes with ONNX

Use `--no-onnxruntime-shape-inference` to run the schema-based shape inference in the Python `onnx` package. It preserves symbolic axes where the operator rules allow it. For example, the following cut exposes `positive` as a float32 input with shape `[batch,2]`. The same subgraph can still accept different batch sizes.

```sh
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --no-onnxruntime-shape-inference --inputs positive:auto:auto -o target/graph-demo/symbolic.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/symbolic.onnx --graph --json
```

Select a Python environment with `onnx` installed using `MTC_PYTHON`. The default is `python`. The CLI runs the interpreter in isolated mode and removes its temporary models after use. Reserve disk space for the original and inferred graph with embedded weights. Static inference requires no model execution. It can leave data-dependent extents unresolved. The [Iris walkthrough](../examples/integrations/README.md#english) compares three batch sizes with Polygraphy and the original export.

This option works with `surgeon sanitize`, `extract`, `insert`, ONNX output in `convert` and [`debug reduce`](DEBUG.md#english). When an inserted operator or a new input type changes a tensor, static inference updates downstream types while retaining the graph inputs and port documentation. For example, the command below converts `y` to int64. Its consumer `ReduceSum` now produces an int64 `sum` as well.

```sh
moon run cmd/moontensorcheck -- surgeon insert target/graph-demo/baseline.onnx --op Cast --attrs to=7 --inputs y --outputs y --no-onnxruntime-shape-inference -o target/graph-demo/integer.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/integer.onnx --graph --json
```

Use `--no-shape-inference` when existing annotations are sufficient. Verification and constant evaluation still use ONNX Runtime. See the [static inference tests](../tests/backends/test_static_shapes.py) for coverage with the native runtime unavailable.

### Infer shapes from one sample

When an output length depends on input values, use `--force-fallback-shape-inference` with `surgeon sanitize` or `surgeon extract`. The [Range example](../examples/onnxrt/limits.py) below takes the scalar `requested` and emits that many indices. The saved model declares an output of shape `[5]`. The comparison checks all five values against the original graph.

```sh
python examples/onnxrt/limits.py target/graph-demo/range.onnx
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/range.onnx --force-fallback-shape-inference --values requested 5 --verify -o target/graph-demo/range5.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/range5.onnx --graph --json
moon run cmd/moontensorcheck -- run target/graph-demo/range.onnx target/graph-demo/range5.onnx --threads 1 --values requested 5 --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --force-fallback-shape-inference --model-input-shapes 'x:[3,2]' --inputs positive:auto:auto --verify -o target/graph-demo/tail3.onnx
```

**Keep the original model for other inputs.** This command specializes dynamic axes to the first feed. Even inputs with the same shape can produce different output sizes. For example, `NonZero` counts nonzero entries. The recorded sizes apply only to the sampled case. Specialization leaves the operators intact and never clips values.

- Supply generated inputs with `--values`, `--dim` or `--seed`, replay `--load-inputs PATH`, or run a trusted `--data-loader-script FILE.py[:FUNC]`. Pick one source. The script runs with your permissions. The probe requests only the first feed.
- In `extract`, `--model-input-shapes` (`--model-inputs`) describes the **original** inputs for the generator. The new graph above starts at `positive` with shape `[3,2]`. Explicit cut metadata takes precedence. In `sanitize`, `--override-input-shapes` (`--override-inputs`) updates the graph inputs before inference. Both accept `--input-shapes` as a shorthand.
- The [native API](../backend/onnxrt/shape.mbt) reads output types and dimensions from one ONNX Runtime execution. A full probe can retain all top-level activations in the runtime. For a large graph, extract only the cut points you need. Loading the weights is required. Use the ordinary shape-inference flags separately.

See the [Polygraphy comparisons](../tests/backends/test_fallback_shapes.py) for saved inputs, zero-length outputs, scalar values and stale metadata.

### Fold a constant expression

The example computes the scalar bias as `0.0625 + 0.0625`. Folding turns the extra Add into one initializer, leaving three nodes. All three iterations should pass at zero tolerance.

```sh
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --fold-size-threshold 1K --verify -o target/graph-demo/folded.onnx
moon run cmd/moontensorcheck -- run target/graph-demo/foldable.onnx target/graph-demo/folded.onnx --threads 1 --dim batch 7 --iterations 3 --atol 0 --rtol 0 --json
```

The editor folds an allowlist of deterministic numeric operators and known slices of Shape. It retains runtime inputs, overridable weights, random operations, control flow and custom operators. `--no-fold-shapes` disables shape folding. `--num-passes N` limits passes, otherwise folding stops when the node count stabilizes. `--fold-size-threshold` accepts a byte count or a binary K, M or G suffix. It limits each retained tensor. The evaluator may still allocate larger working buffers. [Graph edits](../tests/backends/test_surgeon.py) and [folding](../tests/backends/test_fold.py) are checked with the ONNX checker, Polygraphy and CPU execution.

#### Isolate constant evaluation failures

When the default single probe fails, add `--partitioning basic` to evaluate independent constant producers separately. The CLI keeps the failing operation and reports failed evaluations on standard error. Use `--partitioning recursive` to try folding its constant inputs too. Both modes require `--fold-constants`. Each producer is scheduled at most once per pass, including producers shared by multiple failed branches.

```sh
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --partitioning basic --verify -o target/graph-demo/basic.onnx
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --partitioning recursive --verify -o target/graph-demo/recursive.onnx
moon run cmd/moontensorcheck -- run target/graph-demo/foldable.onnx target/graph-demo/basic.onnx target/graph-demo/recursive.onnx --threads 1 --dim batch 7 --iterations 3 --atol 0 --rtol 0 --json
```

For example, if a Gather uses an invalid index after a constant Mul, both modes can still fold an unrelated Add. Recursive mode also folds the Mul. The Gather remains in the model and the invalid index still needs correction. [The regression test](../tests/backends/test_fold_partitions.py) corrects the index in each result and compares every output. Use `--verify` to require the final graph to load. Graph errors, a missing runtime and inconsistent output names or counts remain errors.

The [portable API](../backend/onnx/pkg.generated.mbti) accepts `partitioning=Basic` or `partitioning=Recursive` and an optional `on_failure` callback with output names and a reason. The [native evaluator](../backend/onnxrt/pkg.generated.mbti) opens one temporary session per probe. More partitions can take longer on a fully supported graph. See the [benchmark](../benchmarks/README.md#partitioned-constant-folding).

### Limit data-dependent sizes

For a model with a runtime-controlled output length, apply an upper bound only when clipping is part of the intended behavior. The [example](../examples/onnxrt/limits.py) takes an int64 scalar, routes it through `limit` and uses it as the exclusive upper end of [Range](https://onnx.ai/onnx/operators/onnx__Range.html).

```sh
python examples/onnxrt/limits.py target/limits-demo/original.onnx
moon run cmd/moontensorcheck -- inspect model target/limits-demo/original.onnx --list-unbounded-dds --json
moon run cmd/moontensorcheck -- surgeon sanitize target/limits-demo/original.onnx --set-unbounded-dds-upper-bound limit:4 -o target/limits-demo/bounded.onnx --verify
moon run cmd/moontensorcheck -- run target/limits-demo/original.onnx target/limits-demo/bounded.onnx --values requested 3 --threads 1 --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- run target/limits-demo/bounded.onnx --values requested 7 --threads 1 --json
```

The inspection reports `unbounded_dds` as `["limit"]`. Both models return `[0, 1, 2]` for a request of 3. A request of 7 returns `[0, 1, 2, 3]` from the edited graph. The inserted [Min](https://onnx.ai/onnx/operators/onnx__Min.html) limits the value seen by every consumer. A bound on each component of a shape vector does not cap the total allocation.

Pass the same bound to `run` to edit an ONNX source in memory or to `convert` to write a new ONNX model. A saved engine cannot be edited this way.

Prepare a top-level graph with inferred types and folded constants. Use `--set-unbounded-dds-upper-bound 1000 limit:4` for a default and an override. Default discovery tracks new symbolic output dimensions and unknown ranks on Range (limit), Pad (pads), Resize (sizes), Tile (repeats) and Expand (shape). It skips directly supplied inputs, constants and existing Min controls. Named limits require a typed node output and can also target a statically shaped tensor. Integer Min requires opset 12 or later. The MoonBit API exposes `model.unbounded_dds_tensors()` and `model.set_upper_bound({ "": 1000L, "limit": 4L })`.

### Check sparsity and generate synthetic weights

Use the 8 × 4 matrix generated above. Its eight groups of four initially violate the 2:4 pattern. After pruning, each group has at least two zeros. Strip the weight and generate a proxy with the same dimensions, storage type and sparsity. Both `--require-sparse` checks should pass.

```sh
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/matrix.onnx --json
moon run cmd/moontensorcheck -- surgeon prune target/graph-demo/matrix.onnx -o target/graph-demo/sparse.onnx --verify
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/sparse.onnx --require-sparse
moon run cmd/moontensorcheck -- surgeon weight-strip target/graph-demo/sparse.onnx -o target/graph-demo/stripped.onnx
moon run cmd/moontensorcheck -- surgeon weight-reconstruct target/graph-demo/stripped.onnx --seed 42 -o target/graph-demo/proxy.onnx --verify
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/proxy.onnx --require-sparse
```

- `inspect sparsity` reports the reduction axis and number of violating groups for each eligible weight. `--require-sparse` returns 1 if none qualify or any eligible weight fails. Look for skipped weights in `skipped`. The checker follows Conv, Gemm and MatMul through casts, Q/DQ and transposes. An ambiguous reduction axis prevents pruning.
- `surgeon prune` keeps the largest absolute values in each group of four. It supports float32, float16 and bfloat16 and rejects nonfinite weights. Pruning can reduce accuracy. Use the result to test sparse execution.
- `weight-strip` removes selected tensor payloads and marks the file `TRT_WEIGHTLESS`. This file needs reconstruction before inference. It may still contain other weights and identifying information. Pass `--exclude-list FILE` to pruning or stripping to skip specific initializer names, one per line.
- `weight-reconstruct` generates synthetic values with NumPy RandomState draw order. Original values are lost. The default seed is 1 and the default total allocation limit for new payloads is 512 MiB. Set `--max-bytes 1G` to raise the limit. [Cross-tool tests](../tests/backends/test_sparse.py) exchange stripped files with Polygraphy.

### Split and repack an ONNX model

Write the 128-byte matrix to `weights.bin` next to the new graph. Inspect the location, repack the model and compare all three forms at zero tolerance. Both output paths must be new.

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/matrix.onnx -o target/graph-demo/separate.onnx --save-external-data weights.bin --external-data-size-threshold 0 --verify
moon run cmd/moontensorcheck -- inspect model target/graph-demo/separate.onnx --graph --json
moon run cmd/moontensorcheck -- convert target/graph-demo/separate.onnx -o target/graph-demo/inline.onnx --verify
moon run cmd/moontensorcheck -- run target/graph-demo/matrix.onnx target/graph-demo/separate.onnx target/graph-demo/inline.onnx --threads 1 --iterations 3 --dim batch 7 --atol 0 --rtol 0
```

Conversion and surgery resolve external data relative to the source graph. Use `--external-data-dir DIR` if the files moved. Static `inspect model --graph` only reports references. Pass `--show weights --external-data-dir DIR` to load values. Native editing accepts relative regular files, rejects parent traversal and symlinks in referenced paths, and checks offsets, lengths, shapes and dtypes. The importer does not verify optional checksums. Use trusted models and directories.

The export threshold defaults to 1024 bytes. Some shape-control inputs such as reduction axes must stay inline for runtime shape inference. Export only moves dense top-level initializers. Import also resolves external tensors in attributes and nested graphs. File offsets can exceed 2 GiB. The embedded result must fit a MoonBit buffer. [File tests](../tests/backends/test_external.py) exercise malformed references and relocation.

#### Save one file per weight

The affine example multiplies by an 8 × 4 matrix and adds a four-element bias. Save both weights separately, inspect the references and cut at the intermediate tensor `projected`. The two inspections show files `.0` and `.1` first, then only `.1` for the bias. The last command checks the complete graph against the original.

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/affine.onnx -o target/graph-demo/split-affine.onnx --save-external-data --no-save-all-tensors-to-one-file --external-data-size-threshold 0 --verify
moon run cmd/moontensorcheck -- inspect model target/graph-demo/split-affine.onnx --ignore-external-data --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/split-affine.onnx --inputs 'projected:[batch,4]:float32' --ignore-external-data -o target/graph-demo/add.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/add.onnx --ignore-external-data --json
moon run cmd/moontensorcheck -- run target/graph-demo/affine.onnx target/graph-demo/split-affine.onnx --threads 1 --dim batch 2 --iterations 3 --atol 0 --rtol 0
```

`--no-save-all-tensors-to-one-file` changes how external weights are written. The default prefix is the output basename plus `.data`. Use `--save-external-data weights` for `weights.0`, `weights.1` and so on. Each file starts at offset zero. Names follow initializer order and never use tensor names as paths. If a file already exists or verification fails, the exporter removes only the files it just created. Without external export the flag has no effect.

`--ignore-external-data` works with `inspect model`, ONNX `convert` and `surgeon extract`, `insert` or `sanitize`. It preserves relative references without opening the weight files. If you move the result, supply the remaining files relative to its new directory before inference. Declare cut-point metadata explicitly when needed. Verification, shape inference, folding, FP16 conversion and external weight I/O require a separate step. With weights available, `--do-shape-inference` is an alias for `--shape-inference`.

Library users can call [`model.external_layout("weights", all_tensors_to_one_file=false)`](../backend/onnx/pkg.generated.mbti). Serialize `layout.model` and write the byte views in each file's `parts` to its `location` in order. [Cross-tool tests](../tests/backends/test_external_layout.py) reopen both formats with Polygraphy and ONNX Runtime.

Use `model.external_ranges()` for 64-bit offsets and lengths without allocating any weight data. A test preserves a 16 GiB reference at a 4 GiB offset with the file absent. `model.external_data()` still requires each slice to fit a single MoonBit buffer. Repacking also requires the combined graph to fit in memory.

### Convert FP32 operators to FP16

Keep the public FP32 contract and convert eligible computations and weights. The model exposes `y` and uses it internally for a reduction. One cast restores the public output. The reduction reads the internal half-precision value. Four comparisons should pass at this example's absolute tolerance.

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/changed.onnx --fp-to-fp16 -o target/graph-demo/half.onnx --verify
moon run cmd/moontensorcheck -- run target/graph-demo/changed.onnx target/graph-demo/half.onnx --threads 1 --dim batch 64 --iterations 4 --range -2 2 --rtol 0 --atol 0.005
```

`run --fp-to-fp16` applies the same transformation in memory. The [operator list](../backend/onnx/fp16.mbt) is conservative. Unsupported operators and subgraphs keep their original precision. If intermediate types are missing, the CLI uses ONNX Runtime for type inference unless disabled. Nonzero finite FP32 constants are clipped in magnitude to [1e−7, 1e4] before rounding. Check accuracy with representative inputs. CPU runtimes may promote computations to FP32. See [conversion tests](../tests/backends/test_fp16.py).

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

### 跟踪和编辑中间张量

接着使用上面生成的模型。每条编辑命令都写入新文件，已有文件不会被覆盖。首条命令同时输出 `positive`、`y` 和 `sum`。接下来在 `positive` 处分成两段，前半段输出正好可以作为后半段输入。然后在 `y` 上插入 Neg，`y` 和下游行和都会变号。最后把批大小固定为 3。

```sh
moon run cmd/moontensorcheck -- run target/graph-demo/baseline.onnx --threads 1 --onnx-outputs mark all --dim batch 3 --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --outputs positive:auto -o target/graph-demo/head.onnx --verify
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --inputs positive:auto:auto -o target/graph-demo/tail.onnx --verify
moon run cmd/moontensorcheck -- surgeon insert target/graph-demo/baseline.onnx --op Neg --name flip --inputs y --outputs y -o target/graph-demo/negated.onnx --verify
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/baseline.onnx --shape x 3,2 --toposort --cleanup --verify -o target/graph-demo/fixed.onnx
```

- 用 `--onnx-outputs-by-type Relu` 只查看激活值，或用带引号的通配符 `--onnx-outputs '*' --onnx-exclude-outputs 's*'` 筛选。全选跳过 Constant 和省略的可选输出，仅暴露顶层图中的张量。
- 离线提取时用 `--no-shape-inference` 和 `--inputs 'positive:[batch,2]:float32'` 显式指定输入。默认在元数据缺失时用 ONNX Runtime 探测临时图。算子输出类型或形状改变后可加 `--shape-inference`。`--verify` 会在写文件前尝试打开模型，数值一致性仍需另行比较。
- `--cleanup` 移除不影响输出的节点，配合 `--trim-inputs` 可以去掉未使用的输入。工具保留嵌套子图对外层张量的依赖。插入算子时，若需同时改写子图里的捕获变量，会明确报错。`--attrs alpha=0.25` 传递浮点属性，也可使用整数、字符串和同类元素列表。

### 用 ONNX 静态推断形状

添加 `--no-onnxruntime-shape-inference` 后，Python 的 `onnx` 包会根据算子定义推断形状。算子规则允许时，符号维度会保留。下面的子图以 `positive` 为输入，类型为 float32，形状为 `[batch,2]`，可继续处理不同的批量大小。

```sh
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --no-onnxruntime-shape-inference --inputs positive:auto:auto -o target/graph-demo/symbolic.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/symbolic.onnx --graph --json
```

用 `MTC_PYTHON` 指向装有 `onnx` 的 Python 解释器，默认命令为 `python`。CLI 以隔离模式启动解释器，结束后清理临时模型。请为推断前后两份嵌入权重的模型预留磁盘空间。静态分析无需执行模型，部分依赖输入值的维度可能仍然未知。[Iris 示例](../examples/integrations/README.md#简体中文)用三种批量大小对照 Polygraphy 和原模型。

此选项支持 `surgeon sanitize`、`extract`、`insert`、`convert` 输出 ONNX 模型和 [`debug reduce`](DEBUG.md#简体中文)。插入算子或更改子图输入类型后，静态推断会更新受影响的下游类型，并保留图输入和端口注释。下面的命令把 `y` 转换成 int64，使用它的 `ReduceSum` 也会输出 int64 的 `sum`。

```sh
moon run cmd/moontensorcheck -- surgeon insert target/graph-demo/baseline.onnx --op Cast --attrs to=7 --inputs y --outputs y --no-onnxruntime-shape-inference -o target/graph-demo/integer.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/integer.onnx --graph --json
```

如果现有标注足够，可用 `--no-shape-inference` 跳过推断。模型验证和常量求值仍使用 ONNX Runtime。[静态推断测试](../tests/backends/test_static_shapes.py)覆盖了原生运行库不可用的环境。

### 用一组样本推断形状

如果输出长度依赖输入值，可在 `surgeon sanitize` 或 `surgeon extract` 中加入 `--force-fallback-shape-inference`。下面的 [Range 示例](../examples/onnxrt/limits.py)根据标量 `requested` 生成相应数量的下标。保存的模型将输出形状声明为 `[5]`，对照命令逐项核对这五个值。

```sh
python examples/onnxrt/limits.py target/graph-demo/range.onnx
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/range.onnx --force-fallback-shape-inference --values requested 5 --verify -o target/graph-demo/range5.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/range5.onnx --graph --json
moon run cmd/moontensorcheck -- run target/graph-demo/range.onnx target/graph-demo/range5.onnx --threads 1 --values requested 5 --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/baseline.onnx --force-fallback-shape-inference --model-input-shapes 'x:[3,2]' --inputs positive:auto:auto --verify -o target/graph-demo/tail3.onnx
```

**处理其他输入时请保留原模型。** 命令根据第一组输入把动态维度固定下来。即使两次输入的形状相同，输出尺寸也可能不同，例如 `NonZero` 的结果长度取决于非零元素的个数。记录的尺寸只适用于当前样本，原有算子保持不变，数值也不会被截断。

- 选择一种输入来源。用 `--values`、`--dim` 或 `--seed` 生成输入，用 `--load-inputs PATH` 回放，或执行可信的 `--data-loader-script FILE.py[:FUNC]`。脚本以当前用户的权限运行，探测只请求第一组输入。
- `extract` 的 `--model-input-shapes`（别名 `--model-inputs`）为生成器指定**原模型**的输入形状。上面的子图从 `positive` 开始，输入形状为 `[3,2]`。显式指定的切点信息优先。`sanitize` 的 `--override-input-shapes`（别名 `--override-inputs`）在推断前更新图的输入。两个子命令都支持简写 `--input-shapes`。
- [原生接口](../backend/onnxrt/shape.mbt)通过一次 ONNX Runtime 执行读取输出类型和维度。完整探测时运行库可能同时保留所有顶层激活值。处理大图时，建议用 `extract` 只请求所需切点。必须加载权重，普通形状推断选项需单独使用。

[Polygraphy 对照测试](../tests/backends/test_fallback_shapes.py)覆盖已保存的输入、零长度输出、标量和过期的形状信息。

### 折叠常量表达式

示例模型用 `0.0625 + 0.0625` 计算偏置。折叠后这个额外的 Add 变为一个权重，保留三个节点。下面三轮比较均应在零容差下通过。

```sh
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --fold-size-threshold 1K --verify -o target/graph-demo/folded.onnx
moon run cmd/moontensorcheck -- run target/graph-demo/foldable.onnx target/graph-demo/folded.onnx --threads 1 --dim batch 7 --iterations 3 --atol 0 --rtol 0 --json
```

折叠范围为已支持的确定性数值算子和 Shape 中已知的维度切片。运行时输入、可覆盖权重、随机算子、控制流和自定义算子都会保留。`--no-fold-shapes` 禁止折叠 Shape，`--num-passes N` 限制轮数，默认在节点数稳定时停止。`--fold-size-threshold` 可使用字节数或二进制 K、M、G 后缀，限制每个写回张量的大小，求值时仍可能需要更大的临时内存。[图编辑](../tests/backends/test_surgeon.py)和[常量折叠](../tests/backends/test_fold.py)会经过 ONNX 检查器、Polygraphy 和 CPU 执行验证。

#### 隔离常量求值失败

默认的单次求值出错时，可用 `--partitioning basic` 分别计算各个常量分支。CLI 保留求值失败的算子，将失败次数和首个错误写入标准错误流。改用 `--partitioning recursive` 还会尝试折叠失败算子的常量输入。两种模式都需要 `--fold-constants`。同一个算子即使被多个失败分支共用，每轮最多单独调度一次。

```sh
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --partitioning basic --verify -o target/graph-demo/basic.onnx
moon run cmd/moontensorcheck -- surgeon sanitize target/graph-demo/foldable.onnx --fold-constants --partitioning recursive --verify -o target/graph-demo/recursive.onnx
moon run cmd/moontensorcheck -- run target/graph-demo/foldable.onnx target/graph-demo/basic.onnx target/graph-demo/recursive.onnx --threads 1 --dim batch 7 --iterations 3 --atol 0 --rtol 0 --json
```

例如，常量 Mul 后的 Gather 使用了越界索引。两种模式都能继续折叠独立的 Add，递归模式还会折叠 Mul。Gather 留在图中，越界索引仍需修正。[回归测试](../tests/backends/test_fold_partitions.py)在每份结果里修正索引后逐项对照输出。需要确认最终模型能加载时加 `--verify`。图结构错误、缺少运行库、返回值数量或名称不符仍会报错。

[纯 MoonBit 接口](../backend/onnx/pkg.generated.mbti)支持 `partitioning=Basic` 和 `partitioning=Recursive`，可选的 `on_failure` 回调接收输出名和原因。[原生求值器](../backend/onnxrt/pkg.generated.mbti)每次探测会打开一个临时会话，在所有算子都受支持的模型上，分区可能增加耗时。详见[性能对照](../benchmarks/README.md#分区常量折叠)。

### 限制依赖输入数据的尺寸

输出长度由运行时数据决定时，只有在业务允许截断的情况下才设置上限。[示例](../examples/onnxrt/limits.py)接收 int64 标量，经由 `limit` 传给 [Range](https://onnx.ai/onnx/operators/onnx__Range.html)，用作不包含在结果中的终点。

```sh
python examples/onnxrt/limits.py target/limits-demo/original.onnx
moon run cmd/moontensorcheck -- inspect model target/limits-demo/original.onnx --list-unbounded-dds --json
moon run cmd/moontensorcheck -- surgeon sanitize target/limits-demo/original.onnx --set-unbounded-dds-upper-bound limit:4 -o target/limits-demo/bounded.onnx --verify
moon run cmd/moontensorcheck -- run target/limits-demo/original.onnx target/limits-demo/bounded.onnx --values requested 3 --threads 1 --atol 0 --rtol 0 --json
moon run cmd/moontensorcheck -- run target/limits-demo/bounded.onnx --values requested 7 --threads 1 --json
```

检查报告中 `unbounded_dds` 为 `["limit"]`。输入 3 时，两个模型都输出 `[0, 1, 2]`。输入 7 时，修改后的模型输出 `[0, 1, 2, 3]`。插入的 [Min](https://onnx.ai/onnx/operators/onnx__Min.html) 会影响该张量的所有使用方。限制形状向量中各个元素的取值仍然可能产生很大的张量。

也可用 `run` 对 ONNX 源模型应用同样的上限，只修改内存中的图，或用 `convert` 另存为 ONNX 文件。已生成的引擎无法直接修改。

先完成类型推断和常量折叠。`--set-unbounded-dds-upper-bound 1000 limit:4` 表示默认上限为 1000，`limit` 单独设为 4。自动扫描顶层图中引入新符号维度或未知秩的 Range、Pad、Resize、Tile 和 Expand，对应检查终点、填充量、目标尺寸、重复次数和形状。跳过直接图输入、常量以及已有 Min 的控制值。按名称指定时可以选择静态形状张量，但必须是类型已知的节点输出。整数 Min 需要 opset 12 或更高版本。MoonBit 可调用 `model.unbounded_dds_tensors()` 和 `model.set_upper_bound({ "": 1000L, "limit": 4L })`。

### 检查稀疏性和生成替代权重

示例中的 8 × 4 矩阵有 8 组权重，最初每组都不满足 2:4 规则。剪枝后每组 4 个元素里至少有 2 个为零。剥离这些权重后，可以生成形状、存储类型和稀疏规则相同的替代权重。下面两次 `--require-sparse` 检查都应通过。

```sh
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/matrix.onnx --json
moon run cmd/moontensorcheck -- surgeon prune target/graph-demo/matrix.onnx -o target/graph-demo/sparse.onnx --verify
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/sparse.onnx --require-sparse
moon run cmd/moontensorcheck -- surgeon weight-strip target/graph-demo/sparse.onnx -o target/graph-demo/stripped.onnx
moon run cmd/moontensorcheck -- surgeon weight-reconstruct target/graph-demo/stripped.onnx --seed 42 -o target/graph-demo/proxy.onnx --verify
moon run cmd/moontensorcheck -- inspect sparsity target/graph-demo/proxy.onnx --require-sparse
```

- `inspect sparsity` 给出可检查权重对应的归约轴和不合格组数。没有可检查的权重或有任意一项不合格时，`--require-sparse` 返回 1。跳过原因在 `skipped` 中。支持从 Conv、Gemm、MatMul 经类型转换、量化、反量化和转置回溯权重。共用权重的归约轴冲突时会跳过。
- `surgeon prune` 在每组四个值中保留绝对值最大的两个，支持 float32、float16 和 bfloat16，遇到非有限值报错。剪枝可能降低精度，适合验证稀疏执行流程。
- `weight-strip` 移除选中的权重内容并标记 `TRT_WEIGHTLESS`。文件需要重建才能运行，仍可能包含其他权重和可识别的信息。剪枝和剥离均可传入 `--exclude-list FILE`，每行填写一个要保留的权重名称。
- `weight-reconstruct` 按 NumPy RandomState 的取样顺序生成替代值，无法找回原值。种子默认为 1，新增权重的总大小上限为 512 MiB，可用 `--max-bytes 1G` 调整。[跨工具测试](../tests/backends/test_sparse.py)验证与 Polygraphy 双向交换剥离文件。

### 拆分和重新打包 ONNX 模型

下面先把 128 字节的矩阵写到新模型旁的 `weights.bin`，查看权重位置，再把权重嵌回模型。最后使用零容差对照三种形式。模型和权重文件都要使用新路径。

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/matrix.onnx -o target/graph-demo/separate.onnx --save-external-data weights.bin --external-data-size-threshold 0 --verify
moon run cmd/moontensorcheck -- inspect model target/graph-demo/separate.onnx --graph --json
moon run cmd/moontensorcheck -- convert target/graph-demo/separate.onnx -o target/graph-demo/inline.onnx --verify
moon run cmd/moontensorcheck -- run target/graph-demo/matrix.onnx target/graph-demo/separate.onnx target/graph-demo/inline.onnx --threads 1 --iterations 3 --dim batch 7 --atol 0 --rtol 0
```

转换和编辑默认从原图所在目录加载外部权重。数据文件已移动时可用 `--external-data-dir DIR` 指定目录。静态 `inspect model --graph` 只显示引用，显式传入 `--show weights --external-data-dir DIR` 才会读取内容。原生编辑器只接受相对路径上的普通文件，拒绝引用中的上级目录和符号链接，并校验偏移、长度、形状和数据类型。导入时不验证可选的校验和，请使用可信模型与目录。

默认拆分阈值为 1024 字节。归约轴等参与形状推断的参数保留在模型中。导出只移动顶层稠密权重，导入也能处理属性和嵌套图中的外部张量。文件偏移可超过 2 GiB，重新嵌入后的结果必须能放入一个 MoonBit 字节缓冲区。详见[文件测试](../tests/backends/test_external.py)。

#### 每个权重单独保存

仿射变换示例先乘一个 8 × 4 的矩阵，再加一个有 4 个元素的偏置。下面分别保存两个权重，查看引用，再从中间张量 `projected` 切出后半段。第一次检查能看到 `.0` 和 `.1` 两个文件，第二次只剩偏置文件 `.1`。最后一条命令将拆分后的完整模型与原模型做零容差比较。

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/affine.onnx -o target/graph-demo/split-affine.onnx --save-external-data --no-save-all-tensors-to-one-file --external-data-size-threshold 0 --verify
moon run cmd/moontensorcheck -- inspect model target/graph-demo/split-affine.onnx --ignore-external-data --json
moon run cmd/moontensorcheck -- surgeon extract target/graph-demo/split-affine.onnx --inputs 'projected:[batch,4]:float32' --ignore-external-data -o target/graph-demo/add.onnx
moon run cmd/moontensorcheck -- inspect model target/graph-demo/add.onnx --ignore-external-data --json
moon run cmd/moontensorcheck -- run target/graph-demo/affine.onnx target/graph-demo/split-affine.onnx --threads 1 --dim batch 2 --iterations 3 --atol 0 --rtol 0
```

`--no-save-all-tensors-to-one-file` 改变外部权重的保存方式。默认前缀为输出文件名加 `.data`。指定 `--save-external-data weights` 则生成 `weights.0`、`weights.1` 等文件。每个文件的偏移都为零。文件按初始化张量顺序编号，不把张量名当作路径。遇到重名或验证失败，只清理本次新建的文件。没有导出外部权重时，这个开关不产生影响。

`--ignore-external-data` 适用于 `inspect model`、ONNX `convert` 以及 `surgeon` 的 `extract`、`insert` 和 `sanitize`。它保留相对引用，不打开权重文件。移动模型后，推理前须按新目录补齐保留的权重。切点缺少元数据时请显式给出形状和类型。模型验证、形状推断、常量折叠、FP16 转换和外部权重读写需要另行执行。有权重时，`--do-shape-inference` 与 `--shape-inference` 等价。

库调用方可以使用 [`model.external_layout("weights", all_tensors_to_one_file=false)`](../backend/onnx/pkg.generated.mbti)，序列化 `layout.model`，将每个文件的 `parts` 按顺序写入对应的 `location`。[跨工具测试](../tests/backends/test_external_layout.py)用 Polygraphy 和 ONNX Runtime 重新打开文件并对照输出。

只查位置和长度时使用 `model.external_ranges()`，两个字段都按 64 位整数校验，不分配权重内存。测试覆盖了文件缺失、偏移 4 GiB、长度 16 GiB 的引用。`model.external_data()` 仍要求单个切片能放进一个 MoonBit 缓冲区，重新打包还需容纳嵌入权重后的整张图。

### 将 FP32 算子转换为 FP16

保留公开的 FP32 输入输出，转换支持的算子和权重。例子里的 `y` 既是输出也参与内部求和。对外用一次类型转换还原输出，内部求和直接读取半精度值。按示例设置绝对容差，四轮对照都应通过。

```sh
moon run cmd/moontensorcheck -- convert target/graph-demo/changed.onnx --fp-to-fp16 -o target/graph-demo/half.onnx --verify
moon run cmd/moontensorcheck -- run target/graph-demo/changed.onnx target/graph-demo/half.onnx --threads 1 --dim batch 64 --iterations 4 --range -2 2 --rtol 0 --atol 0.005
```

`run --fp-to-fp16` 可以在内存中完成相同转换。[支持范围](../backend/onnx/fp16.mbt)之外的算子和嵌套图保持原精度。缺少中间张量类型时，命令行默认用 ONNX Runtime 推断。有限且非零的 FP32 常量先将绝对值限制到 [1e−7, 1e4] 再舍入。实际容差应根据有代表性的输入决定，CPU 运行库可能提升到 FP32 计算。详见[转换测试](../tests/backends/test_fp16.py)。
