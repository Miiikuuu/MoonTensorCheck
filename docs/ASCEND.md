# Huawei Ascend · 华为昇腾

[English](#english) · [简体中文](#简体中文)

## English

Use a trusted OM file on a compatible Ascend device, compile an ONNX file with ATC, or [replay a recorded run on a CPU](#replay-mnist-without-an-npu). MoonTensorCheck loads AscendCL only when you request it. A missing library, device or unsupported model returns a diagnostic and exit code 2. There is no automatic CPU fallback.

### Run five batches on a device

Build the native CLI at the repository root. If you already have the executable, set `MTC` to its path and skip the build. Source the CANN environment for your installation. The following example uses the SoC name and **logical** device index from our test host.

```sh
moon build --release -j 1 cmd/moontensorcheck
MTC="$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
source /usr/local/Ascend/cann/set_env.sh
"$MTC" inspect runtime --ascend --json
mkdir -p target
bash examples/ascend/smoke.sh "$MTC" Ascend910B4 target/ascend-smoke 0
```

Check `soc` and `device_count` before running the last line. With a single visible device, use `--device 0` even if the physical card has another number. Each run needs a new output directory. The [script](../examples/ascend/smoke.sh) compiles a tiny [ONNX graph](../examples/ascend/changed.onnx), runs batches **1 → 2 → 4 → 1 → 2** and checks both `Relu(x) + 0.125` and its row sums against [saved values](../examples/ascend/expected.json). The 910B4, both chips of an A3 9382 and the 950PR each matched all 30 values exactly. Check `report.json` for the comparison and `model.json` for the model contract.

For a precompiled OM you only need the runtime. Set `MTC_ASCENDCL_LIBRARY` to the absolute path of `libascendcl.so` if the loader cannot find it. For conversion you need ATC and its Python dependencies. Use `MTC_ATC` to select the executable. Conversion stages a standalone file in a private directory next to the destination. An existing destination is refused. ATC diagnostics go to stderr.

### Check an A3 or 950 target

Use the native CLI and CANN setup above. The **physical** NPU and chip IDs come from `npu-smi info -l` and `npu-smi info -m`. [For A3, supply both IDs. For 950, omit the chip ID](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/910/devaids/atctool/atlasatcparam_16_0036.html). Run the line for your board, replacing the example IDs.

```sh
# A3
"$MTC" inspect board --ascend --npu-id 0 --chip-id 0 --require-healthy --json
# 950PR or 950DT
"$MTC" inspect board --ascend --npu-id 0 --require-healthy --json
```

The check calls `npu-smi` twice and never opens an AscendCL context. Set `MTC_NPU_SMI` to select the executable. It reports the SoC, selected IDs, health and any error code. With `--require-healthy`, a status other than `OK` or a nonzero fault keeps the JSON on stdout and returns **2**. Stop before device execution if this check fails. A board lookup does not establish the mapping to a **logical** `--device`. Verify the mapping on the host, especially in a container.

On a healthy host, choose the matching command below for all five batches. The final number selects the logical device. The script checks health before opening the runtime and again after compilation. It saves `board.json`, the embedded target in `compilation.json`, and the comparison in `report.json`.

```sh
# A3
bash examples/ascend/smoke.sh "$MTC" --npu-id 0 --chip-id 0 target/a3-smoke 0
# 950PR or 950DT
bash examples/ascend/smoke.sh "$MTC" --npu-id 0 target/950-smoke 0
```

For an offline build, install ATC and the [operator package for the target](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta2/softwareinst/instg/instg_0008.html). Use an explicit SoC even on a host with no card. Alternatively replace `--soc-version "$SOC"` with the physical selector from above to read the target locally. Compilation and metadata inspection work independently of device health.

```sh
SOC=Ascend950PR_9579
mkdir -p target
"$MTC" convert examples/ascend/changed.onnx -o "target/$SOC.om" \
  --soc-version "$SOC" --input-format ND --precision-mode-v2 origin \
  --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$MTC" inspect model "target/$SOC.om" --atc --soc-version "$SOC" --json
```

`--atc` reads the OM system record with ATC mode 6. It reports the embedded SoC, compiler version and framework. A target mismatch returns **2** and preserves the actual metadata. Omit the selector to inspect any trusted OM. Use `inspect model` without `--atc` on the device for live shapes and types.

| ATC target | CANN | Verified on this project |
| --- | --- | --- |
| `Ascend910B4` | 9.2.2 | Live device. Five dynamic batches and 11 MNIST cases in two modes |
| `Ascend910_9381` (A3) | 9.2.1 | Four offline builds, target read back from each OM |
| `Ascend910_9382` (A3) | 9.2.2 | Two chips, each with five dynamic batches and 11 MNIST cases in three modes |
| `Ascend950PR_9579` | 9.2.1 / 9.2.2 | Four offline builds on 9.2.1. Five dynamic batches and 11 MNIST cases in three modes on a live device with 9.2.2 |
| `Ascend950DT_9581` | 9.2.1 | Four offline builds, target read back from each OM |

The four builds cover the dynamic graph above and MNIST-12 with `origin`, `fp16` and `mixed_bfloat16`. We checked each embedded target, precision option and input shape using [ATC JSON export](https://www.hiascend.com/developer/techArticles/20230321-2). Use the full A3 target. The 9382 OM failed the 9381 target check as expected. A3 9381 and 950DT still need live inference tests.

With `$RUN` pointing to the [MNIST integration directory](../examples/integrations/onnxruntime-mnist/README.md#run-on-linux-x86-64), compile and verify all three MNIST modes for one SoC.

```sh
python3 examples/ascend/verify_mnist.py --cli "$MTC" \
  --compile-only "$RUN/mnist-12/mnist-12.onnx" --soc-version "$SOC" \
  --with-bf16 --out "target/mnist-$SOC"
```

`compilation.json` records byte sizes, SHA-256 digests and OM metadata. It carries no accuracy verdict. The [950PR capture command](#capture-new-mnist-outputs) includes mixed BF16 with `--with-bf16`. Each candidate is compared directly with the CPU reference.

### Compare a model with the original ONNX

The commands below show each step independently. Replace the model, shape and feed paths for your project. Install [ONNX Runtime](BACKENDS.md#set-up-onnx-runtime) for the last command.

```sh
"$MTC" convert examples/ascend/changed.onnx -o target/changed.om \
  --soc-version Ascend910B4 --input-format ND --precision-mode-v2 origin \
  --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$MTC" inspect model target/changed.om --device 0 --json \
  --save-input-metadata target/changed-inputs.json
"$MTC" run examples/ascend/changed.onnx target/changed.om \
  --threads 1 --device 0 --load-inputs examples/ascend/inputs.json \
  --atol 0 --rtol 0 --save-outputs target/changed-results.json --json
```

The first runner supplies the reference. To use a CPU baseline from another machine, run just the OM with `--load-inputs examples/ascend/inputs.json --load-outputs examples/ascend/expected.json --pair 1 0`. This places the saved reference before the live candidate in the comparison. Use `--stream` for long series or `--sequential-runners` to keep one model active at a time.

- **Static models** can omit both batch flags when the graph already specifies its dimensions. To specialize the example at batch 2, use `--input-shapes 'x:[2,2]'` and provide only batch-2 inputs.
- **Discrete batches** use a leading `-1` and 2 to 128 strictly increasing positive sizes. Only listed values work. A request for 3 fails even though it falls between 1 and 4. See [AscendCL dynamic batches](https://www.hiascend.com/document/detail/en/canncommercial/800/apiref/appdevgapi/aclcppdevg_03_0306.html). The internal control input is hidden. Inspection reports maximum output shapes and byte counts. Each inference reads the actual output shape, including after a batch shrinks.
- **Names and types** come from the OM descriptor. By default `add:0:y` is compared as `y`. For collisions, inspect `raw_name` and use `--ascend-raw-names --match-output y add:0:y --match-output sum sum:0:sum`. Use `data adapt` with the saved input metadata and `--cast` if a model requires FP16 inputs. Select casts explicitly.

### Replay MNIST without an NPU

Set `board` to [`950pr`](../examples/ascend/mnist-950pr.json), [`a3-9382`](../examples/ascend/mnist-a3-9382.json) or [`910b4`](../examples/ascend/mnist-910b4.json) to select a recording. Each contains the public example logits and its own CPU reference, with timings removed. The first ten cases come from the ONNX Runtime digits and the last from the ONNX model test data.

From the repository root, build the native CLI with `moon build --release -j 1 cmd/moontensorcheck` or point `MTC` to an existing build. Use Python 3.10 or newer and a fresh report directory. Replay works without the original model, CANN or ONNX Runtime.

```sh
MTC=${MTC:-"$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"}
board=950pr
recording="examples/ascend/mnist-$board.json"
report="target/ascend-mnist-$board"
status=0
python3 examples/ascend/verify_mnist.py --cli "$MTC" \
  --replay "$recording" --out "$report" || status=$?
test "$status" = 1
```

**All three recordings return 1 at the default tolerances.** The script prints the result and saves it to `$report/summary.json`. All Top-1 predictions agree, but some scores exceed both `atol=1e-4` and `rtol=1e-5`. Relative error uses the CPU score as the reference. Exit 0 requires both checks to pass.

Each host ran ONNX Runtime 1.32.0 on one CPU thread and CANN 9.2.2 on the NPU. The 910B4 and A3 hosts used ARM64. The 950PR host used x86-64. All outputs were finite.

| Device | ATC mode | Top-1 agrees with CPU | Scores outside tolerance | Maximum absolute error |
| --- | --- | ---: | ---: | ---: |
| 910B4 | `origin` | 11 / 11 | 97 / 110 | 0.01272583 |
| 910B4 | `fp16` | 11 / 11 | 107 / 110 | 0.04594803 |
| A3 9382 | `origin` | 11 / 11 | 97 / 110 | 0.01272583 |
| A3 9382 | `fp16` | 11 / 11 | 107 / 110 | 0.04594803 |
| A3 9382 | `mixed_bfloat16` | 11 / 11 | 110 / 110 | 0.26967621 |
| 950PR | `origin` | 11 / 11 | 101 / 110 | 0.04324341 |
| 950PR | `fp16` | 11 / 11 | 110 / 110 | 0.03709793 |
| 950PR | `mixed_bfloat16` | 11 / 11 | 110 / 110 | 0.42733002 |

Top-1 agreement measures consistency with the CPU prediction. It does not establish dataset accuracy or score equivalence. Choose a precision policy for the intended model and workload. See [ATC precision modes](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/atctool/docs/en/user_guides/atc_tools/CLI_options/--precision_mode_v2.md).

Use [Polygraphy and NumPy](../tests/requirements.txt) to verify all comparisons in the selected report (33 each for A3 9382 and 950PR, 22 for 910B4).

```sh
python3 examples/ascend/check_polygraphy.py "$recording" "$report"
```

### Capture new MNIST outputs

Copy `digits/` and `mnist-12/` from a completed [ONNX Runtime integration](../examples/integrations/onnxruntime-mnist/README.md#run-on-linux-x86-64) into `$RUN` on a device host with ATC and ONNX Runtime. This 950PR example checks the board before opening the runtime and again after compilation. Adjust the physical selector and logical device to your host. For the two-mode 910B4 run, omit `--with-bf16`.

```sh
python3 examples/ascend/verify_mnist.py --cli "$MTC" --run-dir "$RUN" \
  --npu-id 0 --device 0 --with-bf16 --out target/ascend-live
```

Omit the physical selector only if you have checked the device separately. In that case the script takes the target from [logical device 0](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/runtimeapi/aclcppdevg_03_0048.html).

### Compare two A3 chips

For the five-batch model above, [run the same OM on both chips in one command](DEVICES.md#run-on-a-device-host) and replay the evidence on CPU. The following MNIST comparison uses separate, previously recorded runs.

Check the chip-to-device mapping with `npu-smi info -m`. For example, if the two chips on NPU 0 map to logical devices 0 and 1, use `--npu-id 0 --chip-id 0 --device 0 --with-bf16 --out target/a3-0` in the capture command above. For the second capture use `--npu-id 0 --chip-id 1 --device 1 --with-bf16 --out target/a3-1`. Confirm both runs wrote `outputs.json` and used the same inputs in the same order.

The two files each contain four runners in order. Indices 0 and 4 are the CPU references. Compare the three NPU modes directly with their counterparts in the second file.

```sh
"$MTC" run --load-outputs target/a3-0/outputs.json target/a3-1/outputs.json \
  --pair 1 5 --pair 2 6 --pair 3 7 --atol 0 --rtol 0 --json
```

On the tested A3 9382, we loaded the same three OM files on both chips. All 330 NPU scores matched exactly between chips. The table above counts the first chip once. Its `origin` and `fp16` outputs also matched the 910B4 recording exactly on these inputs. The CPU comparison still reports the score differences shown above.

### Embed in MoonBit

Import [`backend/ascend`](../backend/ascend/pkg.generated.mbti) in a native package. In an async function, compare `@ascend.board(0).soc` with `@ascend.inspect_compilation(path).soc_version` and check the board’s `healthy` field before opening the session. Use `@ascend.runner(path, settings~)` with the standard runner lifecycle or `@ascend.open_packed(path, settings~)` for named, dense byte buffers. See the [reusable session example](../examples/ascend/main.mbt).

```sh
moon run examples/ascend -- target/ascend-smoke/demo.om
```

Use one synchronous session per caller, close it with `defer session.close()` and keep the results as needed. A session reuses device buffers. The reported duration in seconds covers `aclmdlExecute` only, excluding transfers, packing, model loading and comparison. Sessions preserve existing caller contexts and borrow an already initialized runtime. After a runtime execution error, close and reopen the session.

The host must run 64-bit little-endian Linux. Supported dense layouts are ND, NCHW, NHWC, NCDHW and NDHWC. Supported port types are Boolean, signed and unsigned 8/16/32/64-bit integers, FP16, BF16, FP32 and FP64, subject to the model and device. Keep 64-bit integers in the packed API for full precision. Each buffer must fit in a positive signed 32-bit byte count. Dynamic image sizes, arbitrary shape ranges, dynamic AIPP, blocked or padded layouts and empty dimensions are unsupported. CPU CI exercises the optional loader with a test double. Run [the SDK check](../tests/native/check_ascend.sh) with `ASCEND_HOME_PATH` set to verify declarations against installed headers.

## 简体中文

已有可信 OM 模型时，可以直接在对应的昇腾设备上运行。手里只有 ONNX 文件时，可以先用 ATC 转成 OM。没有设备也可以在 CPU 上[回放实测结果](#在没有-npu-的机器上回放-mnist)。只有调用昇腾功能才会加载 AscendCL。库或设备不可用、模型不受支持时，命令给出错误原因并返回 2，不会自动转到 CPU。

### 在设备上跑五轮动态批量测试

在仓库根目录构建原生 CLI。已有可执行文件时，直接将 `MTC` 设为它的路径即可。按本机 CANN 的安装位置加载环境。以下命令使用实测机器的 SoC 名称和**逻辑设备号**。

```sh
moon build --release -j 1 cmd/moontensorcheck
MTC="$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"
source /usr/local/Ascend/cann/set_env.sh
"$MTC" inspect runtime --ascend --json
mkdir -p target
bash examples/ascend/smoke.sh "$MTC" Ascend910B4 target/ascend-smoke 0
```

运行最后一行前，先检查 `soc` 和 `device_count`。如果只看到一张卡，即使物理卡号是 1，也应传 `--device 0`。每次测试都要指定新的输出目录。[示例脚本](../examples/ascend/smoke.sh)会编译一个[小型 ONNX 模型](../examples/ascend/changed.onnx)，按 **1 → 2 → 4 → 1 → 2** 切换批量大小，分别核对 `Relu(x) + 0.125` 及每行之和。910B4、A3 9382 的两颗芯片和 950PR 上的 30 个数值均与[预期结果](../examples/ascend/expected.json)完全一致。比较详情在 `report.json`，模型信息在 `model.json`。

运行已有的 OM 只需要运行时。找不到 `libascendcl.so` 时，可用 `MTC_ASCENDCL_LIBRARY` 指定绝对路径。转模型还需要 ATC 及其 Python 依赖，可用 `MTC_ATC` 指定可执行文件。编译时，CLI 在输出文件旁创建私有临时目录，成功后才移出独立的 OM 文件。如果目标文件已存在，转换会终止。ATC 诊断信息写到标准错误流。

### 核对 A3 和 950 的目标型号

按上文准备原生 CLI 和 CANN。用 `npu-smi info -l` 查**物理** NPU 编号，用 `npu-smi info -m` 查芯片编号。按[官方目标型号规则](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/devaids/atctool/atlasatcparam_16_0036.html)，A3 需要两个编号，950 只指定 NPU 编号。按板卡选一条命令，把示例编号替换成实机值。

```sh
# A3
"$MTC" inspect board --ascend --npu-id 0 --chip-id 0 --require-healthy --json
# 950PR or 950DT
"$MTC" inspect board --ascend --npu-id 0 --require-healthy --json
```

命令调用两次 `npu-smi`，不创建 AscendCL 上下文。可用 `MTC_NPU_SMI` 指定程序路径。输出只保留型号、所选编号、健康状态和故障码。加上 `--require-healthy` 后，状态非 `OK` 或存在非零故障码时仍输出 JSON，并返回 **2**。检查失败时请停止上卡。**逻辑**设备号 `--device` 需要另行核实与物理卡的对应关系，尤其在容器内。

在健康主机上按型号选一条命令即可执行五轮测试。最后一个数字是逻辑设备号。脚本会在打开运行时前和编译完成后各检查一次健康状态，保存板卡信息 `board.json`、OM 内部型号 `compilation.json` 和比较结果 `report.json`。

```sh
# A3
bash examples/ascend/smoke.sh "$MTC" --npu-id 0 --chip-id 0 target/a3-smoke 0
# 950PR or 950DT
bash examples/ascend/smoke.sh "$MTC" --npu-id 0 target/950-smoke 0
```

离线编译需要 ATC 和[对应型号的算子包](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/920beta2/softwareinst/instg/instg_0008.html)。无卡主机可直接指定目标型号。要从本机板卡读取型号，将 `--soc-version "$SOC"` 换成上面的物理编号参数即可。编译和读取 OM 元数据都不依赖设备健康状态。

```sh
SOC=Ascend950PR_9579
mkdir -p target
"$MTC" convert examples/ascend/changed.onnx -o "target/$SOC.om" \
  --soc-version "$SOC" --input-format ND --precision-mode-v2 origin \
  --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$MTC" inspect model "target/$SOC.om" --atc --soc-version "$SOC" --json
```

`--atc` 通过 ATC 模式 6 读取 OM 内部记录的目标型号、编译器版本和框架。目标不匹配时保留实际元数据并返回 **2**。省略型号参数可直接查看可信 OM。要读取设备上的输入输出形状和类型，请去掉 `--atc` 和目标参数。

| ATC 目标 | CANN | 本项目的验证范围 |
| --- | --- | --- |
| `Ascend910B4` | 9.2.2 | 真机推理，五轮动态批量、两种精度模式下的 11 例 MNIST |
| `Ascend910_9381`（A3） | 9.2.1 | 离线编译四份 OM，逐份核对目标 |
| `Ascend910_9382`（A3） | 9.2.2 | 两颗芯片分别运行五轮动态批量、三种精度模式下的 11 例 MNIST |
| `Ascend950PR_9579` | 9.2.1 / 9.2.2 | 9.2.1 离线编译四份 OM。9.2.2 真机运行五轮动态批量、三种精度模式下的 11 例 MNIST |
| `Ascend950DT_9581` | 9.2.1 | 离线编译四份 OM，逐份核对目标 |

每组四份 OM 包括上面的动态批量模型，以及 MNIST-12 的 `origin`、`fp16` 和 `mixed_bfloat16` 三种模式。我们通过 [ATC 导出 JSON](https://www.hiascend.com/developer/techArticles/20230321-2) 逐份核对了目标、精度选项和输入形状。A3 需要核对完整型号。用 9381 检查 9382 的 OM 时，工具按预期拒绝了该模型。A3 9381 和 950DT 仍待真机推理验证。

将 `$RUN` 指向 [MNIST 接入目录](../examples/integrations/onnxruntime-mnist/README.md#run-on-linux-x86-64)，就可以为同一型号编译并核验三种模式。

```sh
python3 examples/ascend/verify_mnist.py --cli "$MTC" \
  --compile-only "$RUN/mnist-12/mnist-12.onnx" --soc-version "$SOC" \
  --with-bf16 --out "target/mnist-$SOC"
```

`compilation.json` 记录字节数、SHA-256 摘要和 OM 元数据，不含精度结论。[950PR 采集命令](#重新采集-mnist-输出)通过 `--with-bf16` 启用混合 BF16。每种精度的输出都直接与 CPU 基准比较。

### 与原始 ONNX 模型对照

下面将转换、检查和推理拆开执行。接入自己的项目时，替换模型、形状和输入路径。最后一条命令需要[配置 ONNX Runtime](BACKENDS.md#准备-onnx-runtime)。

```sh
"$MTC" convert examples/ascend/changed.onnx -o target/changed.om \
  --soc-version Ascend910B4 --input-format ND --precision-mode-v2 origin \
  --input-shapes 'x:[-1,2]' --dynamic-batch-size 1,2,4
"$MTC" inspect model target/changed.om --device 0 --json \
  --save-input-metadata target/changed-inputs.json
"$MTC" run examples/ascend/changed.onnx target/changed.om \
  --threads 1 --device 0 --load-inputs examples/ascend/inputs.json \
  --atol 0 --rtol 0 --save-outputs target/changed-results.json --json
```

默认以第一个运行器为基准。如果在另一台机器上生成了 CPU 基准，只运行 OM 并加上 `--load-inputs examples/ascend/inputs.json --load-outputs examples/ascend/expected.json --pair 1 0`。这里索引 1 是加载的基准，索引 0 是现场推理结果。输入轮次较多时可以用 `--stream` 逐轮比较，用 `--sequential-runners` 可让同一时间只激活一个模型。

- **静态形状**已经写在图中时可以省略形状和动态批量参数。要把示例固定为两行，可仅指定 `--input-shapes 'x:[2,2]'`，并且只提供批量为 2 的输入。
- **离散动态批量**需要把第一维设为 `-1`，再提供 2 到 128 个严格递增的正整数。只能选编译时列出的档位。比如 3 介于 1 和 4 之间，但本例没有这个档位，推理前会拒绝。参见 [AscendCL 动态批量接口](https://www.hiascend.com/document/detail/en/canncommercial/800/apiref/appdevgapi/aclcppdevg_03_0306.html)。调用者无需填写内部控制张量。检查模型时看到的是最大输出形状和字节数，推理时每轮都会查询实际形状，批量缩小时只返回有效数据。
- **名称和类型**由 OM 描述符提供。默认将 `add:0:y` 还原成 `y`。如有重名，检查 `raw_name`，然后使用 `--ascend-raw-names --match-output y add:0:y --match-output sum sum:0:sum` 显式映射。需要 FP16 输入时，使用已保存的输入元数据和 `data adapt` 的 `--cast` 选项明确执行转换。

### 在没有 NPU 的机器上回放 MNIST

将 `board` 设为 [`950pr`](../examples/ascend/mnist-950pr.json)、[`a3-9382`](../examples/ascend/mnist-a3-9382.json) 或 [`910b4`](../examples/ascend/mnist-910b4.json) 即可选择实测记录。每份记录包含同机 CPU 基准和 NPU 输出分数，已移除耗时。前十例来自 ONNX Runtime 的数字样例，最后一例来自 ONNX 模型自带的测试数据。

在仓库根目录运行 `moon build --release -j 1 cmd/moontensorcheck`，也可将 `MTC` 指向已构建的原生 CLI。准备 Python 3.10 或更新版本，指定新的报告目录。回放无需原始模型、CANN 或 ONNX Runtime。

```sh
MTC=${MTC:-"$PWD/_build/native/release/build/cmd/moontensorcheck/moontensorcheck.exe"}
board=950pr
recording="examples/ascend/mnist-$board.json"
report="target/ascend-mnist-$board"
status=0
python3 examples/ascend/verify_mnist.py --cli "$MTC" \
  --replay "$recording" --out "$report" || status=$?
test "$status" = 1
```

**三份记录在默认容差下都返回 1。** 脚本会打印结果并保存到 `$report/summary.json`。 Top-1 全部一致，但部分分数的绝对误差和以 CPU 为基准的相对误差同时超过了 `atol=1e-4` 和 `rtol=1e-5`。逐值比较和 Top-1 都通过才返回 0。

三台主机都使用单线程 ONNX Runtime 1.32.0 CPU 和 CANN 9.2.2。910B4 和 A3 的主机为 ARM64，950PR 的主机为 x86-64。所有输出均无 NaN 或 Inf。

| 设备 | ATC 模式 | Top-1 与 CPU 一致 | 超差分数 | 最大绝对误差 |
| --- | --- | ---: | ---: | ---: |
| 910B4 | `origin` | 11 / 11 | 97 / 110 | 0.01272583 |
| 910B4 | `fp16` | 11 / 11 | 107 / 110 | 0.04594803 |
| A3 9382 | `origin` | 11 / 11 | 97 / 110 | 0.01272583 |
| A3 9382 | `fp16` | 11 / 11 | 107 / 110 | 0.04594803 |
| A3 9382 | `mixed_bfloat16` | 11 / 11 | 110 / 110 | 0.26967621 |
| 950PR | `origin` | 11 / 11 | 101 / 110 | 0.04324341 |
| 950PR | `fp16` | 11 / 11 | 110 / 110 | 0.03709793 |
| 950PR | `mixed_bfloat16` | 11 / 11 | 110 / 110 | 0.42733002 |

Top-1 只衡量首选类别与 CPU 的一致性，不能据此推断整个数据集上的分类准确率，也不能说明所有分数均满足精度要求。请按模型和业务需要确定阈值与[ATC 精度模式](https://www.hiascend.com/en-sg/document/detail/en/CANNCommunityEdition/920/devaids/atctool/docs/en/user_guides/atc_tools/CLI_options/--precision_mode_v2.md)。

用 [Polygraphy 和 NumPy](../tests/requirements.txt) 独立核对所选报告的全部比较结果，A3 9382 和 950PR 各 33 组，910B4 共 22 组。

```sh
python3 examples/ascend/check_polygraphy.py "$recording" "$report"
```

### 重新采集 MNIST 输出

先完成 [ONNX Runtime 实际项目接入](../examples/integrations/onnxruntime-mnist/README.md#run-on-linux-x86-64)，将生成的 `digits/` 和 `mnist-12/` 两个目录复制到昇腾机器的 `$RUN` 下，配置 ATC 和 ONNX Runtime。下面的 950PR 示例在打开运行时前和编译完成后各检查一次板卡健康状态。请按实机调整物理编号和逻辑设备号。要复现 910B4 的两种模式，去掉 `--with-bf16`。

```sh
python3 examples/ascend/verify_mnist.py --cli "$MTC" --run-dir "$RUN" \
  --npu-id 0 --device 0 --with-bf16 --out target/ascend-live
```

仅在已独立检查设备的情况下省略物理编号，此时脚本从[逻辑设备 0](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/runtimeapi/aclcppdevg_03_0048.html) 读取目标型号。

### 核对 A3 两颗芯片的输出

对于前面的五批次模型，可以[用一条命令在两颗芯片上运行同一份 OM](DEVICES.md#上机运行)，再在 CPU 上复查结果。下面的 MNIST 示例使用此前分开采集的数据。

先用 `npu-smi info -m` 核对芯片与逻辑设备的映射。假设物理卡 0 的两颗芯片分别映射到逻辑设备 0 和 1，第一次采集时将上方命令的最后一行换成 `--npu-id 0 --chip-id 0 --device 0 --with-bf16 --out target/a3-0`，第二次换成 `--npu-id 0 --chip-id 1 --device 1 --with-bf16 --out target/a3-1`。确认两次都生成了 `outputs.json`，输入内容和顺序一致。

两个文件各有四个运行器。合并读取后，编号 0 和 4 是 CPU 基准。下面按相同精度模式配对，直接核对两颗芯片的输出。

```sh
"$MTC" run --load-outputs target/a3-0/outputs.json target/a3-1/outputs.json \
  --pair 1 5 --pair 2 6 --pair 3 7 --atol 0 --rtol 0 --json
```

本次 A3 9382 实测在两颗芯片上加载同一组三份 OM，芯片之间的 330 个 NPU 分数完全相同。上表只统计第一颗芯片。这批输入下，`origin` 和 `fp16` 的分数也逐值匹配 910B4 记录。与 CPU 对照时仍存在表中所列的分数超差。

### 在 MoonBit 项目中接入

在原生包中引入 [`backend/ascend`](../backend/ascend/pkg.generated.mbti)。在异步函数中，打开会话前可先检查板卡的 `healthy` 字段，再核对 `@ascend.board(0).soc` 和 `@ascend.inspect_compilation(path).soc_version`。可以用 `@ascend.runner(path, settings~)` 接入统一运行器，也可以用 `@ascend.open_packed(path, settings~)` 直接传入带名称的稠密字节缓冲区。[完整示例](../examples/ascend/main.mbt)先处理四行输入，再缩到一行，并在关闭会话后校验两次结果。

```sh
moon run examples/ascend -- target/ascend-smoke/demo.om
```

每个调用方单独使用同步会话，通过 `defer session.close()` 释放资源。设备缓冲区可以复用，已返回的输出可继续保留。耗时单位为秒，只统计 `aclmdlExecute`，不含数据传输、打包、加载和比较。会话会恢复调用方原有的上下文，复用外部已初始化的运行时。设备执行出错后请关闭并重新打开会话。

运行环境限 64 位小端 Linux 主机。支持 ND、NCHW、NHWC、NCDHW、NDHWC 稠密布局。端口类型包含布尔值、有符号和无符号的 8/16/32/64 位整数、FP16、BF16、FP32、FP64，以模型和设备能力为准。完整保留 64 位整数精度时请使用字节缓冲区接口。每个缓冲区的字节数必须是有符号 32 位整数范围内的正数。目前不支持动态分辨率、任意动态形状范围、动态 AIPP、分块或带填充布局，以及长度为零的维度。CPU CI 使用模拟运行时测试加载和异常处理。设置好 `ASCEND_HOME_PATH` 后，运行 [SDK 检查脚本](../tests/native/check_ascend.sh) 可以核对本机头文件中的函数声明。
