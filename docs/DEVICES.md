# Compare outputs across logical devices

[English](#english) · [简体中文](#简体中文)

## English

Use one input sequence to compare a CPU baseline and several accelerator runs. `--devices` is available from **v0.58**. Build the CLI from this checkout. The [verification script](../examples/devices/verify.py) uses Python 3.11 or newer and its standard library. Each capture requires a new output directory.

### Start on CPU

Configure [ONNX Runtime](BACKENDS.md#set-up-onnx-runtime) first. The following commands run a real CPU model and then read the saved tensors without opening the runtime.

```sh
moon build --release -j 1 cmd/moontensorcheck
python3 examples/devices/verify.py --provider cpu --output target/device-cpu
python3 examples/devices/verify.py --replay target/device-cpu
```

The [graph](../examples/ascend/changed.onnx) computes `y = Relu(x) + 0.125` and row sums. The [inputs](../examples/ascend/inputs.json) use batch sizes 1, 2, 4, 1 and 2. Each pair must match all 30 values exactly. The checker also changes `y[0,0]` by 0.5 in a temporary copy and requires one failed batch, four matching batches and exit code 1. Expect `Capture and replay passed` followed by `Offline replay passed`.

### Run on a device host

Choose a command matching your runtime. Check the **logical** device IDs visible to that process. Two IDs can refer to two chips on one board. Use `--devices 0` on a single-device host.

- **CANN, CUDA or TensorRT via ONNX Runtime**. Set `MTC_ONNXRUNTIME_LIBRARY` to a build containing that provider and load its SDK environment. The script checks registration separately on each ID, adds a CPU runner, disables CPU fallback for the accelerator sessions and runs the same graph. An unavailable provider or unsupported graph fails the check.
- **AscendCL**. First [compile the sample OM](ASCEND.md#run-five-batches-on-a-device) for the target SoC. Use the resulting `demo.om` on compatible devices. This path needs AscendCL and the [saved reference](../examples/ascend/expected.json) only. Use `npu-smi info -m` to check the chip mapping.

```sh
python3 examples/devices/verify.py --provider cann --devices 0 1 --output target/cann-pair
python3 examples/devices/verify.py --provider cuda --devices 0 1 --output target/cuda-pair
python3 examples/devices/verify.py --provider tensorrt --devices 0 1 --output target/trt-pair
python3 examples/devices/verify.py --provider ascend --devices 0 1 --om target/ascend-smoke/demo.om --output target/om-pair
```

The script loads one runner at a time, with one warm-up per runner. It compares each result with the saved reference, checks the CPU baseline when present and compares the first device with its peers. The check covers independent inference. It does not exercise [distributed collectives](SHARD.md#english), measure throughput or prove physical board topology.

### Inspect and replay

Transfer the whole output directory to a CPU host with the same checkout. `summary.json` records the provider, requested device IDs, runtime information, model digest and checksums for the feeds, reference and raw outputs. A failed run leaves an incomplete directory. A successful run also writes `comparison.json`, `outputs.json` and `negative.json`. Replay verifies the checksums, repeats the comparisons and injects the error again. It needs no SDK, model or device.

```sh
python3 examples/devices/verify.py --replay target/cann-pair
```

For your own inputs, give `run` one ID per **live** runner after provider expansion, in runner order. Use 0 for a CPU runner. Saved outputs consume no IDs. `--device N` still selects a shared accelerator ID. The two options are mutually exclusive. The following example compares each CANN session with CPU and then compares the two CANN sessions with one another.

```sh
moon run cmd/moontensorcheck -- run examples/ascend/changed.onnx --provider cpu --provider cann --provider cann --devices 0 0 1 --no-cpu-fallback --threads 1 --load-inputs examples/ascend/inputs.json --sequential-runners --pair 0 1 --pair 0 2 --pair 1 2 --atol 0 --rtol 0 --json
```

CI runs [real CPU inference and a Polygraphy comparison](../tests/backends/test_devices.py), checks device selection with an [AscendCL test double](../tests/test_ascend.py) and verifies [CANN registration failure without the SDK](../tests/backends/cann_wheel.py). New CANN provider and multi-GPU measurements require a compatible host.

## 简体中文

用同一组输入核对 CPU 基准与多个加速器的输出。`--devices` 从 **v0.58** 开始提供，请使用当前源码编译 CLI。[验证脚本](../examples/devices/verify.py)只用 Python 3.11 或更新版本的标准库。每次采集都要指定一个新目录。

### 先在 CPU 上复现

先[配置 ONNX Runtime](BACKENDS.md#准备-onnx-runtime)。以下命令实际运行 CPU 模型，再读取已保存的张量，复查时无需加载运行库。

```sh
moon build --release -j 1 cmd/moontensorcheck
python3 examples/devices/verify.py --provider cpu --output target/device-cpu
python3 examples/devices/verify.py --replay target/device-cpu
```

[模型](../examples/ascend/changed.onnx)计算 `y = Relu(x) + 0.125` 和每行的和。[输入](../examples/ascend/inputs.json)共五批，批量大小依次为 1、2、4、1、2，每对结果共 30 个数值，应全部相等。脚本还会在临时副本中把第一批的 `y[0,0]` 增加 0.5，检查是否只有这一批失败、其余四批通过且 CLI 退出码为 1。预期分别看到 `Capture and replay passed` 和 `Offline replay passed`。

### 上机运行

按实际环境选择下列一条命令，先确认当前进程可见的**逻辑设备编号**。两个逻辑编号可能属于同一块卡上的两颗芯片。单设备环境可用 `--devices 0`。

- **通过 ONNX Runtime 使用 CANN、CUDA 或 TensorRT**。将 `MTC_ONNXRUNTIME_LIBRARY` 指向含相应执行提供程序的运行库，并加载 SDK 环境。脚本逐个核对注册结果，添加 CPU 基准，禁止加速器会话回退到 CPU，再用同一个图推理。缺少提供程序或图不受支持会报错。
- **直接使用 AscendCL**。先[按目标 SoC 编译示例](ASCEND.md#在设备上跑五轮动态批量测试)，在兼容设备上使用生成的 `demo.om`。这条路径直接用 AscendCL 和[已有参考值](../examples/ascend/expected.json)，无需 ONNX Runtime。可用 `npu-smi info -m` 核对芯片映射。

```sh
python3 examples/devices/verify.py --provider cann --devices 0 1 --output target/cann-pair
python3 examples/devices/verify.py --provider cuda --devices 0 1 --output target/cuda-pair
python3 examples/devices/verify.py --provider tensorrt --devices 0 1 --output target/trt-pair
python3 examples/devices/verify.py --provider ascend --devices 0 1 --om target/ascend-smoke/demo.om --output target/om-pair
```

脚本每次只加载一个运行器，每个运行器预热一次。先将各组输出与已有参考值对照，有 CPU 基准时再与 CPU 对照，最后将第一个设备与其余设备逐一比较。本测试验证独立推理的结果，不涉及[分布式集合通信](SHARD.md#简体中文)、吞吐量或物理板卡拓扑。

### 查看结果与离线复查

将整个输出目录复制到同一版本的 CPU 环境。`summary.json` 记录提供程序、请求的设备编号、运行库信息、模型摘要以及输入、参考值和输出的校验和。未完成的采集无法通过复查。成功时还会保存 `comparison.json`、`outputs.json` 和 `negative.json`。复查会核对校验和、重新比较结果并再次注入偏差，无需 SDK、模型或设备。

```sh
python3 examples/devices/verify.py --replay target/cann-pair
```

使用自己的数据时，按提供程序展开后的**实际运行器顺序**传入编号。CPU 传 0，加载已有输出不占编号。`--device N` 仍可指定共用的加速器编号，不能与 `--devices` 同用。以下命令先比较 CPU 和两个 CANN 会话，再比较两个会话彼此的输出。

```sh
moon run cmd/moontensorcheck -- run examples/ascend/changed.onnx --provider cpu --provider cann --provider cann --devices 0 0 1 --no-cpu-fallback --threads 1 --load-inputs examples/ascend/inputs.json --sequential-runners --pair 0 1 --pair 0 2 --pair 1 2 --atol 0 --rtol 0 --json
```

CI 包括[真实 CPU 推理及 Polygraphy 对照](../tests/backends/test_devices.py)、[模拟 AscendCL 设备绑定](../tests/test_ascend.py)和[缺少 SDK 时的 CANN 注册失败测试](../tests/backends/cann_wheel.py)。新一轮 CANN 提供程序与多 GPU 推理仍需兼容设备实测。
