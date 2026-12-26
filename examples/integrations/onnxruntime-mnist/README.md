# ONNX Runtime × MoonTensorCheck v0.23.0

[English](#english) · [简体中文](#简体中文)

## English

A handwritten **7** still ranks first after a small change to the score for **3**. Does the inference regression catch it? This example checks all ten pre-softmax scores in [Microsoft ONNX Runtime’s `run_test_dir`][ort]. It keeps the upstream NumPy checks and calls the [v0.23.0 CLI][release] before the runner prints `PASS`.

The [patch](ort-output-check.patch) adds two optional arguments for the CPU session and the output check. [run.py](run.py) applies it to a private copy of two upstream Python files and places [mnist.py](mnist.py) beside them. The patch runs locally and has not been submitted upstream.

### Run on Linux x86-64

Start in the directory containing this README. The commands use glibc 2.34 or later, Python 3.14 with `venv`, GNU `patch`, `curl`, `sha256sum` and `tar`. If you already have the CLI and the Python dependencies, set `WORK`, `MTC` and `PY` to your paths and run the last two lines.

```sh
set -eu
WORK="$PWD/target/onnxruntime-mnist"
mkdir -p "$WORK"
BASE=https://github.com/Miiikuuu/MoonTensorCheck/releases/download/v0.23.0
PKG=moontensorcheck-v0.23.0-linux-x86_64
(
  cd "$WORK"
  curl -fsSL --max-time 90 -o "$PKG.tar.gz" "$BASE/$PKG.tar.gz"
  curl -fsSL --max-time 30 -o SHA256SUMS "$BASE/SHA256SUMS"
  sha256sum -c SHA256SUMS
  tar -xzf "$PKG.tar.gz"
)
MTC="$WORK/$PKG/moontensorcheck"
python3.14 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" run.py --mtc "$MTC" --work "$WORK"
```

The first run downloads about 1.7 MB of source, fixtures and test data after setup. Each run verifies all six SHA-256 hashes and uses a fresh `run-*` directory. For an offline CI job, keep `$WORK/cache`, the CLI and the Python environment. Run the next commands in the same shell. A missing or changed input stops the run.

```sh
"$PY" run.py --mtc "$MTC" --work "$WORK" --offline > "$WORK/offline.log"
cat "$WORK/offline.log"
RUN=$(sed -n '1s/^Run directory: //p' "$WORK/offline.log")
cat "$RUN/reports/summary.json"
```

The project’s manual CI run uses the CLI built from the selected revision. It compares the online and offline summaries. Pull requests exercise the output and cache checks without downloading a model.

### What the gate checks

| Case | Reference | Expected result |
| --- | --- | --- |
| `zoo` | The model archive’s `output_0.pb` for its supplied `input_0.pb` | 10 matching logits, exit `0` |
| `digit-0` to `digit-9` | ONNX `ReferenceEvaluator` on the first test image of each class | 100 matching logits, both engines predict the ten labels, exit `0` per image |
| Negative control in `digit-7` | Same reference as digit 7, add `0.0005` to the candidate at `[0,3]` | Top-1 stays 7, one mismatch reported by the CLI, exit `1` |

The supplied fixture contains values outside the normalized image range. We check it separately. For the ten actual digits, the zero-based test indices in label order are `3, 2, 1, 18, 4, 8, 11, 0, 61, 7`. Each image becomes one FP32 `[1,1,28,28]` tensor scaled by `1/255`. ONNX Runtime’s own `create_test_dir` writes the input and independent reference as TensorProtos. The patched runner reads them and executes the CPU provider with one thread.

The upstream `np.isclose` check uses `atol=rtol=0.001`. The control also satisfies those bounds. MoonTensorCheck uses `atol=0.0001` and `rtol=0` for this model. The wrapper succeeds only when the clean cases pass and the deliberate change produces exactly one failure on `Plus214_Output_0[0,3]`. It rejects a CLI input error (exit `2`) or a timeout.

### Replay a result

`reports/summary.json` records the executable hash, package versions and per-case errors. Each case retains its named NPZ tensors and the CLI’s JSON reports. Replay the two digit-7 comparisons directly.

```sh
CASE="$RUN/reports/digit-7"
"$MTC" "$CASE/reference.npz" "$CASE/ort.npz" --atol 0.0001 --rtol 0 --json
status=0
"$MTC" "$CASE/reference.npz" "$CASE/perturbed.npz" --atol 0.0001 --rtol 0 --json || status=$?
test "$status" -eq 1
```

On Linux x86-64 with the [v0.23.0 source][mtc-source] and packages above, all 110 unmodified logits passed. The maximum absolute error was `1.7166138e-5` across all cases and `9.5367432e-6` on real images. The control error was `0.0004940033`. Floating-point differences may vary across CPUs. These ten images test regression behavior and do not estimate model accuracy.

### Provenance

- [ONNX Runtime v1.32.0][ort], commit `fab30a46491a40f5e4c968b80e8a59acbbb91b53`. Copyright Microsoft Corporation. [MIT license](LICENSE.onnxruntime) for the upstream files and patch context.
- [ONNX Model Zoo MNIST-12][model], commit `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`. The model README lists MIT. The [26,741-byte archive][archive] includes the CNTK convolutional network and its reference case. The [Model Zoo deprecation notice][zoo] makes local caching especially useful.
- MNIST by Yann LeCun, Corinna Cortes and Christopher J. C. Burges. The [CVDF mirror][cvdf] provides the test images and labels. The compressed files match the [TensorFlow Datasets checksums][hashes]. This example ships no images, model weights or test tensors.

## 简体中文

手写数字 **7** 的分类结果没变，但模型给 **3** 的分数有了细微偏差。这个例子在 [Microsoft ONNX Runtime 的 `run_test_dir`][ort] 中检查 softmax 前的十个分数，保留上游 NumPy 检查，每一例输出 `PASS` 前都会调用 [MoonTensorCheck v0.23.0 CLI][release]。

[补丁](ort-output-check.patch)为上游测试入口增加两个可选参数，分别指定 CPU 会话和额外输出检查。[run.py](run.py) 将补丁应用到两个上游 Python 文件的本地副本，再将 [mnist.py](mnist.py) 放进同一目录。补丁仅在本地运行，未向上游提交。

### 在 Linux x86-64 上运行

从本说明所在目录开始。以下命令使用 glibc 2.34 或更高版本、支持 `venv` 的 Python 3.14、GNU `patch`、`curl`、`sha256sum` 和 `tar`。如果已有 CLI 和 Python 依赖，可自行设置 `WORK`、`MTC`、`PY` 路径后执行最后两行。

```sh
set -eu
WORK="$PWD/target/onnxruntime-mnist"
mkdir -p "$WORK"
BASE=https://github.com/Miiikuuu/MoonTensorCheck/releases/download/v0.23.0
PKG=moontensorcheck-v0.23.0-linux-x86_64
(
  cd "$WORK"
  curl -fsSL --max-time 90 -o "$PKG.tar.gz" "$BASE/$PKG.tar.gz"
  curl -fsSL --max-time 30 -o SHA256SUMS "$BASE/SHA256SUMS"
  sha256sum -c SHA256SUMS
  tar -xzf "$PKG.tar.gz"
)
MTC="$WORK/$PKG/moontensorcheck"
python3.14 -m venv "$WORK/venv"
PY="$WORK/venv/bin/python"
"$PY" -m pip install numpy==2.5.5 onnx==1.24.0 onnxruntime==1.32.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PY" run.py --mtc "$MTC" --work "$WORK"
```

安装完成后，首次运行另下载约 1.7 MB 的源码、模型和测试数据。每次运行都核对六个文件的 SHA-256，并使用新的 `run-*` 目录。离线 CI 需要保留 `$WORK/cache`、CLI 和 Python 环境。在同一终端执行以下命令。缺失或被改动的输入会使运行失败。

```sh
"$PY" run.py --mtc "$MTC" --work "$WORK" --offline > "$WORK/offline.log"
cat "$WORK/offline.log"
RUN=$(sed -n '1s/^Run directory: //p' "$WORK/offline.log")
cat "$RUN/reports/summary.json"
```

项目的手动 CI 会用所选提交构建的 CLI 检查联网和离线运行的摘要是否一致。普通 PR 只测试输出判断和缓存检查，无需下载模型。

### 回归检查

| 用例 | 参考值 | 预期结果 |
| --- | --- | --- |
| `zoo` | 模型包中与 `input_0.pb` 配对的 `output_0.pb` | 10 个分数全部通过，退出码 `0` |
| `digit-0` 到 `digit-9` | ONNX `ReferenceEvaluator` 对测试集中每类首张图像的推理结果 | 100 个分数全部通过，两个引擎均正确预测十个标签，每张图退出码 `0` |
| `digit-7` 负例 | 参考值保持不变，给候选输出 `[0,3]` 加上 `0.0005` | 预测仍为 7，CLI 报出一处偏差，退出码 `1` |

模型包自带样本有超出归一化图像范围的值，因此单独验证。真实手写图像按数字 0 到 9 排列，测试集下标从零开始，依次为 `3, 2, 1, 18, 4, 8, 11, 0, 61, 7`。每张图按 `1/255` 缩放，转为形状 `[1,1,28,28]` 的 FP32 张量。上游 `create_test_dir` 把输入和独立计算的参考值写入 TensorProto 文件，再由应用补丁后的测试入口读取并执行单线程 CPU 推理。

上游 `np.isclose` 使用 `atol=rtol=0.001`，故意加入的偏差仍在该容差内。此模型的 MoonTensorCheck 检查采用 `atol=0.0001`、`rtol=0`。只有原始输出全部通过、负例恰好在 `Plus214_Output_0[0,3]` 处失败，整个脚本才会成功。CLI 输入错误（退出码 `2`）或超时都会使脚本失败。

### 单独复核结果

`reports/summary.json` 记录 CLI 的哈希值、软件包版本和各例误差。每个用例都保留带张量名的 NPZ 文件和 CLI 生成的 JSON 报告。直接复核数字 7 的两次比较可执行以下命令。

```sh
CASE="$RUN/reports/digit-7"
"$MTC" "$CASE/reference.npz" "$CASE/ort.npz" --atol 0.0001 --rtol 0 --json
status=0
"$MTC" "$CASE/reference.npz" "$CASE/perturbed.npz" --atol 0.0001 --rtol 0 --json || status=$?
test "$status" -eq 1
```

在 Linux x86-64 上使用 [v0.23.0 对应源码][mtc-source] 和上述依赖实测，原始的 110 个分数全部通过，最大绝对误差为 `1.7166138e-5`，其中十张真实图像的最大绝对误差为 `9.5367432e-6`。负例误差为 `0.0004940033`。不同 CPU 的浮点结果可能略有差异。十张图用于检验回归流程，不能据此估计模型总体准确率。

### 数据来源和归属

- [ONNX Runtime v1.32.0][ort]，固定提交 `fab30a46491a40f5e4c968b80e8a59acbbb91b53`。版权归 Microsoft Corporation 所有。上游文件及补丁上下文适用 [MIT 许可](LICENSE.onnxruntime)。
- [ONNX Model Zoo MNIST-12][model]，固定提交 `c5cae0f1942c8d7727372c7b1f6b485aa39e4421`。模型说明标明 MIT 许可。[26,741 字节的原始压缩包][archive]包含 CNTK 卷积神经网络及一组配对测试数据。[Model Zoo 已发布弃用说明][zoo]，建议保留本地缓存。
- MNIST 由 Yann LeCun、Corinna Cortes 和 Christopher J. C. Burges 提供。测试图像及标签来自 [CVDF 镜像][cvdf]，压缩文件与 [TensorFlow Datasets 校验值][hashes]一致。本例不随代码分发图像、模型权重和测试张量。

[release]: https://github.com/Miiikuuu/MoonTensorCheck/releases/tag/v0.23.0
[mtc-source]: https://github.com/Miiikuuu/MoonTensorCheck/commit/503f7e3e7c4c384c1c7aecc72d311b7acf95a471
[ort]: https://github.com/microsoft/onnxruntime/blob/fab30a46491a40f5e4c968b80e8a59acbbb91b53/tools/python/ort_test_dir_utils.py
[model]: https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mnist/README.md
[archive]: https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/validated/vision/classification/mnist/model/mnist-12.tar.gz
[zoo]: https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/README.md
[cvdf]: https://github.com/cvdfoundation/mnist/tree/7477bafafc2029b41adb6b2ebf5033aeaacee71e
[hashes]: https://github.com/tensorflow/datasets/blob/252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/url_checksums/mnist.txt
