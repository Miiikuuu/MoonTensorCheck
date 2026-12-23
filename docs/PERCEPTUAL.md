# LPIPS image comparison

[English](#english) · [简体中文](#简体中文)

## English

A vision engineer wants to know whether an exported model moved a predicted image. The [example](../examples/perceptual) generates a 96 × 128 RGB frame, shifts it right by one pixel with wraparound and saves two comparison iterations. In the first, both frames are identical. In the second, the candidate is shifted.

### Prepare a local model once

Use a Linux native build and Python 3.12 for this step. The explicit `--download` flag retrieves the 233 MiB [torchvision AlexNet checkpoint](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) if missing. For offline preparation, omit it and supply `--alexnet PATH` or put the checkpoint in the Torch Hub cache. [The builder](../examples/perceptual/prepare.py) checks both the AlexNet and [LPIPS 0.1.4](https://pypi.org/project/lpips/0.1.4/) linear weights against pinned SHA-256 digests before loading. It emits a roughly 9.5 MiB ONNX file. We ship no weights.

```bash
python3.12 -m venv .local/perceptual
source .local/perceptual/bin/activate
python -m pip install -r tests/perceptual/requirements.txt
export "$(python tests/backends/find_runtime.py)"
python examples/perceptual/prepare.py --download -o target/perceptual/alex.onnx
```

### Compare, then recheck

Start with a fresh output directory for the results. Once the inputs exist, the CLI needs the [ONNX Runtime library](BACKENDS.md#english) and a trusted local model. Use `--lpips-model` or set `MTC_LPIPS_MODEL`. The CLI never downloads a checkpoint or starts Python for scoring. The final `check accuracy` command only uses the saved scores.

```sh
python examples/perceptual/generate.py target/perceptual
moon run cmd/moontensorcheck -- target/perceptual/reference.npy target/perceptual/shifted.npy --metric lpips --lpips-model target/perceptual/alex.onnx --json
moon run cmd/moontensorcheck -- --runs target/perceptual/runs.json --metric lpips --lpips-model target/perceptual/alex.onnx --threshold-for frame 0.05 --check-average --save-accuracy-results target/perceptual/scores.json --json
moon run cmd/moontensorcheck -- check accuracy target/perceptual/scores.json --metric lpips --per-sample --threshold 0.05 --json
moon run examples/perceptual
```

Expect a score near **0.07995** for the shifted image. The default inclusive maximum is 0.1. The two-iteration mean is about **0.03998**, below 0.05. The fourth command deliberately exits **1** because the second frame fails the same threshold on its own. The [MoonBit example](../examples/perceptual/main.mbt) reuses one `@lpips.Scorer` for both checks. The core `@mtc.compare_lpips` API accepts a custom scoring function on any target.

Run `PYTHONPATH=tests python -m unittest discover -s tests/perceptual -v` after building the release CLI with `moon build --release` and populating the default Torch Hub cache. See the [timings](../benchmarks/README.md#lpips-image-comparison) for measured score differences and CPU performance.

### Data and thresholds

- Names and shapes must match. Use CHW, HWC, NCHW or NHWC with at least 31 × 31 pixels. As in Polygraphy, a last dimension of at most three means channels last. Supply four-channel images in CHW or NCHW form. One channel is repeated, two become (0, 1, 1) and larger channel counts use the first three.
- Each tensor is cast to float32. If its maximum exceeds 1, divide by 255. If the resulting range lies within [0, 1], map it to [−1, 1]. This rule uses all images and channels on each side independently. A batch contributes one mean score per iteration. `--check-average` gives each iteration equal weight.
- [Polygraphy 0.53.6](PORTING.md#scalar-metrics) can skip an unavailable score and treat it as passing. MoonTensorCheck reports invalid inputs, nonfinite values and unavailable models with exit **2**. Select only image outputs. Tiny float32 differences can change a decision exactly at a boundary. The CPU [parity tests](../tests/perceptual) allow 5e-7 absolute score difference and check actual verdicts.

## 简体中文

视觉工程师可以用 [示例](../examples/perceptual) 检查模型导出后图像是否发生位移。示例构造一张 96 × 128 的 RGB 图像，再向右循环移动一个像素，保存两轮输出。第一轮两端完全相同，第二轮只有候选图像发生位移。

### 一次性准备模型

在 Linux 原生环境用 Python 3.12 运行以下命令。显式添加 `--download` 后，脚本会在缓存缺失时下载约 233 MiB 的 [torchvision AlexNet 权重](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth)。离线使用时去掉此选项，用 `--alexnet 路径` 指定文件，或预先放入 Torch Hub 缓存。[构建脚本](../examples/perceptual/prepare.py) 校验 AlexNet 和 [LPIPS 0.1.4](https://pypi.org/project/lpips/0.1.4/) 线性层权重的完整 SHA-256 摘要后再加载，生成约 9.5 MiB 的 ONNX 文件。仓库不分发权重。

```bash
python3.12 -m venv .local/perceptual
source .local/perceptual/bin/activate
python -m pip install -r tests/perceptual/requirements.txt
export "$(python tests/backends/find_runtime.py)"
python examples/perceptual/prepare.py --download -o target/perceptual/alex.onnx
```

### 比较与复查

建议用新目录保存结果。输入准备好后，CLI 只需要 [ONNX Runtime 动态库](BACKENDS.md#简体中文)和可信的本地模型。可用 `--lpips-model` 或环境变量 `MTC_LPIPS_MODEL` 指定模型。计算分数时不会联网下载权重或启动 Python。`check accuracy` 只使用保存的分数。

```sh
python examples/perceptual/generate.py target/perceptual
moon run cmd/moontensorcheck -- target/perceptual/reference.npy target/perceptual/shifted.npy --metric lpips --lpips-model target/perceptual/alex.onnx --json
moon run cmd/moontensorcheck -- --runs target/perceptual/runs.json --metric lpips --lpips-model target/perceptual/alex.onnx --threshold-for frame 0.05 --check-average --save-accuracy-results target/perceptual/scores.json --json
moon run cmd/moontensorcheck -- check accuracy target/perceptual/scores.json --metric lpips --per-sample --threshold 0.05 --json
moon run examples/perceptual
```

位移图像的分数约为 **0.07995**，默认上限是 0.1，等于阈值也通过。两轮均值约为 **0.03998**，低于 0.05。第四条命令按轮复查时第二轮超过同一上限，预期退出码为 **1**。[MoonBit 示例](../examples/perceptual/main.mbt) 两次比较共用一个 `@lpips.Scorer`。核心库的 `@mtc.compare_lpips` 允许在各编译目标上自定义评分函数。

用 `moon build --release` 编译并准备好默认 Torch Hub 缓存后，运行 `PYTHONPATH=tests python -m unittest discover -s tests/perceptual -v`。查看[性能实测](../benchmarks/README.md#lpips-图像比较)了解分数误差和 CPU 耗时。

### 输入与阈值

- 两侧名称和形状必须一致。支持 CHW、HWC、NCHW、NHWC，宽高均不得小于 31。与 Polygraphy 一样，最后一维不超过 3 时按通道在后解释。四通道请用 CHW 或 NCHW。单通道复制三份，双通道按 (0, 1, 1) 扩展，超过三个通道时取前三个。
- 每侧先转换为 float32。最大值大于 1 时除以 255，处理后的范围在 [0, 1] 内时再映射到 [−1, 1]。每侧按整个张量的所有图像和通道独立计算范围。批量输入先在批内取均值，`--check-average` 再对各轮等权平均。
- [Polygraphy 0.53.6](PORTING.md#scalar-metrics) 在无法打分时可能跳过并判为通过。MoonTensorCheck 对无效输入、非有限值或模型不可用返回 **2**。请只选择图像输出。float32 舍入差异可能影响恰好处于阈值边界的结果。[CPU 对照测试](../tests/perceptual) 要求分数绝对误差不超过 5e-7，并核对实际判定。
