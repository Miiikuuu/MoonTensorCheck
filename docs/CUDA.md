# Native CUDA arrays and streams

[English](#english) · [简体中文](#简体中文)

## English

Use the [native CUDA package](../cuda) to exchange packed tensors with a GPU in the current process. The normal build needs no CUDA headers. To run it on Linux, install a compatible NVIDIA driver and CUDA runtime. The loader tries `libcudart.so`, `libcudart.so.13` and `libcudart.so.12`. Set `MTC_CUDA_RUNTIME` to a trusted shared library path to select a particular installation. This module does not require TensorRT or Python.

```sh
moon run cmd/moontensorcheck -- inspect runtime --cuda --json
moon run examples/cuda
moon run examples/cuda -- --pageable
```

The command reports the shared library version, driver API version and visible device count. The [example](../examples/cuda/main.mbt) sends both Int64 limits without converting them to Double. It shrinks a buffer, reads an eight-byte view and submits two round trips before collecting either result. Check `reused` and `bytes`. The first run reserves 32 staging bytes. The second requests zero. Both close the stream and check that pinned storage is released after the transfers finish.

### Copy a packed tensor

Import `"Miiikuuu/moon_tensor_check" @mtc` and `"Miiikuuu/moon_tensor_check/cuda"` in a native package. Use `buffer.copy_from(input)` and `buffer.copy_to(name=input.name)` for synchronous calls. For ordered work, use a stream and collect each result once.

```moonbit
///|
/// Return an independent host copy after an ordered CUDA round trip.
pub fn round_trip(input : @mtc.PackedTensor) -> @mtc.PackedTensor raise @mtc.InputError {
  let device = @cuda.open()
  defer device.close()
  let stream = device.stream(pinned_limit=256 * 1024)
  defer stream.close()
  let buffer = device.array(input.shape, dtype=input.dtype)
  defer buffer.close()
  let write = stream.upload(buffer, input)
  defer write.close()
  let read = stream.download(buffer.view(), name=input.name)
  defer read.close()
  let result = read.wait()
  write.wait()
  result
}
```

- A stream and its arrays must come from the same device handle. `open(device=0)` uses the first visible ordinal. No operation resets the shared CUDA context.
- `array(shape, dtype=F32)` and `raw(bytes)` return uninitialized storage. Upload the exact shape and dtype. A view can reinterpret part of the logical array at an aligned byte offset. A shape change invalidates views. Growth beyond capacity allocates fresh storage.
- Device and stream pointers are borrowed addresses for native code in this process. Keep the owner alive until all native accesses complete. Synchronize before using the data on another stream, resizing or closing native resources. Process-isolated workers exchange host tensors.
- Each stream lazily caches one pinned buffer per direction, up to 512 KiB each by default. `pinned_bytes()` reports the combined capacities. `pinned_limit=0` disables this cache. Above the limit or when a slot is occupied, the operation retains ordinary host bytes. [CUDA may block the host](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html) for those transfers. Pending operations and returned tensors still require their own storage.
- A transfer keeps the original device allocation alive. `wait()` reports errors. `close()` discards the result and waits for outstanding work on that ticket. Closing the stream leaves existing tickets valid. Keep a bounded number in flight.

### Verify

Run `bash tests/native/check_cuda.sh` for delayed CPU copies and injected failures under AddressSanitizer and UndefinedBehaviorSanitizer. With the [GPU test environment](TENSORRT.md#english), run `PYTHONPATH=tests:tests/accelerators python -m unittest -v test_cuda_device` after a release build. The [test](../tests/accelerators/test_cuda_device.py) compares device count, driver, runtime, buffer reuse and exact bytes with CUDA bindings and Polygraphy. See [round-trip measurements](../benchmarks/README.md#cuda-copies).

## 简体中文

[CUDA 原生包](../cuda)用于在当前进程和 GPU 之间传输原始张量。默认编译无需 CUDA 头文件。Linux 上运行时需安装兼容的 NVIDIA 驱动和 CUDA 运行库。加载器按顺序查找 `libcudart.so`、`libcudart.so.13` 和 `libcudart.so.12`，也可通过 `MTC_CUDA_RUNTIME` 指定可信的动态库路径。这个包可以独立使用，无需安装 TensorRT 或 Python。

```sh
moon run cmd/moontensorcheck -- inspect runtime --cuda --json
moon run examples/cuda
moon run examples/cuda -- --pageable
```

第一条命令显示实际加载的运行库版本、驱动支持的 API 版本和可见设备数。[示例](../examples/cuda/main.mbt)直接传输 Int64 的最大值和最小值，避免经过 Double 丢失精度。它先缩小数组，读取最后 8 个字节，再连续提交两组往返传输。检查 `reused` 和 `bytes`。第一次运行申请 32 字节的锁页缓冲，第二次禁用锁页。两次都会提前关闭流，并检查传输完成后缓冲容量归零。

### 传输原始张量

在原生包里导入 `"Miiikuuu/moon_tensor_check" @mtc` 和 `"Miiikuuu/moon_tensor_check/cuda"`。同步传输用 `buffer.copy_from(input)` 和 `buffer.copy_to(name=input.name)`。要按顺序提交多笔操作，可以使用流，每个结果只取一次。

```moonbit
///|
/// Return an independent host copy after an ordered CUDA round trip.
pub fn round_trip(input : @mtc.PackedTensor) -> @mtc.PackedTensor raise @mtc.InputError {
  let device = @cuda.open()
  defer device.close()
  let stream = device.stream(pinned_limit=256 * 1024)
  defer stream.close()
  let buffer = device.array(input.shape, dtype=input.dtype)
  defer buffer.close()
  let write = stream.upload(buffer, input)
  defer write.close()
  let read = stream.download(buffer.view(), name=input.name)
  defer read.close()
  let result = read.wait()
  write.wait()
  result
}
```

- 数组与流需要由同一个设备句柄创建。`open(device=0)` 选择第一个可见设备。关闭设备句柄会保留共享 CUDA 上下文。
- `array(shape, dtype=F32)` 和 `raw(bytes)` 分配未初始化的存储。上传时要求类型和形状都匹配。视图可以在逻辑范围内从对齐的字节偏移处重新解释数据。改变形状会让旧视图失效，超过容量时会申请新的存储。
- 设备与流的地址只适用于当前进程内的原生调用。外部使用结束前需保持所有者存活。在其他流使用数据、调整大小或关闭原生资源前，先同步外部操作。跨进程的工作进程使用主机张量传输数据。
- 每条流按需缓存一个上传和一个下载缓冲，默认每个最多 512 KiB。`pinned_bytes()` 返回两者的容量之和，`pinned_limit=0` 关闭锁页缓存。传输超过上限或同方向的缓冲尚在使用时会保留普通主机内存，这种情况下 [CUDA 可能阻塞调用线程](https://docs.nvidia.com/cuda/cuda-runtime-api/api-sync-behavior.html)。未完成的传输和已返回的张量仍需各自的存储。
- 每笔传输保留原始设备存储。调用 `wait()` 获取结果和错误。传输对象的 `close()` 会等待该次操作并丢弃结果。关闭流后仍可取回已提交的结果。批量处理时请限制同时在途的任务数。

### 验证

执行 `bash tests/native/check_cuda.sh` 在 CPU 上模拟延迟拷贝与故障，使用 AddressSanitizer 和 UndefinedBehaviorSanitizer 检查原生内存访问。准备好 [GPU 测试环境](TENSORRT.md#简体中文)和发布版后，执行 `PYTHONPATH=tests:tests/accelerators python -m unittest -v test_cuda_device`。[实机测试](../tests/accelerators/test_cuda_device.py)与 CUDA 绑定及 Polygraphy 对照设备数、驱动、运行库、缓冲复用和逐字节结果。参见[往返传输实测](../benchmarks/README.md#cuda-传输)。
