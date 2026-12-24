// SPDX-License-Identifier: Apache-2.0
#include "file_reader.hpp"

namespace mtc {

bool EngineReader::fail(const char *message) noexcept {
  if (!error_)
    error_ = message;
  return false;
}

bool EngineReader::check(cudaError_t status) noexcept {
  if (status == cudaSuccess)
    return true;
  const char *message = cudaGetErrorString(status);
  return fail(message ? message : "CUDA error reading TensorRT engine");
}

bool EngineReader::wait(Window &window) noexcept {
  if (!window.borrowed)
    return true;
  if (!check(cudaEventSynchronize(window.event)))
    return false;
  window.borrowed = false;
  return true;
}

bool EngineReader::acquire(Window &window) noexcept {
  if (window.data)
    return wait(window);
  return check(
             cudaEventCreateWithFlags(&window.event, cudaEventDisableTiming)) &&
         check(cudaMallocHost(&window.data, kChunk));
}

EngineReader::~EngineReader() {
  for (auto &window : windows_) {
    wait(window);
    if (window.event)
      cudaEventDestroy(window.event);
    if (window.data)
      cudaFreeHost(window.data);
  }
}

size_t EngineReader::staging_bytes() const noexcept {
  size_t size = 0;
  for (const auto &window : windows_)
    if (window.data)
      size += kChunk;
  return size;
}

void EngineReader::finish() {
  for (auto &window : windows_)
    wait(window);
  if (error_)
    throw std::runtime_error(std::string("engine stream: ") + error_);
}

bool EngineReader::seek(int64_t offset, nvinfer1::SeekPosition where) noexcept {
  if (error_)
    return false;
  PlanFile::Origin origin;
  switch (where) {
  case nvinfer1::SeekPosition::kSET:
    origin = PlanFile::Origin::start;
    break;
  case nvinfer1::SeekPosition::kCUR:
    origin = PlanFile::Origin::current;
    break;
  case nvinfer1::SeekPosition::kEND:
    origin = PlanFile::Origin::end;
    break;
  default:
    return fail("unknown seek origin");
  }
  if (!file_.seek(offset, origin))
    return fail("invalid engine file offset");
  ++seeks_;
  return true;
}

int64_t EngineReader::read(void *destination, int64_t bytes,
                           cudaStream_t stream) noexcept {
  if (error_)
    return -1;
  if (bytes < 0 || (bytes > 0 && !destination)) {
    fail("invalid engine read request");
    return -1;
  }
  const int64_t count = std::min(bytes, file_.remaining());
  if (count == 0)
    return 0;
  cudaPointerAttributes attributes{};
  if (!check(cudaPointerGetAttributes(&attributes, destination)))
    return -1;
  if (attributes.type == cudaMemoryTypeDevice ||
      attributes.type == cudaMemoryTypeManaged)
    return read_device(destination, count, stream);
  // The caller owns the host destination. No staging allocation is needed.
  if (file_.read(destination, count) != count) {
    fail("short read of engine file");
    return -1;
  }
  to_host_ += static_cast<uint64_t>(count);
  return count;
}

int64_t EngineReader::read_device(void *destination, int64_t bytes,
                                  cudaStream_t stream) noexcept {
  // Let the previous copy finish while pread fills the other window.
  auto *out = static_cast<unsigned char *>(destination);
  int64_t copied = 0;
  while (copied < bytes) {
    auto &window = windows_[next_];
    if (!acquire(window))
      return -1;
    const auto amount = std::min<int64_t>(kChunk, bytes - copied);
    if (file_.read(window.data, amount) != amount) {
      fail("short read of engine weights");
      return -1;
    }
    if (!check(cudaMemcpyAsync(out + copied, window.data,
                               static_cast<size_t>(amount),
                               cudaMemcpyHostToDevice, stream)))
      return -1;
    if (!check(cudaEventRecord(window.event, stream))) {
      // No event was recorded. Synchronize before the window can be freed.
      cudaStreamSynchronize(stream);
      return -1;
    }
    window.borrowed = true;
    next_ = (next_ + 1) % windows_.size();
    copied += amount;
    to_device_ += static_cast<uint64_t>(amount);
  }
  return copied;
}

} // namespace mtc
