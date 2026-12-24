// SPDX-License-Identifier: Apache-2.0
#include "session.hpp"

namespace mtc {
using namespace nvinfer1;

Json dimensions(const Dims &dims) {
  if (dims.nbDims < 0)
    return nullptr;
  return Json(std::vector<int64_t>(dims.d, dims.d + dims.nbDims));
}

const char *type_name(DataType type) {
  switch (type) {
  case DataType::kFLOAT:
    return "float32";
  case DataType::kHALF:
    return "float16";
  case DataType::kBF16:
    return "bfloat16";
  case DataType::kINT64:
    return "int64";
  case DataType::kINT32:
    return "int32";
  case DataType::kINT8:
    return "int8";
  case DataType::kUINT8:
    return "uint8";
  case DataType::kBOOL:
    return "bool";
  case DataType::kFP8:
    return "fp8";
  case DataType::kINT4:
    return "int4";
  case DataType::kFP4:
    return "fp4";
#if NV_TENSORRT_VERSION >= 101600
  case DataType::kE8M0:
    return "e8m0";
#endif
  default:
    return "unsupported";
  }
}

Buffer::~Buffer() {
  if (device_)
    cudaFree(device_);
  if (host_)
    cudaFreeHost(host_);
}

void Buffer::reserve_data(size_t size) {
  // TensorRT still requires a unique non-null address for an empty tensor.
  size = std::max<size_t>(size, 1);
  if (!is_host_ && size > device_size_) {
    if (device_)
      cuda_check(cudaFree(device_), "release device memory");
    device_size_ = 0;
    device_ = nullptr;
    cuda_check(cudaMalloc(&device_, size), "allocate device memory");
    device_size_ = size;
  }
  if (!layout.enabled() && !direct_size(size))
    reserve_host(size);
}

void Buffer::reserve_host(size_t size) {
  if (size > host_size_) {
    if (host_)
      cuda_check(cudaFreeHost(host_), "release pinned memory");
    host_size_ = 0;
    host_ = nullptr;
    cuda_check(cudaMallocHost(&host_, size), "allocate pinned memory");
    host_size_ = size;
  }
}

void Buffer::resize(const Dims &dims, bool allocate) {
  require(dims.nbDims >= 0 && dims.nbDims <= Dims::MAX_DIMS,
          name + ": invalid tensor rank");
  extents.resize(dims.nbDims);
  length = width;
  for (int i = 0; i < dims.nbDims; ++i) {
    auto n = dims.d[i];
    require(n >= 0 && n <= INT32_MAX,
            name + ": unresolved or invalid dimension");
    require(!n || length <= INT32_MAX / static_cast<size_t>(n),
            name + ": tensor too large");
    extents[i] = static_cast<int32_t>(n);
    length *= static_cast<size_t>(n);
  }
  shape = dims;
  if (layout.enabled())
    layout.resize(extents, width);
  const auto physical = layout.enabled() ? layout.bytes() : length;
  if (allocate)
    reserve_data(physical);
  else {
    require(address() && physical <= (is_host_ ? host_size_ : device_size_),
            name + ": output exceeds allocation");
    // The allocator may have been asked for a larger, padded buffer before
    // TensorRT notified us of the actual data-dependent dimensions.
    if (!is_host_ && !direct() && !layout.enabled())
      reserve_host(std::max<size_t>(length, 1));
  }
}

void Buffer::transfer(bool input, cudaStream_t stream) {
  if (is_host_ || direct() || layout.enabled() || length == 0)
    return;
  const auto direction =
      input ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
  cuda_check(cudaMemcpyAsync(input ? device_ : host_, input ? host_ : device_,
                             length, direction, stream),
             input ? "copy input to GPU" : "copy output to CPU");
}

void *Buffer::reallocateOutputAsync(const char *, void *, uint64_t size,
                                    uint64_t alignment, cudaStream_t) noexcept {
  if (size > INT32_MAX)
    return nullptr;
  try {
    reserve_data(size);
    if (alignment && reinterpret_cast<uintptr_t>(address()) % alignment)
      return nullptr;
    return address();
  } catch (...) {
    return nullptr;
  }
}
} // namespace mtc
