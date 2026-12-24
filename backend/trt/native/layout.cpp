// SPDX-License-Identifier: Apache-2.0
//
// TensorRT binding layouts are defined in NvInferRuntime.h. The host API
// sees ordinary row-major tensors and owns the bytes across inferences.
#include "session.hpp"

namespace mtc {
using namespace nvinfer1;

namespace {
ChannelLayout order_for(TensorFormat format) {
  switch (format) {
  case TensorFormat::kLINEAR:
    return {};
  case TensorFormat::kCHW2:
    return {2, 2, false};
  case TensorFormat::kCHW4:
    return {2, 4, false};
  case TensorFormat::kCHW16:
    return {2, 16, false};
  case TensorFormat::kCHW32:
    return {2, 32, false};
  case TensorFormat::kCDHW32:
    return {3, 32, false};
  case TensorFormat::kHWC:
    return {2, 1, true};
  case TensorFormat::kHWC8:
    return {2, 8, true};
  case TensorFormat::kHWC16:
    return {2, 16, true};
  case TensorFormat::kDHWC:
    return {3, 1, true};
  case TensorFormat::kDHWC8:
    return {3, 8, true};
  default:
    // DLA_LINEAR and DLA_HWC4 can pad entire rows independently of C.
    throw std::runtime_error(std::string("unsupported TensorRT I/O layout: ") +
                             format_name(format));
  }
}
} // namespace

ChannelLayout tensor_layout(const ICudaEngine &engine, const char *name,
                            int profile, size_t width) {
  auto layout = order_for(engine.getTensorFormat(name, profile));
  if (!layout.enabled())
    return layout;
  require(engine.getTensorLocation(name) == TensorLocation::kDEVICE &&
              !engine.isShapeInferenceIO(name),
          std::string(name) + ": channel layout requires ordinary device I/O");
  const auto expected = layout.vector_axis(engine.getTensorShape(name).nbDims);
  require(engine.getTensorVectorizedDim(name, profile) == expected,
          std::string(name) + ": unexpected TensorRT vector dimension");
  if (layout.lanes() > 1)
    require(engine.getTensorComponentsPerElement(name, profile) ==
                    static_cast<int32_t>(layout.lanes()) &&
                engine.getTensorBytesPerComponent(name, profile) ==
                    static_cast<int32_t>(width),
            std::string(name) + ": unexpected TensorRT vector width");
  return layout;
}

void Buffer::check_strides(const IExecutionContext &context) const {
  if (!length)
    return;
  const auto strides = context.getTensorStrides(name.c_str());
  require(strides.nbDims == shape.nbDims &&
              layout.compatible(extents, strides.d),
          name + ": unsupported TensorRT channel strides");
}

ChannelTransfer::~ChannelTransfer() {
  for (auto event : events_)
    if (event)
      cudaEventDestroy(event);
  if (slots_)
    cudaFreeHost(slots_);
}

void ChannelTransfer::reserve() {
  if (!slots_) {
    void *memory{};
    cuda_check(cudaMallocHost(&memory, 2 * block_size),
               "allocate channel staging");
    slots_ = static_cast<unsigned char *>(memory);
  }
  for (auto &event : events_)
    if (!event)
      cuda_check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                 "create channel transfer event");
}

void ChannelTransfer::upload(Buffer &input, const void *data, bool narrow,
                             cudaStream_t stream) {
  const auto total = input.layout.bytes();
  if (!total)
    return;
  require(data, "missing channel input data");
  reserve();
  auto *device = static_cast<unsigned char *>(input.address());
  try {
    for (size_t pos = 0; pos < total; pos += block_size) {
      const auto slot = (pos / block_size) % 2;
      auto *block = slots_ + slot * block_size;
      const auto bytes = std::min(total - pos, block_size);
      if (pos >= 2 * block_size)
        cuda_check(cudaEventSynchronize(events_[slot]),
                   "reuse channel input staging");
      input.layout.pack(block, data, pos, bytes, narrow);
      cuda_check(cudaMemcpyAsync(device + pos, block, bytes,
                                 cudaMemcpyHostToDevice, stream),
                 "copy channel input");
      cuda_check(cudaEventRecord(events_[slot], stream),
                 "record channel input");
    }
    cuda_check(cudaStreamSynchronize(stream), "finish channel upload");
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
}

void ChannelTransfer::download(const Buffer &output, void *dest, bool widen,
                               cudaStream_t stream) {
  const auto total = output.layout.bytes();
  if (!total)
    return;
  reserve();
  const auto *device = static_cast<const unsigned char *>(output.address());
  auto consume = [&](size_t pos) {
    const auto slot = (pos / block_size) % 2;
    cuda_check(cudaEventSynchronize(events_[slot]), "receive channel output");
    output.layout.unpack(dest, slots_ + slot * block_size, pos,
                         std::min(total - pos, block_size), widen);
  };
  try {
    size_t pos = 0;
    for (; pos < total; pos += block_size) {
      const auto slot = (pos / block_size) % 2;
      cuda_check(cudaMemcpyAsync(slots_ + slot * block_size, device + pos,
                                 std::min(total - pos, block_size),
                                 cudaMemcpyDeviceToHost, stream),
                 "copy channel output");
      cuda_check(cudaEventRecord(events_[slot], stream),
                 "record channel output");
      if (pos)
        consume(pos - block_size);
    }
    consume(pos - block_size);
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
}
} // namespace mtc
