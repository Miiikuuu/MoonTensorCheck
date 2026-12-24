// SPDX-License-Identifier: Apache-2.0
// CPU-only harness for the production layout code. The caller owns the
// physical buffer so we can compare it byte-for-byte with Polygraphy.
#include "../backend/trt/native/layout.hpp"

extern "C" int convert_channels(int batches, int channels, int height,
                                int width, int lanes, int element, bool pack,
                                void *logical, size_t logical_size,
                                void *physical, size_t physical_size) noexcept {
  try {
    mtc::ChannelLayout layout(2, lanes, false);
    const std::vector<int32_t> shape{batches, channels, height, width};
    layout.resize(shape, element);
    if (!logical || !physical || !layout.bytes() ||
        physical_size != layout.bytes() ||
        logical_size !=
            static_cast<size_t>(element) * batches * channels * height * width)
      return -1;
    constexpr size_t block = 256 * 1024;
    for (size_t pos = 0; pos < physical_size; pos += block) {
      const auto bytes = std::min(block, physical_size - pos);
      auto *data = static_cast<unsigned char *>(physical) + pos;
      if (pack)
        layout.pack(data, logical, pos, bytes, false);
      else
        layout.unpack(logical, data, pos, bytes, false);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
