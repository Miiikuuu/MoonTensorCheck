// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace mtc {

// Logical tensors in the public API are always dense row-major. TensorRT
// may store a padded vector of channels at each physical location. Split
// only on vector boundaries, so any block can be converted independently.
class ChannelLayout {
  int trailing_{};
  size_t lanes_{1};
  bool minor_{};
  size_t axis_{}, channels_{}, groups_{}, spatial_{}, width_{}, physical_{};

  static size_t product(size_t a, size_t b) {
    if (b && a > INT32_MAX / b)
      throw std::runtime_error("TensorRT physical tensor exceeds 2 GiB");
    return a * b;
  }

  void check_block(const void *dest, const void *src, size_t offset,
                   size_t bytes) const {
    if (!enabled() || !width_ || offset > physical_ ||
        (bytes && (!dest || !src)) || bytes > physical_ - offset ||
        offset % (lanes_ * width_) || bytes % (lanes_ * width_))
      throw std::runtime_error("invalid TensorRT vector block");
  }

  template <bool Packing = false, typename Visit>
  void visit(size_t offset, size_t bytes, Visit copy) const {
    if (!bytes)
      return;
    // Vector-major: one group per slice. Vector-minor: all channel
    // groups for a point are contiguous. Treat them as one wider row.
    const auto width = minor_ ? groups_ * lanes_ : lanes_;
    const auto per_slice = minor_ ? size_t{1} : groups_;
    size_t left = bytes / width_;
    size_t start = offset / width_;
    size_t packed = 0;
    while (left) {
      const auto row = start / width;
      const auto slice = row / spatial_;
      const auto point = row % spatial_;
      const auto channel = slice % per_slice * width;
      const auto logical =
          (slice / per_slice * channels_ + channel) * spatial_ + point;
      const auto used = std::min(width, channels_ - channel);
      const auto first = start % width;
      size_t consumed;
      if (first || left < width) {
        // Only a vector-minor row can straddle a transfer boundary.
        consumed = std::min(left, width - first);
        const auto end = std::min(used, first + consumed);
        for (size_t lane = first; lane < end; ++lane)
          copy(packed + (lane - first), logical + lane * spatial_);
      } else {
        const auto rows = std::min(spatial_ - point, left / width);
        consumed = rows * width;
        // Keep the strided reads in small, fixed groups for RGB and
        // wide vectors. Unpacking benefits from the simple loop below.
        if (Packing && used == 3) {
          for (size_t p = 0; p < rows; ++p)
            for (size_t lane = 0; lane < 3; ++lane)
              copy(packed + p * width + lane, logical + p + lane * spatial_);
        } else if (Packing && used % 8 == 0) {
          for (size_t p = 0; p < rows; ++p)
            for (size_t first_lane = 0; first_lane < used; first_lane += 8)
              for (size_t j = 0; j < 8; ++j) {
                const auto lane = first_lane + j;
                copy(packed + p * width + lane, logical + p + lane * spatial_);
              }
        } else {
          for (size_t p = 0; p < rows; ++p)
            for (size_t lane = 0; lane < used; ++lane)
              copy(packed + p * width + lane, logical + p + lane * spatial_);
        }
      }
      left -= consumed;
      packed += consumed;
      start += consumed;
    }
  }

  // Resolve component width once per block. A fixed-size memcpy compiles
  // to unaligned scalar loads/stores without a library call per value.
  template <bool Pack>
  void raw(void *dest, const void *source, size_t offset, size_t bytes) const {
    auto *to = static_cast<unsigned char *>(dest);
    const auto *from = static_cast<const unsigned char *>(source);
    auto transfer = [&](auto size) {
      constexpr auto width = decltype(size)::value;
      visit<Pack>(offset, bytes, [&](size_t packed, size_t logical) {
        const auto out = Pack ? packed : logical;
        const auto in = Pack ? logical : packed;
        std::memcpy(to + out * width, from + in * width, width);
      });
    };
    switch (width_) {
    case 1:
      return transfer(std::integral_constant<size_t, 1>{});
    case 2:
      return transfer(std::integral_constant<size_t, 2>{});
    case 4:
      return transfer(std::integral_constant<size_t, 4>{});
    case 8:
      return transfer(std::integral_constant<size_t, 8>{});
    default:
      throw std::runtime_error("invalid TensorRT component width");
    }
  }

public:
  ChannelLayout() = default;
  ChannelLayout(int trailing, size_t lanes, bool minor)
      : trailing_(trailing), lanes_(lanes), minor_(minor) {
    if ((trailing != 2 && trailing != 3) || !lanes || lanes > 32 ||
        (lanes & (lanes - 1)))
      throw std::runtime_error("invalid TensorRT channel layout");
  }

  bool enabled() const { return trailing_ != 0; }
  size_t bytes() const { return physical_; }
  size_t lanes() const { return lanes_; }
  int vector_axis(int rank) const {
    return lanes_ == 1 ? -1 : rank - trailing_ - 1;
  }

  void resize(const std::vector<int32_t> &dims, size_t width) {
    if (!enabled() || static_cast<int>(dims.size()) <= trailing_ ||
        !(width == 1 || width == 2 || width == 4 || width == 8))
      throw std::runtime_error("invalid TensorRT channel rank or width");
    for (const auto dim : dims)
      if (dim < 0)
        throw std::runtime_error("unresolved TensorRT channel dimension");
    axis_ = dims.size() - trailing_ - 1;
    width_ = width;
    channels_ = static_cast<size_t>(dims[axis_]);
    groups_ = (channels_ + lanes_ - 1) / lanes_;
    physical_ = 0;
    if (std::find(dims.begin(), dims.end(), 0) != dims.end())
      return;
    size_t batches = 1;
    spatial_ = 1;
    for (size_t i = 0; i < axis_; ++i)
      batches = product(batches, dims[i]);
    for (size_t i = axis_ + 1; i < dims.size(); ++i)
      spatial_ = product(spatial_, dims[i]);
    physical_ =
        product(product(batches, spatial_), product(groups_, lanes_ * width_));
  }

  // TensorRT reports strides in vectors. Unit extents never change the
  // address, so accept alternate strides only along those dimensions.
  bool compatible(const std::vector<int32_t> &dims,
                  const int64_t *strides) const {
    if (!physical_)
      return true;
    if (!strides || dims.size() != axis_ + trailing_ + 1)
      return false;
    size_t stride = minor_ ? groups_ : 1;
    for (size_t i = dims.size(); i-- > 0;) {
      const size_t extent = i == axis_ ? groups_ : static_cast<size_t>(dims[i]);
      const bool moved = i == axis_ && minor_;
      const auto expected = static_cast<int64_t>(moved ? 1 : stride);
      if (extent > 1 && strides[i] != expected)
        return false;
      if (!moved)
        stride *= extent;
    }
    return true;
  }

  void pack(void *block, const void *source, size_t offset, size_t bytes,
            bool narrow) const {
    check_block(block, source, offset, bytes);
    if (narrow && width_ != sizeof(float))
      throw std::runtime_error("expected a float32 TensorRT channel layout");
    // Never expose stale data from a previous batch in the padded lanes.
    if (bytes && channels_ % lanes_)
      std::memset(block, 0, bytes);
    if (!narrow)
      return raw<true>(block, source, offset, bytes);
    auto *dest = static_cast<unsigned char *>(block);
    visit(offset, bytes, [&](size_t packed, size_t logical) {
      const auto x =
          static_cast<float>(static_cast<const double *>(source)[logical]);
      std::memcpy(dest + packed * sizeof(float), &x, sizeof(float));
    });
  }

  void unpack(void *dest, const void *block, size_t offset, size_t bytes,
              bool widen) const {
    check_block(dest, block, offset, bytes);
    if (widen && width_ != sizeof(float))
      throw std::runtime_error("expected a float32 TensorRT channel layout");
    if (!widen)
      return raw<false>(dest, block, offset, bytes);
    const auto *source = static_cast<const unsigned char *>(block);
    visit(offset, bytes, [&](size_t packed, size_t logical) {
      float value;
      std::memcpy(&value, source + packed * sizeof(float), sizeof(float));
      static_cast<double *>(dest)[logical] = value;
    });
  }
};

} // namespace mtc
