// SPDX-License-Identifier: Apache-2.0
// Check each logical coordinate against an independent physical offset
// formula. This test does not require the TensorRT headers or CUDA.
#include "../../backend/trt/native/layout.hpp"
#include <cassert>
#include <iostream>

using mtc::ChannelLayout;
using Bytes = std::vector<unsigned char>;

static void check(size_t lanes, size_t width, bool minor, int trailing,
                  int channels) {
  ChannelLayout layout(trailing, lanes, minor);
  std::vector<int32_t> dims{2, 3, channels};
  if (trailing == 3)
    dims.push_back(2);
  dims.insert(dims.end(), {3, 5});
  layout.resize(dims, width);
  const size_t c = channels;
  const size_t spatial = trailing == 3 ? 30 : 15;
  const size_t groups = (c + lanes - 1) / lanes;
  const size_t count = 6 * c * spatial;
  assert(layout.vector_axis(dims.size()) == (lanes == 1 ? -1 : 2));
  assert(layout.bytes() == 6 * spatial * groups * lanes * width);

  const int64_t step = minor ? groups : 1;
  const int64_t batch = spatial * groups;
  std::vector<int64_t> strides{3 * batch, batch,
                               minor ? 1 : static_cast<int64_t>(spatial)};
  if (trailing == 3)
    strides.push_back(15 * step);
  strides.insert(strides.end(), {5 * step, step});
  assert(layout.compatible(dims, strides.data()));
  ++strides.back();
  assert(!layout.compatible(dims, strides.data()));
  assert(!layout.compatible(dims, nullptr));

  Bytes src(count * width);
  Bytes expected(layout.bytes(), 0);
  Bytes actual(layout.bytes(), 0xAC);
  Bytes dst(src.size(), 0xCE);
  for (size_t i = 0; i < count; ++i) {
    const size_t n = i / (c * spatial), channel = i / spatial % c,
                 p = i % spatial;
    const size_t vector = minor ? (n * spatial + p) * groups + channel / lanes
                                : (n * groups + channel / lanes) * spatial + p;
    const size_t physical = vector * lanes + channel % lanes;
    for (size_t j = 0; j < width; ++j) {
      src[i * width + j] = (i * 113 + j * 7 + 5) % 251 + 1;
      expected[physical * width + j] = src[i * width + j];
    }
  }
  const size_t block = 7 * lanes * width;
  for (size_t pos = 0; pos < actual.size(); pos += block) {
    const size_t bytes = std::min(block, actual.size() - pos);
    layout.pack(actual.data() + pos, src.data(), pos, bytes, false);
    layout.unpack(dst.data(), expected.data() + pos, pos, bytes, false);
  }
  assert(actual == expected && src == dst);

  layout.resize({0, channels, 2, 5}, width);
  assert(layout.bytes() == 0);
  layout.pack(nullptr, nullptr, 0, 0, false);
  layout.unpack(nullptr, nullptr, 0, 0, false);
  layout.resize(dims, width);
  assert(layout.bytes() == actual.size());
}

static void convert(bool minor) {
  ChannelLayout layout(2, 32, minor);
  layout.resize({1, 35, 5, 257}, 4);
  constexpr size_t block = 256 * 1024;
  assert(layout.bytes() > block);
  Bytes stage(block, 0xAD);
  std::vector<double> in(35 * 5 * 257), out(in.size());
  for (size_t i = 0; i < in.size(); ++i)
    in[i] = (static_cast<double>(i) - 17) / 7;
  for (size_t pos = 0; pos < layout.bytes(); pos += block) {
    const auto bytes = std::min(block, layout.bytes() - pos);
    layout.pack(stage.data(), in.data(), pos, bytes, true);
    layout.unpack(out.data(), stage.data(), pos, bytes, true);
  }
  for (size_t i = 0; i < in.size(); ++i)
    assert(out[i] == static_cast<float>(in[i]));
}

template <typename Test> static void rejects(Test test) {
  try {
    test();
    assert(false);
  } catch (const std::runtime_error &) {
  }
}

int main() {
  int cases = 0;
  for (bool minor : {false, true}) {
    convert(minor);
    for (int trailing : {2, 3})
      for (size_t lanes : {1, 2, 4, 8, 16, 32})
        for (size_t width : {1, 2, 4, 8})
          for (int channels : {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
            check(lanes, width, minor, trailing, channels);
            ++cases;
          }
  }
  rejects([] { ChannelLayout(2, 3, false); });
  rejects([] { ChannelLayout(4, 4, false); });
  ChannelLayout layout(2, 32, false);
  rejects([&] { layout.resize({1, 2}, 4); });
  rejects([&] { layout.resize({-1, 2, 3}, 4); });
  rejects([&] { layout.resize({3, 2, 3}, 3); });
  rejects([&] { layout.resize({1, 1, 65536, 256}, 4); });
  layout.resize({1, 1, 2, 2}, 4);
  Bytes block(layout.bytes(), 0xA5);
  rejects([&] { layout.pack(nullptr, block.data(), 0, 128, false); });
  rejects([&] { layout.pack(block.data(), nullptr, 0, 128, false); });
  rejects([&] { layout.unpack(block.data(), nullptr, 0, 128, false); });
  rejects([&] { layout.unpack(nullptr, block.data(), 0, 128, false); });
  rejects([&] { layout.pack(block.data(), block.data(), 0, 127, false); });
  assert(block == Bytes(layout.bytes(), 0xA5));
  rejects([&] {
    layout.pack(block.data(), block.data(), 0, block.size() + 1, false);
  });
  rejects([&] { layout.unpack(block.data(), block.data(), 1, 128, false); });
  rejects([&] { layout.unpack(block.data(), block.data(), 0, 127, false); });
  std::cout << cases
            << " channel layouts, padding, conversion and bounds passed\n";
}
