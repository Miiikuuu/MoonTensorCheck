// SPDX-License-Identifier: Apache-2.0
// Exercise both TensorRT read destinations, independent of whether a given
// engine and SDK choose to place weights directly in device memory.
#include "file_reader.hpp"
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

using mtc::EngineReader;
using Seek = nvinfer1::SeekPosition;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void gpu(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

struct Fixture {
  std::string path =
      (std::filesystem::temp_directory_path() / "mtc-reader-XXXXXX").string();
  int fd = ::mkstemp(path.data());
  cudaStream_t first{};
  cudaStream_t second{};
  unsigned char *device{};
  ~Fixture() {
    if (device)
      cudaFree(device);
    if (first)
      cudaStreamDestroy(first);
    if (second)
      cudaStreamDestroy(second);
    if (fd >= 0) {
      ::close(fd);
      ::unlink(path.c_str());
    }
  }
};

void check_reads(Fixture &f) {
  constexpr int64_t size = (2 << 20) + 957;
  std::vector<unsigned char> expected(size), actual(size);
  for (int64_t i = 0; i < size; ++i)
    expected[i] = static_cast<unsigned char>((31 * i + (i >> 13)) % 251);
  require(::write(f.fd, expected.data(), size) == size, "fixture write");
  gpu(cudaStreamCreateWithFlags(&f.first, cudaStreamNonBlocking));
  gpu(cudaStreamCreateWithFlags(&f.second, cudaStreamNonBlocking));
  void *allocation{};
  gpu(cudaMalloc(&allocation, size));
  f.device = static_cast<unsigned char *>(allocation);

  EngineReader reader(f.path);
  require(reader.read(nullptr, 0, f.first) == 0, "zero read");
  require(reader.read(actual.data(), 13, f.first) == 13, "host read");
  require(reader.seek(-5, Seek::kCUR), "rewind");
  require(reader.read(actual.data() + 8, 14, f.first) == 14, "host reread");
  require(std::equal(actual.begin(), actual.begin() + 22, expected.begin()),
          "host data");
  require(reader.staging_bytes() == 0, "unexpected host allocation");
  require(reader.seek(-3, Seek::kEND), "seek end");
  require(reader.read(actual.data() + size - 3, 12, f.second) == 3,
          "partial read");
  require(reader.read(actual.data(), 1, f.second) == 0, "end of file");
  require(std::equal(actual.end() - 3, actual.end(), expected.end() - 3),
          "tail bytes");
  require(reader.seek(0, Seek::kSET), "seek start");

  // Cross window boundaries, reuse both windows and switch streams while
  // earlier CUDA events may still be pending.
  constexpr int64_t split = (1 << 20) + 101;
  require(reader.read(f.device, split, f.first) == split, "device read");
  require(reader.read(f.device + split, size, f.second) == size - split,
          "device tail");
  reader.finish();
  require(reader.staging_bytes() == (1 << 20), "staging bound");
  require(reader.device_bytes() == size && reader.host_bytes() == 30 &&
              reader.seeks() == 3 && reader.file_bytes() == size,
          "reader accounting");
  gpu(cudaMemcpy(actual.data(), f.device, size, cudaMemcpyDeviceToHost));
  require(actual == expected, "multi-window device data");

  // No explicit finish. The destructor must wait for the pending transfer.
  {
    EngineReader last(f.path);
    require(last.seek(123, Seek::kSET), "offset");
    require(last.read(f.device, 257, f.first) == 257, "short device read");
    require(last.staging_bytes() == (512 << 10), "one window");
  }
  gpu(cudaMemcpy(actual.data(), f.device, 257, cudaMemcpyDeviceToHost));
  require(
      std::equal(actual.begin(), actual.begin() + 257, expected.begin() + 123),
      "pending transfer");
}

void check_failures(Fixture &f) {
  unsigned char one{};
  EngineReader bad(f.path);
  require(!bad.seek(-1, Seek::kSET), "negative offset");
  require(bad.read(&one, 1, nullptr) == -1, "error must persist");
  EngineReader truncated(f.path);
  require(::ftruncate(f.fd, 0) == 0, "truncate");
  require(truncated.read(f.device, 1, f.first) == -1, "short read");
  try {
    truncated.finish();
  } catch (const std::runtime_error &e) {
    require(std::string(e.what()).find("short read") != std::string::npos,
            "wrong failure");
    return;
  }
  throw std::runtime_error("finish did not report truncated file");
}

} // namespace

int main() {
  try {
    Fixture f;
    require(f.fd >= 0, "temporary file");
    check_reads(f);
    check_failures(f);
    std::puts("TensorRT reader host and CUDA callbacks passed");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "TensorRT reader test failed: %s\n", e.what());
    return 1;
  }
}
