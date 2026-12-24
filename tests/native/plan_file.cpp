// SPDX-License-Identifier: Apache-2.0
// Verify cursor semantics and short reads without a CUDA or TensorRT SDK.
#include "../../backend/trt/native/plan_file.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>

using mtc::PlanFile;
using Origin = PlanFile::Origin;

static bool rejected(const std::string &path) {
  try {
    PlanFile file(path);
    return false;
  } catch (const std::runtime_error &) {
    return true;
  }
}

int main(int argc, char **argv) {
  assert(argc == 2);
  const std::string folder = argv[1];
  const std::string path = folder + "/stream.plan";
  assert(rejected(folder));
  assert(rejected(path));
  assert(::mkfifo(path.c_str(), 0600) == 0);
  assert(rejected(path));
  assert(::unlink(path.c_str()) == 0);
  int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
  assert(fd >= 0 && rejected(path));
  assert(::write(fd, "abcdefgh", 8) == 8);
  // Only two filesystem blocks are written. The hole crosses 32-bit offsets.
  const off_t large = (1LL << 31) + 23;
  assert(::pwrite(fd, "xyz", 3, large) == 3);
  {
    PlanFile f(path);
    char buf[16]{};
    assert(f.size() == large + 3 && f.position() == 0);
    assert(f.read(nullptr, 0) == 0);
    assert(f.read(nullptr, 1) == -1);
    assert(f.read(buf, -2) == -1);
    assert(f.read(buf, 4) == 4 && !std::memcmp(buf, "abcd", 4));
    assert(f.seek(-1, Origin::current));
    assert(f.read(buf, 4) == 4 && !std::memcmp(buf, "defg", 4));
    assert(f.seek(-3, Origin::end));
    assert(f.position() == large);
    assert(!f.seek(INT64_MAX, Origin::current));
    assert(!f.seek(INT64_MIN, Origin::current));
    assert(!f.seek(-1, Origin::start));
    assert(f.position() == large);
    assert(f.read(buf, INT64_MAX) == 3 && !std::memcmp(buf, "xyz", 3));
    assert(f.read(buf, 8) == 0);
    assert(f.seek(1, Origin::end) && f.remaining() == 0);
    assert(f.seek(large + 2, Origin::start));
    assert(f.read(buf, 1) == 1 && buf[0] == 'z');
    assert(f.seek(4, Origin::start));
    assert(::ftruncate(fd, 5) == 0);
    assert(f.read(buf, 2) == -1);
  }
  assert(::close(fd) == 0);
  assert(::unlink(path.c_str()) == 0);
  std::puts("Engine file offsets, seek boundaries and truncation passed");
  return 0;
}
