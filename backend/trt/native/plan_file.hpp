// SPDX-License-Identifier: Apache-2.0
// Seekable, read-only input for TensorRT callbacks. Keep POSIX file handling
// separate from CUDA so the cursor and error paths can be tested on CPU.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace mtc {

class PlanFile final {
  int fd_{-1};
  int64_t size_{};
  int64_t position_{};

public:
  enum class Origin { start, current, end };

  explicit PlanFile(const std::string &path) {
    static_assert(sizeof(off_t) >= sizeof(int64_t),
                  "64-bit file offsets required");
    // A wrong path pointing to a FIFO must not block before fstat.
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd_ < 0)
      throw std::runtime_error("cannot open " + path);
    struct stat status{};
    if (::fstat(fd_, &status) != 0 || !S_ISREG(status.st_mode) ||
        status.st_size <= 0) {
      ::close(fd_);
      throw std::runtime_error("expected a non-empty regular engine file: " +
                               path);
    }
    size_ = status.st_size;
  }
  PlanFile(const PlanFile &) = delete;
  PlanFile &operator=(const PlanFile &) = delete;
  ~PlanFile() { ::close(fd_); }

  int64_t size() const noexcept { return size_; }
  int64_t position() const noexcept { return position_; }
  int64_t remaining() const noexcept {
    return position_ >= size_ ? 0 : size_ - position_;
  }

  bool seek(int64_t offset, Origin origin) noexcept {
    int64_t base{};
    switch (origin) {
    case Origin::start:
      break;
    case Origin::current:
      base = position_;
      break;
    case Origin::end:
      base = size_;
      break;
    default:
      return false;
    }
    if (offset < -base || offset > std::numeric_limits<int64_t>::max() - base)
      return false;
    position_ = base + offset;
    return true;
  }

  int64_t read(void *dst, int64_t requested) noexcept {
    if (requested < 0 || (requested > 0 && !dst))
      return -1;
    const int64_t count = std::min(requested, remaining());
    int64_t copied{};
    auto *out = static_cast<unsigned char *>(dst);
    while (copied < count) {
      const size_t chunk =
          static_cast<size_t>(std::min<int64_t>(count - copied, 16LL << 20));
      const ssize_t n = ::pread(fd_, out + copied, chunk, position_);
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        return -1; // EOF before the original end means the file changed.
      position_ += n;
      copied += n;
    }
    return copied;
  }
};

} // namespace mtc
