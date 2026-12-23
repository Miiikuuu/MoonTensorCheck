// SPDX-License-Identifier: Apache-2.0
//
// A process owns each optional Python session. File descriptor 3 carries
// little-endian length-prefixed frames. No interpreter is linked into the
// MoonBit executable. All pointers are borrowed except the returned objects.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "transport.h"
#include <stdlib.h>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifndef _WIN32
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
extern char **environ;
#endif

#ifndef _WIN32
static int64_t now_ms(void) {
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
    return -1;
  return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void stop(Worker *w, int graceful) {
  if (w->arena) {
    munmap(w->arena, MTC_WINDOW * 2u);
    w->arena = NULL;
  }
  if (w->fd >= 0) {
    close(w->fd);
    w->fd = -1;
  }
  if (w->pid <= 0)
    return;
  pid_t pid = w->pid;
  w->pid = -1;
  // Never signal after reaping. Allow the framework to close a normal
  // session. A failed exchange has no usable protocol state left.
  for (int i = 0; i < (graceful ? 100 : 1); i++) {
    pid_t result = waitpid(pid, NULL, WNOHANG);
    if (result == pid || (result < 0 && errno == ECHILD))
      return;
    if (graceful) {
      const struct timespec delay = {0, 10000000};
      nanosleep(&delay, NULL);
    }
  }
  if (kill(-pid, SIGKILL) != 0)
    kill(pid, SIGKILL);
  while (waitpid(pid, NULL, 0) < 0 && errno == EINTR) {
  }
}

void mtc_worker_fail(Worker *w, const char *what, int error) {
  if (!w->error[0])
    snprintf(w->error, sizeof w->error, "Python worker %s%s%s", what,
             error ? ": " : "", error ? strerror(error) : "");
  stop(w, 0);
}

// Failure to obtain bounded shared memory is non-fatal. Both peers then
// exchange the same frames over the socket, including on non-Linux hosts.
static int make_arena(Worker *w) {
#if defined(__linux__) && defined(MFD_ALLOW_SEALING) && defined(F_ADD_SEALS)
  const char *mode = getenv("MTC_WORKER_SHM");
  if (mode && !strcmp(mode, "0"))
    return -1;
  int fd = memfd_create("mtc-tensors", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  if (fd < 0)
    return -1;
  int separate = fcntl(fd, F_DUPFD_CLOEXEC, 5);
  close(fd);
  if (separate < 0)
    return -1;
  if (!ftruncate(separate, MTC_WINDOW * 2u) &&
      !fcntl(separate, F_ADD_SEALS,
             F_SEAL_SEAL | F_SEAL_SHRINK | F_SEAL_GROW)) {
    void *ptr = mmap(NULL, MTC_WINDOW * 2u, PROT_READ | PROT_WRITE, MAP_SHARED,
                     separate, 0);
    if (ptr != MAP_FAILED) {
      w->arena = ptr;
      return separate;
    }
  }
  close(separate);
#else
  (void)w;
#endif
  return -1;
}

static int launch(Worker *w, char *python, char *code) {
  int stderr_closed = fcntl(2, F_GETFD) < 0 && errno == EBADF;
  int ends[2];
#ifdef SOCK_CLOEXEC
  if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, ends))
    return errno;
#else
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, ends))
    return errno;
  if (fcntl(ends[0], F_SETFD, FD_CLOEXEC) < 0 ||
      fcntl(ends[1], F_SETFD, FD_CLOEXEC) < 0) {
    int error = errno;
    close(ends[0]);
    close(ends[1]);
    return error;
  }
#endif
  w->fd = ends[0];
  // The program can be run with closed standard descriptors. Reserve an
  // independent source before the child redirects any descriptor.
  int child = fcntl(ends[1], F_DUPFD_CLOEXEC, 5);
  int error = child < 0 ? errno : 0;
  close(ends[1]);
  if (error)
    return error;
#ifdef SO_NOSIGPIPE
  int on = 1;
  if (setsockopt(w->fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on))) {
    error = errno;
    close(child);
    return error;
  }
#endif
  int arena = make_arena(w);
  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attr;
  error = posix_spawn_file_actions_init(&actions);
  if (error)
    goto done;
  error = posix_spawnattr_init(&attr);
  if (error)
    goto free_actions;
  if (!error)
    error = posix_spawn_file_actions_adddup2(&actions, child, 3);
  if (!error && arena >= 0)
    error = posix_spawn_file_actions_adddup2(&actions, arena, 4);
  if (!error)
    error =
        posix_spawn_file_actions_addopen(&actions, 0, "/dev/null", O_RDONLY, 0);
  if (!error && stderr_closed)
    error =
        posix_spawn_file_actions_addopen(&actions, 2, "/dev/null", O_WRONLY, 0);
  if (!error)
    error = posix_spawn_file_actions_adddup2(&actions, 2, 1);
#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 34)
  if (!error)
    error =
        posix_spawn_file_actions_addclosefrom_np(&actions, arena >= 0 ? 5 : 4);
#endif
#endif
  if (!error)
    error = posix_spawnattr_setpgroup(&attr, 0);
  if (!error)
    error = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
  if (!error) {
    char *argv[] = {
        python, "-I", "-B", "-u", "-c", code, arena >= 0 ? "shared" : "socket",
        NULL};
    pid_t pid;
    error = posix_spawnp(&pid, python, &actions, &attr, argv, environ);
    if (!error)
      w->pid = pid;
  }
  posix_spawnattr_destroy(&attr);
free_actions:
  posix_spawn_file_actions_destroy(&actions);
done:
  if (arena >= 0)
    close(arena);
  close(child);
  return error;
}

int mtc_worker_io(Worker *w, uint8_t *data, size_t length, int writing) {
  if (w->error[0])
    return 0;
  if (w->fd < 0) {
    mtc_worker_fail(w, "session closed", 0);
    return 0;
  }
  while (length) {
    int64_t now = now_ms();
    if (now < 0 || now >= w->deadline) {
      mtc_worker_fail(w, "timed out", 0);
      return 0;
    }
    int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    ssize_t n = writing ? send(w->fd, data, length, flags)
                        : recv(w->fd, data, length, MSG_DONTWAIT);
    if (n > 0) {
      data += n;
      length -= (size_t)n;
      continue;
    }
    if (n < 0 && errno == EINTR)
      continue;
    if (n < 0 && (errno == EWOULDBLOCK || errno == EAGAIN)) {
      struct pollfd fds = {w->fd, writing ? POLLOUT : POLLIN, 0};
      int ready = poll(&fds, 1, (int)(w->deadline - now));
      if (ready >= 0 || errno == EINTR)
        continue;
    }
    mtc_worker_fail(w, n == 0 ? "exited before replying" : "I/O failed",
                    n < 0 ? errno : 0);
    return 0;
  }
  return 1;
}
#endif

MOONBIT_FFI_EXPORT void mtc_worker_close(void *value) {
#ifndef _WIN32
  stop(value, 1);
#else
  (void)value;
#endif
}

MOONBIT_FFI_EXPORT Worker *mtc_worker_open(moonbit_bytes_t python,
                                           moonbit_bytes_t code,
                                           int32_t timeout_ms) {
  Worker *w = moonbit_make_external_object(mtc_worker_close, sizeof(*w));
  memset(w, 0, sizeof(*w));
#ifdef _WIN32
  (void)python;
  (void)code;
  (void)timeout_ms;
  snprintf(w->error, sizeof w->error, "Python workers require a POSIX host");
#else
  w->fd = -1;
  w->pid = -1;
  w->timeout_ms = timeout_ms;
  if (timeout_ms <= 0 || Moonbit_array_length(python) < 2 ||
      Moonbit_array_length(code) < 2 ||
      python[Moonbit_array_length(python) - 1] ||
      code[Moonbit_array_length(code) - 1]) {
    mtc_worker_fail(w, "invalid arguments", 0);
    return w;
  }
  int error = launch(w, (char *)python, (char *)code);
  if (error)
    mtc_worker_fail(w, "could not start interpreter", error);
#endif
  return w;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_worker_error(Worker *w) {
  size_t n = strlen(w->error);
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)n);
  if (n)
    memcpy(result, w->error, n);
  return result;
}

// Reset once per request, so many small transfers cannot evade a deadline.
MOONBIT_FFI_EXPORT void mtc_worker_begin(Worker *w) {
#ifndef _WIN32
  w->deadline = now_ms() + w->timeout_ms;
  w->input_offset = 0;
  w->output_offset = 0;
#else
  (void)w;
#endif
}

MOONBIT_FFI_EXPORT int32_t mtc_worker_write(Worker *w, moonbit_bytes_t frame) {
#ifdef _WIN32
  (void)w;
  (void)frame;
  return 0;
#else
  uint32_t n = (uint32_t)Moonbit_array_length(frame);
  uint8_t header[4] = {(uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16),
                       (uint8_t)(n >> 24)};
  return mtc_worker_io(w, header, 4, 1) && mtc_worker_io(w, frame, n, 1);
#endif
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_worker_read(Worker *w,
                                                   int32_t expected) {
#ifdef _WIN32
  (void)w;
  (void)expected;
  return moonbit_make_bytes_raw(0);
#else
  uint8_t header[4];
  if (!mtc_worker_io(w, header, 4, 0))
    return moonbit_make_bytes_raw(0);
  uint32_t n = header[0] | (uint32_t)header[1] << 8 |
               (uint32_t)header[2] << 16 | (uint32_t)header[3] << 24;
  // An expected length of -1 denotes a control document. The MoonBit
  // caller derives the exact length of a data frame from a checked shape.
  if (expected == -1 ? n > 16u * 1024 * 1024
                     : expected < 0 || n != (uint32_t)expected) {
    mtc_worker_fail(w, "unexpected frame length", 0);
    return moonbit_make_bytes_raw(0);
  }
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)n);
  mtc_worker_io(w, result, n, 0);
  return result;
#endif
}
