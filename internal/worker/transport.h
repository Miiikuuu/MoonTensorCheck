// SPDX-License-Identifier: Apache-2.0
#ifndef MTC_WORKER_TRANSPORT_H
#define MTC_WORKER_TRANSPORT_H
#include <moonbit.h>
#include <stddef.h>
#include <stdint.h>
#ifndef _WIN32
#include <sys/types.h>
#endif

// Two independent windows in a sealed anonymous file. Pages are touched
// only for tensors large enough to benefit. Contexts share no paths.
#define MTC_WINDOW (16u * 1024u * 1024u)
#define MTC_SHARED_FLAG UINT32_C(0x80000000)

typedef struct Worker {
  char error[512];
#ifndef _WIN32
  int fd;
  pid_t pid;
  int timeout_ms;
  int64_t deadline;
  uint8_t *arena;
  size_t input_offset;
  size_t output_offset;
#endif
} Worker;

#ifndef _WIN32
void mtc_worker_fail(Worker *w, const char *what, int error);
int mtc_worker_io(Worker *w, uint8_t *data, size_t length, int writing);
#endif
#endif
