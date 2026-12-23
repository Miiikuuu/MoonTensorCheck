// SPDX-License-Identifier: Apache-2.0
//
// Large tensor frames can use a per-session shared mapping. A flag in
// the length word tells the reader to consume the next aligned region.
// The socket still orders every transfer, including socket-only overflow.
#include "transport.h"
#include <limits.h>
#include <string.h>

MOONBIT_FFI_EXPORT int32_t mtc_worker_native_le(void) {
  const uint16_t one = 1;
  return *(const uint8_t *)&one == 1;
}

#ifndef _WIN32
#define SOCKET_CHUNK 16384u
#define MAP_THRESHOLD 32768u

static int send_size(Worker *w, uint32_t n) {
  uint8_t bytes[4] = {(uint8_t)n, (uint8_t)(n >> 8), (uint8_t)(n >> 16),
                      (uint8_t)(n >> 24)};
  return mtc_worker_io(w, bytes, sizeof bytes, 1);
}

static uint8_t *reserve(Worker *w, uint32_t n) {
  if (!w->arena || n < MAP_THRESHOLD || n > MTC_WINDOW - w->input_offset)
    return NULL;
  uint8_t *ptr = w->arena + w->input_offset;
  w->input_offset += (n + 63u) & ~63u;
  return ptr;
}

// A successful result with null source means an ordinary socket frame.
static int read_size(Worker *w, uint32_t n, const uint8_t **source) {
  uint8_t head[4];
  *source = NULL;
  if (!mtc_worker_io(w, head, 4, 0))
    return 0;
  uint32_t word = head[0] | (uint32_t)head[1] << 8 | (uint32_t)head[2] << 16 |
                  (uint32_t)head[3] << 24;
  if ((word & ~MTC_SHARED_FLAG) != n) {
    mtc_worker_fail(w, "unexpected tensor length", 0);
    return 0;
  }
  if (word & MTC_SHARED_FLAG) {
    if (!w->arena || n > MTC_WINDOW - w->output_offset) {
      mtc_worker_fail(w, "invalid shared tensor span", 0);
      return 0;
    }
    *source = w->arena + MTC_WINDOW + w->output_offset;
    w->output_offset += (n + 63u) & ~63u;
  }
  return 1;
}

#if defined(__GNUC__) && !defined(__clang__) && !defined(__TINYC__)
#pragma GCC optimize("O3")
#if defined(__x86_64__) && defined(__GLIBC__) && __GNUC__ >= 9
#define DISPATCH __attribute__((target_clones("avx", "default")))
#endif
#endif
#ifndef DISPATCH
#define DISPATCH
#endif

DISPATCH static void narrow(float *restrict out, const double *restrict src,
                            uint32_t n) {
  for (uint32_t i = 0; i < n; i++)
    out[i] = (float)src[i];
}
DISPATCH static void widen(double *restrict out, const float *restrict src,
                           uint32_t n) {
  for (uint32_t i = 0; i < n; i++)
    out[i] = src[i];
}

static int send_raw(Worker *w, uint8_t *data, uint32_t n) {
  uint8_t *dest = reserve(w, n);
  if (dest) {
    memcpy(dest, data, n);
    return send_size(w, n | MTC_SHARED_FLAG);
  }
  return send_size(w, n) && mtc_worker_io(w, data, n, 1);
}

static int receive_raw(Worker *w, uint8_t *dest, const uint8_t *source,
                       uint32_t n) {
  if (source) {
    memcpy(dest, source, n);
    return 1;
  }
  return mtc_worker_io(w, dest, n, 0);
}
#endif

MOONBIT_FFI_EXPORT int32_t mtc_worker_put_bytes(Worker *w,
                                                moonbit_bytes_t data) {
#ifndef _WIN32
  return send_raw(w, data, (uint32_t)Moonbit_array_length(data));
#else
  (void)w;
  (void)data;
  return 0;
#endif
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_worker_get_bytes(Worker *w, int32_t n) {
#ifndef _WIN32
  const uint8_t *source;
  if (n >= 0 && read_size(w, (uint32_t)n, &source)) {
    moonbit_bytes_t data = moonbit_make_bytes_raw(n);
    receive_raw(w, data, source, (uint32_t)n);
    return data;
  }
#else
  (void)w;
  (void)n;
#endif
  return moonbit_make_bytes_raw(0);
}

MOONBIT_FFI_EXPORT int32_t mtc_worker_put_floats(Worker *w, double *data,
                                                 int32_t wide) {
#ifndef _WIN32
  uint32_t count = (uint32_t)Moonbit_array_length(data);
  if (count > INT32_MAX / (wide ? 8u : 4u)) {
    mtc_worker_fail(w, "tensor too large", 0);
    return 0;
  }
  if (wide)
    return send_raw(w, (uint8_t *)data, count * 8u);
  uint32_t n = count * 4u;
  uint8_t *dest = reserve(w, n);
  if (dest) {
    narrow((float *)dest, data, count);
    return send_size(w, n | MTC_SHARED_FLAG);
  }
  if (!send_size(w, n))
    return 0;
  float buffer[SOCKET_CHUNK];
  for (uint32_t i = 0; i < count;) {
    uint32_t chunk = count - i < SOCKET_CHUNK ? count - i : SOCKET_CHUNK;
    narrow(buffer, data + i, chunk);
    if (!mtc_worker_io(w, (uint8_t *)buffer, chunk * 4u, 1))
      return 0;
    i += chunk;
  }
  return 1;
#else
  (void)w;
  (void)data;
  (void)wide;
  return 0;
#endif
}

MOONBIT_FFI_EXPORT double *mtc_worker_get_floats(Worker *w, int32_t elements,
                                                 int32_t wide) {
#ifndef _WIN32
  uint32_t count = (uint32_t)elements;
  const uint8_t *source;
  if (count > INT32_MAX / (wide ? 8u : 4u)
#if SIZE_MAX == UINT32_MAX
      || count > (SIZE_MAX - 32u) / sizeof(double)
#endif
  ) {
    mtc_worker_fail(w, "invalid tensor size", 0);
    return moonbit_make_double_array_raw(0);
  }
  if (read_size(w, count * (wide ? 8u : 4u), &source)) {
    double *out = moonbit_make_double_array_raw(elements);
    if (wide)
      receive_raw(w, (uint8_t *)out, source, count * 8u);
    else if (source)
      widen(out, (const float *)source, count);
    else {
      float buffer[SOCKET_CHUNK];
      for (uint32_t i = 0; i < count;) {
        uint32_t chunk = count - i < SOCKET_CHUNK ? count - i : SOCKET_CHUNK;
        if (!mtc_worker_io(w, (uint8_t *)buffer, chunk * 4u, 0))
          break;
        widen(out + i, buffer, chunk);
        i += chunk;
      }
    }
    return out;
  }
#else
  (void)w;
  (void)elements;
  (void)wide;
#endif
  return moonbit_make_double_array_raw(0);
}
