// SPDX-License-Identifier: Apache-2.0
// Only this small loader is compiled by a regular MoonBit build.
#include "mtc_trt.h"
#include <limits.h>
#include <moonbit.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
#include <dlfcn.h>
#endif

typedef struct {
  void *library;
  const MtcTrtApi *api;
  void *session;
  MtcTrtStatus status;
} MtcEngine;

MOONBIT_FFI_EXPORT void mtc_trt_close(void *raw) {
  MtcEngine *h = raw;
  if (h->session)
    h->api->destroy(h->session);
#ifndef _WIN32
  if (h->library)
    dlclose(h->library);
#endif
  memset(h, 0, sizeof(*h));
}

MOONBIT_FFI_EXPORT MtcEngine *mtc_trt_open(moonbit_bytes_t library,
                                           moonbit_bytes_t options,
                                           moonbit_bytes_t source,
                                           moonbit_bytes_t *calibration) {
  MtcEngine *h = moonbit_make_external_object(mtc_trt_close, sizeof(*h));
  memset(h, 0, sizeof(*h));
#ifdef _WIN32
  (void)library;
  (void)options;
  (void)source;
  (void)calibration;
  snprintf(h->status.message, sizeof(h->status.message),
           "the optional TensorRT module requires Linux");
#else
  int flags = RTLD_LOCAL | RTLD_NOW;
#ifdef RTLD_NODELETE
  // CUDA plugins have process-wide registries with callbacks into this module.
  flags |= RTLD_NODELETE;
#endif
  h->library = dlopen((const char *)library, flags);
  if (!h->library) {
    snprintf(h->status.message, sizeof(h->status.message),
             "cannot load TensorRT module (set MTC_TRT_BRIDGE): %s", dlerror());
    return h;
  }
  MtcTrtEntry entry = (MtcTrtEntry)dlsym(h->library, "mtc_trt_get_api");
  if (!entry || !(h->api = entry(MTC_TRT_ABI))) {
    snprintf(h->status.message, sizeof(h->status.message),
             "incompatible TensorRT module, rebuild for ABI %u", MTC_TRT_ABI);
    return h;
  }
  MtcTrtView model = {source, (size_t)Moonbit_array_length(source)};
  const size_t count = (size_t)Moonbit_array_length(calibration);
  MtcTrtView *buffers = count ? calloc(count, sizeof(*buffers)) : NULL;
  if (count && !buffers) {
    snprintf(h->status.message, sizeof(h->status.message),
             "could not allocate calibration views");
    return h;
  }
  for (size_t i = 0; i < count; ++i) {
    buffers[i].data = calibration[i];
    buffers[i].size = (size_t)Moonbit_array_length(calibration[i]);
  }
  MtcTrtViews samples = {buffers, count};
  h->session =
      h->api->create((const char *)options, model, samples, &h->status);
  free(buffers);
  if (!h->session && !*h->status.message) {
    snprintf(h->status.message, sizeof(h->status.message),
             "TensorRT session creation failed");
  }
#endif
  return h;
}

static int ready(MtcEngine *h) {
  if (h->session)
    return 1;
  if (!*h->status.message) {
    snprintf(h->status.message, sizeof(h->status.message),
             "TensorRT session is closed");
  }
  return 0;
}

MOONBIT_FFI_EXPORT void mtc_trt_bind(MtcEngine *h, int32_t i, int32_t *shape,
                                     moonbit_bytes_t data) {
  if (!ready(h))
    return;
  MtcTrtView view = {data, (size_t)Moonbit_array_length(data)};
  h->api->bind(h->session, i, shape, Moonbit_array_length(shape), view, 0,
               &h->status);
}

MOONBIT_FFI_EXPORT void mtc_trt_run(MtcEngine *h) {
  if (ready(h))
    h->api->execute(h->session, &h->status);
}

static moonbit_bytes_t copy_bytes(const void *data, int32_t length) {
  moonbit_bytes_t bytes = moonbit_make_bytes_raw(length);
  if (length)
    memcpy(bytes, data, (size_t)length);
  return bytes;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_trt_error(MtcEngine *h) {
  return copy_bytes(h->status.message, (int32_t)strlen(h->status.message));
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_trt_fetch(MtcEngine *h, int32_t item,
                                                 int32_t index) {
  if (!ready(h))
    return copy_bytes(NULL, 0);
  MtcTrtView view = h->api->get(h->session, item, index, &h->status);
  if (item == MTC_TRT_OUTPUT && view.size && !view.data &&
      view.size <= INT32_MAX) {
    moonbit_bytes_t out = moonbit_make_bytes_raw((int32_t)view.size);
    h->api->download(h->session, index, out, view.size, 0, &h->status);
    return out;
  }
  if (view.size > INT32_MAX || (view.size && !view.data)) {
    snprintf(h->status.message, sizeof(h->status.message),
             "invalid or oversized TensorRT buffer");
    return copy_bytes(NULL, 0);
  }
  return copy_bytes(view.data, (int32_t)view.size);
}

MOONBIT_FFI_EXPORT int32_t *mtc_trt_dims(MtcEngine *h, int32_t i) {
  if (!ready(h))
    return moonbit_make_int32_array_raw(0);
  MtcTrtView view = h->api->get(h->session, MTC_TRT_DIMS, i, &h->status);
  if (view.size % sizeof(int32_t) || view.size > 64 * sizeof(int32_t) ||
      (view.size && !view.data)) {
    snprintf(h->status.message, sizeof(h->status.message),
             "invalid TensorRT output dimensions");
    return moonbit_make_int32_array_raw(0);
  }
  int32_t *out =
      moonbit_make_int32_array_raw((int32_t)(view.size / sizeof(int32_t)));
  if (view.size)
    memcpy(out, view.data, view.size);
  return out;
}

// The base runner has already validated the tensor dtype. Write float32
// directly into the pinned input buffer and widen outputs in a single pass.
MOONBIT_FFI_EXPORT void mtc_trt_bind_f32(MtcEngine *h, int32_t i,
                                         int32_t *shape, double *data) {
  if (!ready(h))
    return;
  size_t n = (size_t)Moonbit_array_length(data);
  if (n > SIZE_MAX / sizeof(double)) {
    snprintf(h->status.message, sizeof(h->status.message), "input too large");
    return;
  }
  MtcTrtView view = {data, n * sizeof(double)};
  h->api->bind(h->session, i, shape, Moonbit_array_length(shape), view, 1,
               &h->status);
}

MOONBIT_FFI_EXPORT double *mtc_trt_output_f32(MtcEngine *h, int32_t i) {
  if (!ready(h))
    return moonbit_make_double_array_raw(0);
  MtcTrtView view = h->api->get(h->session, MTC_TRT_OUTPUT, i, &h->status);
  size_t n = view.size / sizeof(float);
  if (view.size % sizeof(float) || n > INT32_MAX ||
      n > SIZE_MAX / sizeof(double)) {
    snprintf(h->status.message, sizeof(h->status.message),
             "invalid TensorRT float32 output");
    return moonbit_make_double_array_raw(0);
  }
  double *out = moonbit_make_double_array_raw((int32_t)n);
  if (n && !view.data) {
    h->api->download(h->session, i, out, n * sizeof(double), 1, &h->status);
    return out;
  }
  const float *values = (const float *)view.data;
  for (size_t k = 0; k < n; ++k)
    out[k] = values[k];
  return out;
}
