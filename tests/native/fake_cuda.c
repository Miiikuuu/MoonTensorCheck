// SPDX-License-Identifier: Apache-2.0
// Deterministic CPU double for the small CUDA Runtime ABI used by cuda/.
// Delay each copy until the matching event or stream is synchronized so
// ASan can catch staging or allocation lifetimes that end too early.
#include "../../cuda/bindings.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static int selected, allocations, pending;
static const char *failure;

int mtc_mock_allocations(void) { return allocations; }
int mtc_mock_pending(void) { return pending; }
int mtc_mock_device(void) { return selected; }
void mtc_mock_fail(const char *name) {
  assert(!failure);
  failure = name;
}

static int fault(const char *name) {
  if (!failure || strcmp(failure, name))
    return 0;
  failure = NULL;
  return 17;
}

static void *reserve(size_t bytes) {
  void *p = calloc(1, bytes);
  assert(bytes > 0 && p);
  allocations++;
  return p;
}

static void release(void *p) {
  assert(p && allocations > 0);
  allocations--;
  free(p);
}

struct Copy {
  void *to;
  const void *from;
  size_t bytes;
  struct Copy *next;
};

struct CUstream_st {
  int device, refs, submitted, done;
  struct Copy *first, *last;
};

struct CUevent_st {
  MtcStream stream;
  int position;
};

static void drain(MtcStream stream, int limit) {
  assert(stream && stream->device == selected);
  while (stream->done < limit) {
    struct Copy *op = stream->first;
    assert(op);
    memcpy(op->to, op->from, op->bytes);
    stream->first = op->next;
    if (!stream->first)
      stream->last = NULL;
    release(op);
    pending--;
    stream->done++;
  }
}

static void drop_stream(MtcStream stream) {
  assert(stream && stream->device == selected);
  if (--stream->refs == 0) {
    assert(!stream->first && stream->done == stream->submitted);
    release(stream);
  }
}

const char *cudaGetErrorString(int code) {
  assert(code == 17);
  return "injected CUDA error";
}

int cudaRuntimeGetVersion(int *out) {
  *out = 12040;
  return 0;
}
int cudaDriverGetVersion(int *out) {
  *out = 13000;
  return 0;
}
int cudaGetDeviceCount(int *out) {
  *out = 2;
  return 0;
}
int cudaDeviceGetAttribute(int *out, int key, int device) {
  assert(device == 0 || device == 1);
  assert(key == MTC_CAPABILITY_MAJOR || key == MTC_CAPABILITY_MINOR);
  *out = key == MTC_CAPABILITY_MAJOR ? 8 : 9;
  return 0;
}

int cudaGetDevice(int *out) {
  *out = selected;
  return fault(__func__);
}
int cudaSetDevice(int device) {
  if (fault(__func__))
    return 17;
  assert(device == 0 || device == 1);
  selected = device;
  return 0;
}

int cudaStreamCreate(MtcStream *out) {
  if (fault(__func__))
    return 17;
  MtcStream stream = reserve(sizeof(*stream));
  stream->refs = 1;
  stream->device = selected;
  *out = stream;
  return 0;
}

int cudaStreamDestroy(MtcStream stream) {
  drop_stream(stream);
  return 0;
}
int cudaStreamSynchronize(MtcStream stream) {
  drain(stream, stream->submitted);
  return fault(__func__);
}

int cudaMalloc(void **out, size_t bytes) {
  if (fault(__func__))
    return 17;
  *out = reserve(bytes);
  return 0;
}
int cudaFree(void *data) {
  release(data);
  return 0;
}
int cudaMallocHost(void **out, size_t bytes) {
  if (fault(__func__))
    return 17;
  *out = reserve(bytes);
  return 0;
}
int cudaFreeHost(void *data) {
  release(data);
  return 0;
}

int cudaMemcpy(void *dst, const void *src, size_t size, int kind) {
  assert(kind == MTC_TO_DEVICE || kind == MTC_TO_HOST);
  if (fault(__func__))
    return 17;
  memcpy(dst, src, size);
  return 0;
}

int cudaMemcpyAsync(void *dst, const void *src, size_t size, int kind,
                    MtcStream stream) {
  assert(kind == MTC_TO_DEVICE || kind == MTC_TO_HOST);
  assert(stream && stream->device == selected);
  if (fault(__func__))
    return 17;
  struct Copy *op = reserve(sizeof(*op));
  op->from = src;
  op->to = dst;
  op->bytes = size;
  if (stream->last)
    stream->last->next = op;
  else
    stream->first = op;
  stream->last = op;
  stream->submitted++;
  pending++;
  return 0;
}

int cudaEventCreateWithFlags(MtcEvent *out, unsigned flags) {
  assert(flags == MTC_EVENT_DISABLE_TIMING);
  if (fault(__func__))
    return 17;
  *out = reserve(sizeof(**out));
  return 0;
}

int cudaEventDestroy(MtcEvent event) {
  if (event->stream)
    drop_stream(event->stream);
  release(event);
  return 0;
}

int cudaEventRecord(MtcEvent event, MtcStream stream) {
  assert(stream && stream->device == selected);
  if (fault(__func__))
    return 17;
  if (event->stream) {
    assert(event->stream->done >= event->position);
    drop_stream(event->stream);
  }
  event->stream = stream;
  event->position = stream->submitted;
  stream->refs++;
  return 0;
}

int cudaEventSynchronize(MtcEvent event) {
  assert(event->stream);
  drain(event->stream, event->position);
  return fault(__func__);
}
