// SPDX-License-Identifier: Apache-2.0
// All MoonBit arguments are borrowed. An operation may outlive its stream
// and array. Keep the allocation, pinned staging and completion event until
// the operation has finished, including when a ticket is discarded.
#include "bindings.h"
#include <moonbit.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <dlfcn.h>
#endif

typedef struct {
  MtcCudaApi api;
  void *library;
  int refs;
  int device;
  int count;
  int runtime;
  int driver;
  int major;
  int minor;
} Runtime;

typedef struct {
  void *data;
  int size;
  int refs;
} Allocation;

typedef enum { DEVICE, ARRAY, STREAM, UPLOAD, DOWNLOAD, CLOSED } Kind;

// At most one page-locked buffer per direction on each stream. A pending
// operation owns exclusive use of its slot. Reusing both the allocation and
// the event makes small calls cheap without pinning all outstanding inputs.
typedef struct {
  void *data;
  MtcEvent event;
  int capacity;
  int busy;
} Slot;

typedef struct Handle {
  Runtime *rt;
  Kind kind;
  Allocation *allocation;
  MtcStream stream;
  Slot slots[2];
  int pinned_limit;
  struct Handle *origin;
  moonbit_bytes_t host;
  MtcEvent event;
  void *staging;
  int size;
  char error[512];
} Handle;

MOONBIT_FFI_EXPORT void mtc_cuda_release(void *raw);

static Handle *make_handle(Kind kind, Runtime *rt) {
  Handle *h = moonbit_make_external_object(mtc_cuda_release, sizeof(*h));
  memset(h, 0, sizeof(*h));
  h->kind = kind;
  h->rt = rt;
  if (rt)
    rt->refs++;
  return h;
}

static int fail(Handle *h, const char *reason) {
  if (!h->error[0])
    snprintf(h->error, sizeof(h->error), "%s", reason);
  return 0;
}

static int check(Handle *h, int status, const char *call) {
  if (!status)
    return 1;
  if (!h->error[0]) {
    const char *description = h->rt->api.GetErrorString(status);
    snprintf(h->error, sizeof(h->error), "CUDA %s: %s (error %d)", call,
             description ? description : "unknown failure", status);
  }
  return 0;
}

#define CALL(h, name, ...)                                                     \
  check((h), (h)->rt->api.name(__VA_ARGS__), "cuda" #name)

static int load_runtime(Handle *h, const char *path) {
#ifdef _WIN32
  (void)path;
  return fail(h, "the optional CUDA module requires a POSIX runtime");
#else
  Runtime *rt = h->rt;
  int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_NODELETE
  flags |= RTLD_NODELETE;
#endif
  if (*path) {
    rt->library = dlopen(path, flags);
  } else {
    const char *names[] = {"libcudart.so", "libcudart.so.13", "libcudart.so.12",
                           NULL};
    for (int i = 0; names[i] && !rt->library; ++i)
      rt->library = dlopen(names[i], flags);
  }
  if (!rt->library) {
    const char *detail = dlerror();
    snprintf(h->error, sizeof(h->error), "cannot load CUDA runtime: %s",
             detail ? detail : "set MTC_CUDA_RUNTIME to libcudart");
    return 0;
  }
#define BIND(name)                                                             \
  do {                                                                         \
    void *symbol = dlsym(rt->library, "cuda" #name);                           \
    if (!symbol)                                                               \
      return fail(h, "missing CUDA runtime symbol cuda" #name);                \
    _Static_assert(sizeof(rt->api.name) == sizeof(symbol), "pointer size");    \
    memcpy(&rt->api.name, &symbol, sizeof(symbol));                            \
  } while (0)
  BIND(GetErrorString);
  BIND(RuntimeGetVersion);
  BIND(DriverGetVersion);
  BIND(GetDeviceCount);
  BIND(DeviceGetAttribute);
  BIND(GetDevice);
  BIND(SetDevice);
  BIND(StreamCreate);
  BIND(StreamDestroy);
  BIND(StreamSynchronize);
  BIND(Malloc);
  BIND(Free);
  BIND(MallocHost);
  BIND(FreeHost);
  BIND(Memcpy);
  BIND(MemcpyAsync);
  BIND(EventCreateWithFlags);
  BIND(EventDestroy);
  BIND(EventRecord);
  BIND(EventSynchronize);
#undef BIND
  return 1;
#endif
}

MOONBIT_FFI_EXPORT Handle *mtc_cuda_open(moonbit_bytes_t library, int device) {
  Handle *h = make_handle(DEVICE, NULL);
  Runtime *rt = calloc(1, sizeof(*rt));
  if (!rt) {
    fail(h, "cannot allocate CUDA runtime");
    return h;
  }
  h->rt = rt;
  rt->refs = 1;
  rt->device = device;
  int len = Moonbit_array_length(library);
  if (!len || library[len - 1] || memchr(library, 0, (size_t)len - 1)) {
    fail(h, "invalid CUDA runtime path");
    return h;
  }
  if (!load_runtime(h, (const char *)library) ||
      !CALL(h, RuntimeGetVersion, &rt->runtime) ||
      !CALL(h, DriverGetVersion, &rt->driver) ||
      !CALL(h, GetDeviceCount, &rt->count))
    return h;
  if (device == -1)
    return h; // Version and visibility query without creating a context.
  if (device < 0 || device >= rt->count) {
    fail(h, "CUDA device is not visible");
    return h;
  }
  if (CALL(h, DeviceGetAttribute, &rt->major, MTC_CAPABILITY_MAJOR, device))
    CALL(h, DeviceGetAttribute, &rt->minor, MTC_CAPABILITY_MINOR, device);
  return h;
}

MOONBIT_FFI_EXPORT int mtc_cuda_query(Handle *h, int key) {
  Runtime *rt = h->rt;
  if (!rt)
    return -1;
  switch (key) {
  case 0:
    return rt->runtime;
  case 1:
    return rt->driver;
  case 2:
    return rt->count;
  case 3:
    return rt->major;
  case 4:
    return rt->minor;
  default:
    return -1;
  }
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_cuda_message(Handle *h) {
  int len = (int)strlen(h->error);
  moonbit_bytes_t data = moonbit_make_bytes(len, 0);
  if (len) {
    memcpy(data, h->error, (size_t)len);
    h->error[0] = 0;
  }
  return data;
}

// Borrow the selected device only for the duration of a CUDA operation.
// Closing the device handle does not invalidate a live child.
static int enter_device(Handle *h, int *previous) {
  *previous = -1;
  Runtime *rt = h->rt;
  if (!rt || rt->device < 0 || h->kind == CLOSED)
    return fail(h, "CUDA handle is closed");
  int current;
  if (!CALL(h, GetDevice, &current))
    return 0;
  if (current != rt->device) {
    if (!CALL(h, SetDevice, rt->device))
      return 0;
    *previous = current;
  }
  return 1;
}

static void restore_device(Handle *h, int previous) {
  if (previous >= 0)
    CALL(h, SetDevice, previous);
}

static int region(Handle *status, Handle *array, int offset, int size) {
  if (array->kind != ARRAY || !array->allocation)
    return fail(status, "CUDA array is closed");
  int total = array->allocation->size;
  if (offset < 0 || offset > total || size < 0 || size > total - offset)
    return fail(status, "transfer exceeds CUDA allocation");
  return 1;
}

static void clear_slot(Handle *h, Slot *slot) {
  if (slot->event)
    CALL(h, EventDestroy, slot->event);
  if (slot->data)
    CALL(h, FreeHost, slot->data);
  memset(slot, 0, sizeof(*slot));
}

static int stage_transfer(Handle *h, Handle *stream, moonbit_bytes_t data) {
  Slot *slot = &stream->slots[h->kind == DOWNLOAD];
  if (slot->busy || h->size > stream->pinned_limit) {
    // A pageable transfer can block on the host. Keep native MoonBit bytes
    // alive until the event completes, even if the caller drops the input.
    if (h->kind == UPLOAD) {
      moonbit_incref(data);
      h->host = data;
    } else {
      h->host = moonbit_make_bytes_raw(h->size);
    }
    h->staging = h->host;
    return CALL(h, EventCreateWithFlags, &h->event, MTC_EVENT_DISABLE_TIMING);
  }
  if (h->size > slot->capacity) {
    clear_slot(h, slot);
    if (h->error[0] || !CALL(h, MallocHost, &slot->data, (size_t)h->size))
      return 0;
    slot->capacity = h->size;
    if (!CALL(h, EventCreateWithFlags, &slot->event,
              MTC_EVENT_DISABLE_TIMING)) {
      clear_slot(h, slot);
      return 0;
    }
  }
  slot->busy = 1;
  moonbit_incref(stream);
  h->origin = stream;
  h->event = slot->event;
  h->staging = slot->data;
  if (h->kind == UPLOAD)
    memcpy(h->staging, data, (size_t)h->size);
  return 1;
}

static void drop_resources(Handle *h, int wait) {
  if (h->event && wait)
    CALL(h, EventSynchronize, h->event);
  if (h->origin) {
    // Explicit stream close can precede ticket collection. The retained
    // object keeps the slot metadata valid, not the native stream.
    Handle *owner = h->origin;
    Slot *slot = &owner->slots[h->kind == DOWNLOAD];
    slot->busy = 0;
    if (!owner->stream || h->error[0])
      clear_slot(h, slot);
    h->origin = NULL;
    moonbit_decref(owner);
  } else if (h->event) {
    CALL(h, EventDestroy, h->event);
  }
  h->event = NULL;
  if (h->host) {
    moonbit_decref(h->host);
    h->host = NULL;
  }
  h->staging = NULL;
  if (h->stream) {
    for (int i = 0; i < 2; i++)
      if (!h->slots[i].busy)
        clear_slot(h, &h->slots[i]);
    CALL(h, StreamDestroy, h->stream);
    h->stream = NULL;
  }
  if (h->allocation) {
    Allocation *a = h->allocation;
    h->allocation = NULL;
    if (--a->refs == 0) {
      if (a->data)
        CALL(h, Free, a->data);
      free(a);
    }
  }
}

MOONBIT_FFI_EXPORT void mtc_cuda_release(void *raw) {
  Handle *h = raw;
  Runtime *rt = h->rt;
  if (!rt)
    return;
  if (h->event || h->staging || h->stream || h->allocation) {
    int previous;
    enter_device(h, &previous);
    // Attempt cleanup even if CUDA has reported an earlier async error.
    drop_resources(h, 1);
    restore_device(h, previous);
  }
  h->kind = CLOSED;
  h->rt = NULL;
  if (--rt->refs == 0) {
#ifndef _WIN32
    if (rt->library)
      dlclose(rt->library);
#endif
    free(rt);
  }
}

MOONBIT_FFI_EXPORT Handle *mtc_cuda_allocate(Handle *parent, int size) {
  Handle *h = make_handle(ARRAY, parent->rt);
  if (size < 0) {
    fail(h, "negative device allocation");
    return h;
  }
  int previous;
  if (!enter_device(h, &previous))
    return h;
  Allocation *a = calloc(1, sizeof(*a));
  if (!a) {
    fail(h, "cannot allocate CUDA buffer metadata");
  } else {
    h->allocation = a;
    a->refs = 1;
    a->size = size;
    if (size)
      CALL(h, Malloc, &a->data, (size_t)size);
  }
  restore_device(h, previous);
  return h;
}

MOONBIT_FFI_EXPORT uint64_t mtc_cuda_pinned(Handle *h) {
  return (uint64_t)h->slots[0].capacity + (uint64_t)h->slots[1].capacity;
}

MOONBIT_FFI_EXPORT Handle *mtc_cuda_stream(Handle *parent, int pinned_limit) {
  Handle *h = make_handle(STREAM, parent->rt);
  if (pinned_limit < 0) {
    fail(h, "negative CUDA pinned limit");
    return h;
  }
  h->pinned_limit = pinned_limit;
  int previous;
  if (enter_device(h, &previous)) {
    CALL(h, StreamCreate, &h->stream);
    restore_device(h, previous);
  }
  return h;
}

MOONBIT_FFI_EXPORT void mtc_cuda_sync(Handle *h) {
  int previous;
  if (h->kind != STREAM || !h->stream)
    fail(h, "CUDA stream is closed");
  else if (enter_device(h, &previous)) {
    CALL(h, StreamSynchronize, h->stream);
    restore_device(h, previous);
  }
}

MOONBIT_FFI_EXPORT uint64_t mtc_cuda_pointer(Handle *h) {
  if (h->kind == STREAM && h->stream)
    return (uint64_t)(uintptr_t)h->stream;
  if (h->kind == ARRAY && h->allocation)
    return (uint64_t)(uintptr_t)h->allocation->data;
  fail(h, "CUDA handle is closed");
  return 0;
}

MOONBIT_FFI_EXPORT void mtc_cuda_upload(Handle *h, moonbit_bytes_t data) {
  int size = Moonbit_array_length(data);
  int previous;
  if (region(h, h, 0, size) && size && enter_device(h, &previous)) {
    CALL(h, Memcpy, h->allocation->data, data, (size_t)size, MTC_TO_DEVICE);
    restore_device(h, previous);
  }
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_cuda_download(Handle *h, int offset,
                                                     int size) {
  int previous;
  if (!region(h, h, offset, size) || !size || !enter_device(h, &previous))
    return moonbit_make_bytes_raw(0);
  moonbit_bytes_t bytes = moonbit_make_bytes_raw(size);
  const unsigned char *src = h->allocation->data;
  if (!CALL(h, Memcpy, bytes, src + offset, (size_t)size, MTC_TO_HOST))
    memset(bytes, 0, (size_t)size);
  restore_device(h, previous);
  return bytes;
}

// Use a retained host buffer or a bounded stream slot. Stream ordering
// and the event protect transfer memory if either parent is closed.
MOONBIT_FFI_EXPORT Handle *mtc_cuda_enqueue(Handle *stream, Handle *array,
                                            int offset, int size,
                                            moonbit_bytes_t data, int upload) {
  Handle *h = make_handle(upload ? UPLOAD : DOWNLOAD, stream->rt);
  if (stream->kind != STREAM || !stream->stream) {
    fail(h, "CUDA stream is closed");
    return h;
  }
  if (!region(h, array, offset, size))
    return h;
  if (array->rt != h->rt) {
    fail(h, "CUDA array and stream must come from the same device handle");
    return h;
  }
  if (upload && (int)Moonbit_array_length(data) != size) {
    fail(h, "invalid CUDA upload length");
    return h;
  }
  h->size = size;
  if (!size)
    return h;
  int previous;
  if (!enter_device(h, &previous))
    return h;
  h->allocation = array->allocation;
  ++h->allocation->refs;
  if (stage_transfer(h, stream, data)) {
    unsigned char *device = (unsigned char *)h->allocation->data + offset;
    void *dst = upload ? (void *)device : h->staging;
    void *src = upload ? h->staging : (void *)device;
    if (CALL(h, MemcpyAsync, dst, src, (size_t)size,
             upload ? MTC_TO_DEVICE : MTC_TO_HOST, stream->stream) &&
        !CALL(h, EventRecord, h->event, stream->stream)) {
      // The operation was submitted but has no completion event.
      CALL(h, StreamSynchronize, stream->stream);
    }
  }
  if (h->error[0])
    drop_resources(h, 0);
  restore_device(h, previous);
  return h;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_cuda_finish(Handle *h, int download) {
  if (h->kind != (download ? DOWNLOAD : UPLOAD) || !h->rt) {
    fail(h, "CUDA transfer is closed");
    return moonbit_make_bytes_raw(0);
  }
  moonbit_bytes_t out = NULL;
  int previous;
  if (h->size && enter_device(h, &previous)) {
    if (h->event && CALL(h, EventSynchronize, h->event) && download) {
      if (h->host) {
        out = h->host;
        h->host = NULL;
      } else {
        out = moonbit_make_bytes_raw(h->size);
        memcpy(out, h->staging, (size_t)h->size);
      }
    }
    drop_resources(h, 0);
    restore_device(h, previous);
  }
  mtc_cuda_release(h);
  return out ? out : moonbit_make_bytes_raw(0);
}
