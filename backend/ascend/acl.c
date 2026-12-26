// SPDX-License-Identifier: Apache-2.0
//
// Synchronous AscendCL calls. The MoonBit loader validates all port
// contracts before the first device buffer allocation.
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "loader.h"
#include <moonbit.h>
#include <time.h>

typedef struct {
  size_t size, element_size, rank;
  int batched;
  void *device;
  aclDataBuffer *buffer;
} Port;

typedef struct {
  int32_t count;
  Port *ports;
  aclmdlDataset *dataset;
} Ports;

typedef struct {
  MtcAclStatus status;
  int acquired;
  int32_t devices;
  aclrtContext context;
  uint32_t model;
  int loaded;
  aclmdlDesc *desc;
  Ports inputs, outputs;
  int32_t control, max_batch;
  aclmdlBatch batches;
  aclmdlIODims *current;
  double seconds;
} Session;

static int fail(Session *s, const char *message) {
  if (!s->status.message[0])
    snprintf(s->status.message, sizeof(s->status.message), "AscendCL %s",
             message);
  return 0;
}

#define CALL(s, name, ...) acl_ok(&(s)->status, api.name(__VA_ARGS__), #name)

static int enter(Session *s, aclrtContext *previous) {
  *previous = NULL;
  aclError code = api.aclrtGetCurrentContext(previous);
  if (code == ACL_ERROR_RT_CONTEXT_NULL) {
    // The first activation on a host thread normally has no context.
    *previous = NULL;
    (void)api.aclGetRecentErrMsg();
  } else if (!acl_ok(&s->status, code, "aclrtGetCurrentContext")) {
    return 0;
  }
  return !s->context || s->context == *previous ||
         CALL(s, aclrtSetCurrentContext, s->context);
}

static void leave(Session *s, aclrtContext previous) {
  // CANN does not accept a null context in aclrtSetCurrentContext.
  if (previous && previous != s->context)
    CALL(s, aclrtSetCurrentContext, previous);
}

static void release_ports(Ports *p, int active) {
  if (p->ports) {
    for (int32_t i = 0; i < p->count; ++i) {
      if (p->ports[i].buffer)
        api.aclDestroyDataBuffer(p->ports[i].buffer);
      if (active && p->ports[i].device)
        api.aclrtFree(p->ports[i].device);
    }
    free(p->ports);
  }
  if (p->dataset)
    api.aclmdlDestroyDataset(p->dataset);
}

static void destroy_model(Session *s) {
  if (!s->context)
    return;
  aclrtContext previous = NULL;
  int active = enter(s, &previous);
  // Host descriptors always need releasing. If selecting our context
  // failed, avoid issuing memory or model operations on another context.
  release_ports(&s->outputs, active);
  release_ports(&s->inputs, active);
  if (active && s->loaded)
    api.aclmdlUnload(s->model);
  free(s->current);
  if (s->desc)
    api.aclmdlDestroyDesc(s->desc);
  api.aclrtDestroyContext(s->context);
  if (active)
    leave(s, previous);
}

MOONBIT_FFI_EXPORT void mtc_acl_close(void *raw) {
  Session *s = raw;
  if (s->acquired) {
    destroy_model(s);
    release_runtime();
    memset(s, 0, sizeof(*s));
  }
}

static int reserve_ports(Session *s, Ports *p, size_t count) {
  if (count > INT32_MAX || count > SIZE_MAX / sizeof(Port))
    return fail(s, "model has too many tensors");
  p->count = (int32_t)count;
  if (count && !(p->ports = calloc(count, sizeof(Port))))
    return fail(s, "cannot allocate tensor metadata");
  return 1;
}

// ATC adds an internal input for dynamic models. Only expose user tensors.
// Reject dynamic image sizes and arbitrary shape ranges here, since their
// control tensor has the same name but a different contract.
static void discover_batches(Session *s) {
  for (int32_t i = 0; i < s->inputs.count; ++i) {
    const char *name = api.aclmdlGetInputNameByIndex(s->desc, i);
    if (!name || strcmp(name, "ascend_mbatch_shape_data"))
      continue;
    if (s->control >= 0 ||
        !CALL(s, aclmdlGetDynamicBatch, s->desc, &s->batches) ||
        !s->batches.batchCount || s->batches.batchCount > 128) {
      fail(s, "unsupported dynamic OM control input");
      return;
    }
    for (size_t j = 0; j < s->batches.batchCount; ++j) {
      uint64_t b = s->batches.batch[j];
      if (!b || b > INT32_MAX) {
        fail(s, "invalid OM batch size");
        return;
      }
      if (b > (uint64_t)s->max_batch)
        s->max_batch = (int32_t)b;
    }
    size_t bytes = api.aclmdlGetInputSizeByIndex(s->desc, i);
    if (!bytes || bytes > INT32_MAX) {
      fail(s, "invalid OM batch control size");
      return;
    }
    s->control = i;
    s->inputs.ports[i].size = bytes;
    s->current = calloc((size_t)s->outputs.count, sizeof(*s->current));
    if (!s->current) {
      fail(s, "cannot allocate dynamic output metadata");
      return;
    }
  }
}

static void load_model(Session *s, const char *path, int32_t device) {
  if (!CALL(s, aclrtCreateContext, &s->context, device))
    return;
  if (!CALL(s, aclmdlLoadFromFile, path, &s->model))
    return;
  s->loaded = 1;
  s->desc = api.aclmdlCreateDesc();
  if (!s->desc) {
    fail(s, "aclmdlCreateDesc failed");
    return;
  }
  if (!CALL(s, aclmdlGetDesc, s->desc, s->model) ||
      !reserve_ports(s, &s->inputs, api.aclmdlGetNumInputs(s->desc)) ||
      !reserve_ports(s, &s->outputs, api.aclmdlGetNumOutputs(s->desc)))
    return;
  if (!s->outputs.count)
    fail(s, "model has no outputs");
  else
    discover_batches(s);
}

MOONBIT_FFI_EXPORT Session *mtc_acl_open(moonbit_bytes_t library,
                                         moonbit_bytes_t path, int32_t device) {
  Session *s = moonbit_make_external_object(mtc_acl_close, sizeof(*s));
  memset(s, 0, sizeof(*s));
  s->control = -1;
  if (!acquire_runtime(&s->status, (const char *)library))
    return s;
  s->acquired = 1;
  uint32_t count = 0;
  aclrtRunMode mode;
  if (!CALL(s, aclrtGetDeviceCount, &count) || !CALL(s, aclrtGetRunMode, &mode))
    return s;
  if (mode != ACL_HOST) {
    fail(s, "only host-mode execution is supported");
    return s;
  }
  if (count > INT32_MAX || !count) {
    fail(s, "no usable NPU devices");
    return s;
  }
  s->devices = (int32_t)count;
  if (!path[0])
    return s; // Runtime probe. Does not create a device context.
  if (device < 0 || device >= s->devices) {
    snprintf(s->status.message, sizeof(s->status.message),
             "AscendCL logical device %d is unavailable (%d visible)", device,
             s->devices);
    return s;
  }
  aclrtContext previous;
  if (enter(s, &previous)) {
    load_model(s, (const char *)path, device);
    leave(s, previous);
  }
  return s;
}

static moonbit_bytes_t text(const char *src) {
  size_t size = src ? strlen(src) : 0;
  if (size > INT32_MAX)
    size = 0;
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)size);
  if (size)
    memcpy(result, src, size);
  return result;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_acl_error(Session *s) {
  return text(s->status.message);
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_acl_soc(Session *s) {
  const char *name = api.aclrtGetSocName();
  if (!name || !*name)
    fail(s, "aclrtGetSocName failed");
  return text(name);
}

MOONBIT_FFI_EXPORT int32_t mtc_acl_count(Session *s, int32_t kind) {
  return kind == 0   ? s->inputs.count - (s->control >= 0)
         : kind == 1 ? s->outputs.count
                     : s->devices;
}

MOONBIT_FFI_EXPORT int32_t *mtc_acl_batches(Session *s) {
  int32_t count = (int32_t)s->batches.batchCount;
  int32_t *sizes = moonbit_make_int32_array_raw(count);
  for (int32_t i = 0; i < count; ++i)
    sizes[i] = (int32_t)s->batches.batch[i];
  return sizes;
}

static int32_t port_index(Session *s, int32_t output, int32_t index) {
  if (!output && s->control >= 0 && index >= s->control && index < INT32_MAX)
    return index + 1;
  return index;
}

static Port *port(Session *s, int32_t output, int32_t index) {
  Ports *p = output ? &s->outputs : &s->inputs;
  if (!s->desc || index < 0 || index >= p->count) {
    fail(s, "invalid model tensor index");
    return NULL;
  }
  return &p->ports[index];
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_acl_name(Session *s, int32_t output,
                                                int32_t index) {
  index = port_index(s, output, index);
  if (!port(s, output, index))
    return text(NULL);
  const char *name = output ? api.aclmdlGetOutputNameByIndex(s->desc, index)
                            : api.aclmdlGetInputNameByIndex(s->desc, index);
  if (!name || !*name)
    fail(s, "unnamed model tensor");
  return text(name);
}

// [element type, layout, byte length, dimension 0, ...]
MOONBIT_FFI_EXPORT int32_t *mtc_acl_spec(Session *s, int32_t output,
                                         int32_t index) {
  index = port_index(s, output, index);
  Port *p = port(s, output, index);
  aclmdlIODims dims = {0};
  if (!p || !(output ? CALL(s, aclmdlGetOutputDims, s->desc, index, &dims)
                     : CALL(s, aclmdlGetInputDimsV2, s->desc, index, &dims)))
    return moonbit_make_int32_array_raw(0);
  if (dims.dimCount > sizeof(dims.dims) / sizeof(dims.dims[0])) {
    fail(s, "invalid model tensor rank");
    return moonbit_make_int32_array_raw(0);
  }
  p->size = output ? api.aclmdlGetOutputSizeByIndex(s->desc, index)
                   : api.aclmdlGetInputSizeByIndex(s->desc, index);
  if (p->size > INT32_MAX) {
    fail(s, "model tensor exceeds the MoonBit byte array limit");
    return moonbit_make_int32_array_raw(0);
  }
  int32_t *data = moonbit_make_int32_array_raw(3 + (int32_t)dims.dimCount);
  data[0] = output ? api.aclmdlGetOutputDataType(s->desc, index)
                   : api.aclmdlGetInputDataType(s->desc, index);
  data[1] = output ? api.aclmdlGetOutputFormat(s->desc, index)
                   : api.aclmdlGetInputFormat(s->desc, index);
  data[2] = (int32_t)p->size;
  p->rank = dims.dimCount;
  p->batched = !output && dims.dimCount && dims.dims[0] == -1;
  p->element_size = p->size;
  for (size_t i = 0; i < dims.dimCount; ++i) {
    int64_t dim = dims.dims[i];
    data[i + 3] = dim >= -1 && dim <= INT32_MAX ? (int32_t)dim : -2;
    if (output && s->current) {
      if (dim <= 0 || dim > INT32_MAX || p->element_size % (size_t)dim) {
        fail(s, "invalid maximum OM output dimensions");
        break;
      }
      p->element_size /= (size_t)dim;
    }
  }
  return data;
}

static int allocate_ports(Session *s, Ports *p) {
  if (p->dataset)
    return 1;
  p->dataset = api.aclmdlCreateDataset();
  if (!p->dataset)
    return fail(s, "aclmdlCreateDataset failed");
  for (int32_t i = 0; i < p->count; ++i) {
    Port *port = &p->ports[i];
    if (!port->size)
      return fail(s, "unvalidated model tensor");
    if (!CALL(s, aclrtMalloc, &port->device, port->size,
              ACL_MEM_MALLOC_NORMAL_ONLY))
      return 0;
    port->buffer = api.aclCreateDataBuffer(port->device, port->size);
    if (!port->buffer)
      return fail(s, "aclCreateDataBuffer failed");
    if (!CALL(s, aclmdlAddDatasetBuffer, p->dataset, port->buffer))
      return 0;
  }
  return 1;
}

static double timestamp(void) {
  struct timespec ts;
#ifdef __linux__
  clock_gettime(CLOCK_MONOTONIC, &ts);
#else
  timespec_get(&ts, TIME_UTC);
#endif
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int execute(Session *s, moonbit_bytes_t *feed, int32_t batch) {
  if (Moonbit_array_length(feed) != mtc_acl_count(s, 0))
    return fail(s, "wrong number of input buffers");
  if (s->control >= 0 && (batch <= 0 || batch > s->max_batch))
    return fail(s, "invalid batch for OM model");
  if (!allocate_ports(s, &s->inputs) || !allocate_ports(s, &s->outputs))
    return 0;
  for (int32_t i = 0; i < Moonbit_array_length(feed); ++i) {
    Port *p = &s->inputs.ports[port_index(s, 0, i)];
    size_t size = p->size;
    if (p->batched) {
      if (!s->max_batch || size % s->max_batch)
        return fail(s, "invalid batched input size");
      size = size / s->max_batch * batch;
    }
    if ((size_t)Moonbit_array_length(feed[i]) != size)
      return fail(s, "incorrect input buffer size");
    if (!CALL(s, aclrtMemcpy, p->device, p->size, feed[i], size,
              ACL_MEMCPY_HOST_TO_DEVICE))
      return 0;
  }
  if (s->control >= 0 && !CALL(s, aclmdlSetDynamicBatchSize, s->model,
                               s->inputs.dataset, s->control, batch))
    return 0;
  double start = timestamp();
  int ok =
      CALL(s, aclmdlExecute, s->model, s->inputs.dataset, s->outputs.dataset);
  s->seconds = timestamp() - start;
  return ok;
}

// The model descriptor reports capacities. Query the executed shape for
// every output, including after a large batch is followed by a smaller one.
static size_t result_size(Session *s, int32_t index) {
  Port *p = &s->outputs.ports[index];
  if (!s->current)
    return p->size;
  aclmdlIODims *d = &s->current[index];
  if (!CALL(s, aclmdlGetCurOutputDims, s->desc, index, d))
    return 0;
  if (d->dimCount != p->rank || !p->element_size)
    return fail(s, "unexpected dynamic OM output rank");
  size_t n = p->element_size;
  for (size_t i = 0; i < d->dimCount; ++i) {
    int64_t dim = d->dims[i];
    if (dim <= 0 || dim > (int64_t)(p->size / n))
      return fail(s, "invalid dynamic OM output size");
    n *= (size_t)dim;
  }
  return n;
}

MOONBIT_FFI_EXPORT int32_t *mtc_acl_shape(Session *s, int32_t index) {
  if (!s->current || s->status.message[0] || !port(s, 1, index))
    return moonbit_make_int32_array_raw(0);
  aclmdlIODims *d = &s->current[index];
  int32_t *shape = moonbit_make_int32_array_raw((int32_t)d->dimCount);
  for (size_t i = 0; i < d->dimCount; ++i)
    shape[i] = (int32_t)d->dims[i];
  return shape;
}

MOONBIT_FFI_EXPORT void **mtc_acl_infer(Session *s, moonbit_bytes_t *feed,
                                        int32_t batch) {
  if (!s->loaded || s->status.message[0]) {
    fail(s, "inactive session");
    return moonbit_make_ref_array_raw(0);
  }
  aclrtContext previous;
  if (!enter(s, &previous))
    return moonbit_make_ref_array_raw(0);
  int32_t count = execute(s, feed, batch) ? s->outputs.count : 0;
  void **result = moonbit_make_ref_array_raw(count);
  for (int32_t i = 0; i < count; ++i) {
    Port *p = &s->outputs.ports[i];
    // Initialize every MoonBit reference, including after a failed transfer.
    if (s->status.message[0]) {
      result[i] = moonbit_make_bytes_raw(0);
      continue;
    }
    size_t size = result_size(s, i);
    result[i] = moonbit_make_bytes_raw((int32_t)size);
    if (size)
      CALL(s, aclrtMemcpy, result[i], size, p->device, size,
           ACL_MEMCPY_DEVICE_TO_HOST);
  }
  leave(s, previous);
  return result;
}

MOONBIT_FFI_EXPORT double mtc_acl_seconds(Session *s) { return s->seconds; }
