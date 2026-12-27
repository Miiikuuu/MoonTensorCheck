// SPDX-License-Identifier: Apache-2.0
// CPU test double for static and dynamic batches. Emulate the example
// graph Relu(x) + 0.125 and its row sums. No CANN headers or NPU needed.
#include "../../backend/ascend/acl_api.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

#define DECLARE(result, name, args) result name args;
MTC_ACL_FUNCTIONS(DECLARE)
#undef DECLARE

struct aclmdlDesc {
  int ready;
};
struct aclDataBuffer {
  void *data;
  size_t bytes;
};
struct aclmdlDataset {
  aclDataBuffer *buffers[2];
  size_t size;
};

static int active, live, models, allocations;
typedef struct {
  int loaded;
  int32_t logical_device;
  void *device[4];
} FakeContext;
static aclrtContext current;
static const char *fault;
static int skip;
static int matches(const char *mode) {
  const char *value = getenv("MTC_FAKE_ACL_CASE");
  return value && !strcmp(value, mode);
}

static int batched(void) { return matches("batch") || matches("bad-output"); }
static int last_batch;
int fake_acl_live(void) { return live + models; }
int fake_acl_active(void) { return active; }
int fake_acl_allocations(void) { return allocations; }
void fake_acl_fail(const char *operation, int after) {
  assert(!fault);
  fault = operation;
  skip = after;
}
static int failed(const char *operation) {
  if (!fault || strcmp(operation, fault) || skip-- > 0)
    return 0;
  fault = NULL;
  return 1;
}
static void *reserve(size_t n) {
  void *p = calloc(1, n);
  assert(p && n > 0);
  ++live;
  return p;
}
static void release(void *p) {
  assert(p && live > 0);
  free(p);
  --live;
}
aclError aclInit(const char *path) {
  assert(!path);
  if (failed("init"))
    return 42;
  if (active)
    return ACL_ERROR_REPEAT_INITIALIZE;
  active = 1;
  return 0;
}
aclError aclFinalize(void) {
  assert(active && !fake_acl_live() && !current);
  active = 0;
  return 0;
}
const char *aclGetRecentErrMsg(void) { return "simulated device error"; }
const char *aclrtGetSocName(void) { return "TestNPU"; }
aclError aclrtGetDeviceCount(uint32_t *count) {
  *count = matches("no-device") ? 0 : 2;
  return 0;
}
aclError aclrtGetRunMode(aclrtRunMode *mode) {
  *mode = matches("device-mode") ? ACL_DEVICE : ACL_HOST;
  return 0;
}
aclError aclrtCreateContext(aclrtContext *context, int32_t device) {
  assert(active && device >= 0 && device < 2);
  if (failed("context"))
    return 42;
  *context = current = reserve(sizeof(FakeContext));
  ((FakeContext *)current)->logical_device = device;
  return 0;
}
aclError aclrtGetCurrentContext(aclrtContext *context) {
  if (failed("query"))
    return 42;
  *context = current;
  return current ? 0 : ACL_ERROR_RT_CONTEXT_NULL;
}
aclError aclrtSetCurrentContext(aclrtContext context) {
  assert(context);
  current = context;
  return 0;
}
aclError aclrtDestroyContext(aclrtContext context) {
  assert(context && context == current);
  // Simulate device resources reclaimed by destroying a context that
  // could not be selected during close. Host descriptors remain separate.
  FakeContext *owner = context;
  for (int i = 0; i < 4; ++i)
    if (owner->device[i]) {
      assert(matches("lost"));
      release(owner->device[i]);
    }
  if (owner->loaded) {
    assert(matches("lost"));
    --models;
  }
  release(context);
  current = NULL;
  return 0;
}
aclError aclrtMalloc(void **ptr, size_t n, aclrtMemMallocPolicy policy) {
  assert(current && policy == ACL_MEM_MALLOC_NORMAL_ONLY);
  if (failed("malloc"))
    return 42;
  FakeContext *owner = current;
  for (int i = 0; i < 4; ++i)
    if (!owner->device[i]) {
      *ptr = owner->device[i] = reserve(n);
      ++allocations;
      return 0;
    }
  abort();
}
aclError aclrtFree(void *ptr) {
  assert(current);
  FakeContext *owner = current;
  for (int i = 0; i < 4; ++i)
    if (owner->device[i] == ptr) {
      owner->device[i] = NULL;
      release(ptr);
      return 0;
    }
  abort();
}
aclError aclrtMemcpy(void *dst, size_t limit, const void *src, size_t n,
                     aclrtMemcpyKind kind) {
  assert(current && n <= limit);
  assert(kind == ACL_MEMCPY_HOST_TO_DEVICE ||
         kind == ACL_MEMCPY_DEVICE_TO_HOST);
  if (failed(kind == ACL_MEMCPY_HOST_TO_DEVICE ? "upload" : "download"))
    return 42;
  memcpy(dst, src, n);
  return 0;
}
aclDataBuffer *aclCreateDataBuffer(void *data, size_t bytes) {
  if (failed("buffer"))
    return NULL;
  aclDataBuffer *buffer = reserve(sizeof(*buffer));
  buffer->data = data;
  buffer->bytes = bytes;
  return buffer;
}
aclError aclDestroyDataBuffer(const aclDataBuffer *buffer) {
  release((void *)buffer);
  return 0;
}
aclError aclmdlLoadFromFile(const char *file, uint32_t *id) {
  assert(active && current && *file);
  if (matches("binding")) {
    const char *base = strrchr(file, '/');
    const char *expected =
        ((FakeContext *)current)->logical_device ? "slot1.om" : "slot0.om";
    if (strcmp(base ? base + 1 : file, expected))
      return 42;
  }
  if (failed("load") || matches("load"))
    return 42;
  ++models;
  ((FakeContext *)current)->loaded = 1;
  *id = 17;
  return 0;
}
aclError aclmdlUnload(uint32_t id) {
  assert(current && id == 17 && models > 0);
  assert(((FakeContext *)current)->loaded);
  ((FakeContext *)current)->loaded = 0;
  --models;
  return 0;
}
aclmdlDesc *aclmdlCreateDesc(void) {
  return failed("desc") ? NULL : reserve(sizeof(aclmdlDesc));
}
aclError aclmdlDestroyDesc(aclmdlDesc *desc) {
  release(desc);
  return 0;
}
aclError aclmdlGetDesc(aclmdlDesc *desc, uint32_t id) {
  assert(id == 17);
  if (failed("read"))
    return 42;
  desc->ready = 1;
  return 0;
}
size_t aclmdlGetNumInputs(aclmdlDesc *desc) {
  assert(desc->ready);
  return batched() ? 2 : 1;
}
size_t aclmdlGetNumOutputs(aclmdlDesc *desc) {
  assert(desc->ready);
  return 2;
}
const char *aclmdlGetInputNameByIndex(const aclmdlDesc *desc, size_t i) {
  assert(desc->ready && i < aclmdlGetNumInputs((aclmdlDesc *)desc));
  // Put the control input first to catch code that assumes the last slot.
  return !i && (batched() || matches("control")) ? "ascend_mbatch_shape_data"
                                                 : "x";
}
const char *aclmdlGetOutputNameByIndex(const aclmdlDesc *desc, size_t i) {
  assert(desc->ready && i < 2);
  return !i ? "add:0:y" : matches("duplicate") ? "sum:0:y" : "sum:0:sum";
}
aclError aclmdlGetInputDimsV2(const aclmdlDesc *desc, size_t i,
                              aclmdlIODims *d) {
  assert(desc->ready && i == (size_t)batched());
  d->dimCount = matches("rank") ? 129 : 2;
  d->dims[0] = (matches("dynamic") || batched()) ? -1 : 2;
  d->dims[1] = 2;
  return 0;
}
aclError aclmdlGetOutputDims(const aclmdlDesc *desc, size_t i,
                             aclmdlIODims *d) {
  assert(desc->ready && i < 2);
  d->dimCount = i ? 1 : 2;
  d->dims[0] = batched() ? 4 : 2;
  d->dims[1] = 2;
  return 0;
}
aclDataType aclmdlGetInputDataType(const aclmdlDesc *d, size_t i) {
  assert(d->ready && i == (size_t)batched());
  return matches("type") ? 29 : 0;
}
aclDataType aclmdlGetOutputDataType(const aclmdlDesc *d, size_t i) {
  assert(d->ready && i < 2);
  return 0;
}
aclFormat aclmdlGetInputFormat(const aclmdlDesc *d, size_t i) {
  assert(d->ready && i == (size_t)batched());
  return 2;
}
aclFormat aclmdlGetOutputFormat(const aclmdlDesc *d, size_t i) {
  assert(d->ready && i < 2);
  return matches("blocked") ? 3 : 2;
}
size_t aclmdlGetInputSizeByIndex(aclmdlDesc *d, size_t i) {
  assert(d->ready && i < aclmdlGetNumInputs(d));
  if (batched())
    return i ? 32 : 4;
  return matches("oversize") ? SIZE_MAX : 16;
}
size_t aclmdlGetOutputSizeByIndex(aclmdlDesc *d, size_t i) {
  assert(d->ready && i < 2);
  if (batched())
    return i ? 16 : 32;
  return matches("padding") ? 32 : i ? 8 : 16;
}
aclmdlDataset *aclmdlCreateDataset(void) {
  return failed("dataset") ? NULL : reserve(sizeof(aclmdlDataset));
}
aclError aclmdlDestroyDataset(const aclmdlDataset *dataset) {
  release((void *)dataset);
  return 0;
}
aclError aclmdlAddDatasetBuffer(aclmdlDataset *ds, aclDataBuffer *buffer) {
  assert(ds->size < 2);
  if (failed("add"))
    return 42;
  ds->buffers[ds->size++] = buffer;
  return 0;
}
aclError aclmdlGetDynamicBatch(const aclmdlDesc *desc, aclmdlBatch *sizes) {
  assert(desc->ready);
  sizes->batchCount = batched() ? 3 : 0;
  sizes->batch[0] = 4;
  sizes->batch[1] = 1;
  sizes->batch[2] = 2;
  return 0;
}
aclError aclmdlSetDynamicBatchSize(uint32_t id, aclmdlDataset *ds, size_t index,
                                   uint64_t batch) {
  assert(id == 17 && batched() && index == 0 && ds->size == 2);
  if (failed("set-batch"))
    return 42;
  assert(batch == 1 || batch == 2 || batch == 4);
  assert(ds->buffers[index]->bytes == sizeof(int32_t));
  *(int32_t *)ds->buffers[index]->data = (int32_t)batch;
  return 0;
}
aclError aclmdlGetCurOutputDims(const aclmdlDesc *desc, size_t i,
                                aclmdlIODims *dims) {
  assert(batched() && last_batch);
  if (failed("output-shape"))
    return 42;
  aclmdlGetOutputDims(desc, i, dims);
  dims->dims[0] = matches("bad-output") ? 5 : last_batch;
  return 0;
}
aclError aclmdlExecute(uint32_t id, const aclmdlDataset *input,
                       aclmdlDataset *output) {
  assert(current && id == 17 && input->size == (batched() ? 2 : 1) &&
         output->size == 2);
  if (failed("execute") || matches("execute"))
    return 42;
  size_t capacity = batched() ? 32 : 16;
  assert(input->buffers[batched()]->bytes == capacity &&
         output->buffers[0]->bytes == capacity &&
         output->buffers[1]->bytes == capacity / 2);
  last_batch = batched() ? *(int32_t *)input->buffers[0]->data : 2;
  assert(last_batch > 0 && last_batch <= 4);
  float *x = input->buffers[batched()]->data, *y = output->buffers[0]->data;
  float *sums = output->buffers[1]->data;
  for (int i = 0; i < last_batch * 2; ++i)
    y[i] = (x[i] > 0 ? x[i] : 0) + 0.125f;
  for (int i = 0; i < last_batch; ++i)
    sums[i] = y[i * 2] + y[i * 2 + 1];
  return 0;
}
