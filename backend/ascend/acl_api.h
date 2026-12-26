// SPDX-License-Identifier: Apache-2.0
//
// Minimal Linux AscendCL ABI used by the lazy loader. No SDK is required for
// ordinary builds. Compile acl.c with -DMTC_ASCEND_CHECK_SDK and the CANN
// include path to check the declarations against the installed SDK.
#ifndef MTC_ASCEND_API_H
#define MTC_ASCEND_API_H

#include <stddef.h>
#include <stdint.h>

#ifdef MTC_ASCEND_CHECK_SDK
#include <acl/acl.h>
#else
typedef int32_t aclError;
typedef void *aclrtContext;
typedef struct aclmdlDesc aclmdlDesc;
typedef struct aclmdlDataset aclmdlDataset;
typedef struct aclDataBuffer aclDataBuffer;
typedef int32_t aclFormat;
typedef int32_t aclDataType;
typedef enum { ACL_DEVICE, ACL_HOST } aclrtRunMode;
typedef enum { ACL_MEM_MALLOC_NORMAL_ONLY = 2 } aclrtMemMallocPolicy;
typedef enum {
  ACL_MEMCPY_HOST_TO_DEVICE = 1,
  ACL_MEMCPY_DEVICE_TO_HOST = 2,
  ACL_MEMCPY_DEVICE_TO_DEVICE = 3
} aclrtMemcpyKind;
typedef struct {
  char name[128];
  size_t dimCount;
  int64_t dims[128];
} aclmdlIODims;
typedef struct {
  size_t batchCount;
  uint64_t batch[128];
} aclmdlBatch;
#define ACL_ERROR_REPEAT_INITIALIZE 100002
#define ACL_ERROR_RT_CONTEXT_NULL 107002
#endif

// Use a common list for the dispatch table, resolution and SDK type checks.
#define MTC_ACL_FUNCTIONS(X) \
  X(aclError, aclInit, (const char *)) \
  X(aclError, aclFinalize, (void)) \
  X(const char *, aclGetRecentErrMsg, (void)) \
  X(const char *, aclrtGetSocName, (void)) \
  X(aclError, aclrtGetDeviceCount, (uint32_t *)) \
  X(aclError, aclrtGetRunMode, (aclrtRunMode *)) \
  X(aclError, aclrtCreateContext, (aclrtContext *, int32_t)) \
  X(aclError, aclrtGetCurrentContext, (aclrtContext *)) \
  X(aclError, aclrtSetCurrentContext, (aclrtContext)) \
  X(aclError, aclrtDestroyContext, (aclrtContext)) \
  X(aclError, aclrtMalloc, (void **, size_t, aclrtMemMallocPolicy)) \
  X(aclError, aclrtFree, (void *)) \
  X(aclError, aclrtMemcpy, (void *, size_t, const void *, size_t, aclrtMemcpyKind)) \
  X(aclDataBuffer *, aclCreateDataBuffer, (void *, size_t)) \
  X(aclError, aclDestroyDataBuffer, (const aclDataBuffer *)) \
  X(aclError, aclmdlLoadFromFile, (const char *, uint32_t *)) \
  X(aclError, aclmdlUnload, (uint32_t)) \
  X(aclmdlDesc *, aclmdlCreateDesc, (void)) \
  X(aclError, aclmdlDestroyDesc, (aclmdlDesc *)) \
  X(aclError, aclmdlGetDesc, (aclmdlDesc *, uint32_t)) \
  X(size_t, aclmdlGetNumInputs, (aclmdlDesc *)) \
  X(size_t, aclmdlGetNumOutputs, (aclmdlDesc *)) \
  X(const char *, aclmdlGetInputNameByIndex, (const aclmdlDesc *, size_t)) \
  X(const char *, aclmdlGetOutputNameByIndex, (const aclmdlDesc *, size_t)) \
  X(aclError, aclmdlGetInputDimsV2, (const aclmdlDesc *, size_t, aclmdlIODims *)) \
  X(aclError, aclmdlGetOutputDims, (const aclmdlDesc *, size_t, aclmdlIODims *)) \
  X(aclDataType, aclmdlGetInputDataType, (const aclmdlDesc *, size_t)) \
  X(aclDataType, aclmdlGetOutputDataType, (const aclmdlDesc *, size_t)) \
  X(aclFormat, aclmdlGetInputFormat, (const aclmdlDesc *, size_t)) \
  X(aclFormat, aclmdlGetOutputFormat, (const aclmdlDesc *, size_t)) \
  X(size_t, aclmdlGetInputSizeByIndex, (aclmdlDesc *, size_t)) \
  X(size_t, aclmdlGetOutputSizeByIndex, (aclmdlDesc *, size_t)) \
  X(aclError, aclmdlGetDynamicBatch, (const aclmdlDesc *, aclmdlBatch *)) \
  X(aclError, aclmdlSetDynamicBatchSize, (uint32_t, aclmdlDataset *, size_t, uint64_t)) \
  X(aclError, aclmdlGetCurOutputDims, (const aclmdlDesc *, size_t, aclmdlIODims *)) \
  X(aclmdlDataset *, aclmdlCreateDataset, (void)) \
  X(aclError, aclmdlDestroyDataset, (const aclmdlDataset *)) \
  X(aclError, aclmdlAddDatasetBuffer, (aclmdlDataset *, aclDataBuffer *)) \
  X(aclError, aclmdlExecute, (uint32_t, const aclmdlDataset *, aclmdlDataset *))

typedef struct {
#define MTC_FIELD(result, name, args) result (*name) args;
  MTC_ACL_FUNCTIONS(MTC_FIELD)
#undef MTC_FIELD
} MtcAclApi;

#ifdef MTC_ASCEND_CHECK_SDK
#define MTC_VERIFY(result, name, args) \
  _Static_assert(__builtin_types_compatible_p(__typeof__(&name), result (*) args), #name);
MTC_ACL_FUNCTIONS(MTC_VERIFY)
#undef MTC_VERIFY
_Static_assert(ACL_MAX_BATCH_NUM == 128 && sizeof(aclmdlBatch) == 1032 &&
               offsetof(aclmdlBatch, batch) == 8, "aclmdlBatch");
_Static_assert(ACL_MAX_DIM_CNT == 128 && ACL_MAX_TENSOR_NAME_LEN == 128 &&
               offsetof(aclmdlIODims, dimCount) == 128 &&
               offsetof(aclmdlIODims, dims) == 136 &&
               sizeof(aclmdlIODims) == 1160, "aclmdlIODims");
_Static_assert(sizeof(aclError) == 4 && sizeof(aclrtContext) == sizeof(void *) &&
               sizeof(aclrtRunMode) == 4 && sizeof(aclrtMemcpyKind) == 4 &&
               sizeof(aclrtMemMallocPolicy) == 4 && sizeof(aclFormat) == 4 &&
               sizeof(aclDataType) == 4, "AscendCL ABI widths");
_Static_assert(ACL_HOST == 1 && ACL_DEVICE == 0 && ACL_MEM_MALLOC_NORMAL_ONLY == 2 &&
               ACL_MEMCPY_HOST_TO_DEVICE == 1 && ACL_MEMCPY_DEVICE_TO_HOST == 2 &&
               ACL_MEMCPY_DEVICE_TO_DEVICE == 3, "AscendCL memory constants");
_Static_assert(ACL_FLOAT == 0 && ACL_FLOAT16 == 1 && ACL_INT8 == 2 &&
               ACL_INT32 == 3 && ACL_UINT8 == 4 && ACL_INT16 == 6 &&
               ACL_UINT16 == 7 && ACL_UINT32 == 8 && ACL_INT64 == 9 &&
               ACL_UINT64 == 10 && ACL_DOUBLE == 11 && ACL_BOOL == 12 &&
               ACL_BF16 == 27, "AscendCL element types");
_Static_assert(ACL_FORMAT_NCHW == 0 && ACL_FORMAT_NHWC == 1 && ACL_FORMAT_ND == 2 &&
               ACL_FORMAT_NDHWC == 27 && ACL_FORMAT_NCDHW == 30, "AscendCL formats");
#endif
#endif
