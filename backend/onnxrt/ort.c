// SPDX-License-Identifier: Apache-2.0
//
// This file manages ONNX Runtime C resources. MoonBit owns model options,
// dtype dispatch, input validation and all comparison logic. Functions
// borrow their arguments and return freshly allocated MoonBit objects.
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <moonbit.h>
#include "../../vendor/onnxruntime/onnxruntime_c_api.h"

#ifdef _WIN32
#include <windows.h>
typedef HMODULE Library;
#else
#include <dlfcn.h>
typedef void *Library;
#endif

typedef const OrtApiBase *(ORT_API_CALL *GetApiBase)(void);

typedef struct {
  size_t count;
  char **names;
  OrtValue **values;
} Ports;

typedef struct {
  Library library;
  const OrtApi *api;
  const char *version;
  char **providers;
  int provider_count;
  OrtEnv *env;
  OrtSession *session;
  OrtMemoryInfo *cpu;
  OrtAllocator *allocator;
  Ports inputs, outputs;
  // Keep an extra reference to borrowed input arrays until Run has finished.
  void **buffers;
  OrtTypeInfo *type;
  OrtTensorTypeAndShapeInfo *actual;
  int32_t rank;
  int64_t *shape;
  const char **symbols;
  char error[2048];
} Runtime;

static moonbit_bytes_t text_bytes(const char *message) {
  size_t length = message ? strlen(message) : 0;
  if (length > INT32_MAX) length = 0;
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)length);
  if (length) memcpy(result, message, length);
  return result;
}

static int fail(Runtime *r, const char *reason) {
  snprintf(r->error, sizeof(r->error), "%s",
           reason && *reason ? reason : "unknown ONNX Runtime error");
  return 0;
}

static int ok(Runtime *r, OrtStatus *status) {
  if (!status) return 1;
  fail(r, r->api->GetErrorMessage(status));
  r->api->ReleaseStatus(status);
  return 0;
}

static void clear_type(Runtime *r) {
  if (r->type) r->api->ReleaseTypeInfo(r->type);
  if (r->actual) r->api->ReleaseTensorTypeAndShapeInfo(r->actual);
  free(r->shape);
  free(r->symbols);
  r->type = NULL;
  r->actual = NULL;
  r->shape = NULL;
  r->symbols = NULL;
  r->rank = 0;
}

static void clear_values(Runtime *r, Ports *ports) {
  if (!ports->values) return;
  for (size_t i = 0; i < ports->count; ++i) {
    if (ports->values[i]) r->api->ReleaseValue(ports->values[i]);
    ports->values[i] = NULL;
  }
}

MOONBIT_FFI_EXPORT void mtc_ort_reset(Runtime *r) {
  clear_type(r);
  // An output may alias an input (e.g. an identity graph).
  clear_values(r, &r->outputs);
  clear_values(r, &r->inputs);
  if (r->buffers) {
    for (size_t i = 0; i < r->inputs.count; ++i) {
      if (r->buffers[i]) moonbit_decref(r->buffers[i]);
      r->buffers[i] = NULL;
    }
  }
  r->error[0] = '\0';
}

static void free_ports(Runtime *r, Ports *ports) {
  if (ports->names) {
    for (size_t i = 0; i < ports->count; ++i) {
      if (ports->names[i]) r->allocator->Free(r->allocator, ports->names[i]);
    }
  }
  free(ports->names);
  free(ports->values);
}

// Explicit close and the external-object finalizer share idempotent cleanup.
MOONBIT_FFI_EXPORT void mtc_ort_close(void *payload) {
  Runtime *r = (Runtime *)payload;
  mtc_ort_reset(r);
  free_ports(r, &r->outputs);
  free_ports(r, &r->inputs);
  free(r->buffers);
  if (r->session) r->api->ReleaseSession(r->session);
  if (r->cpu) r->api->ReleaseMemoryInfo(r->cpu);
  if (r->env) r->api->ReleaseEnv(r->env);
  if (r->providers) {
    OrtStatus *status = r->api->ReleaseAvailableProviders(r->providers, r->provider_count);
    if (status) r->api->ReleaseStatus(status);
  }
  if (r->library) {
#ifdef _WIN32
    FreeLibrary(r->library);
#else
    dlclose(r->library);
#endif
  }
  memset(r, 0, sizeof(*r));
}

#ifdef _WIN32
static wchar_t *wide(const char *value) {
  int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value, -1, NULL, 0);
  if (!n) return NULL;
  wchar_t *text = (wchar_t *)calloc((size_t)n, sizeof(wchar_t));
  if (text && !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value, -1, text, n)) {
    free(text);
    return NULL;
  }
  return text;
}
#endif

static int open_library(Runtime *r, const char *path) {
#ifdef _WIN32
  wchar_t *name = wide(*path ? path : "onnxruntime.dll");
  if (name) r->library = LoadLibraryW(name);
  free(name);
  if (!r->library) return fail(r, "could not load onnxruntime.dll");
  GetApiBase base = (GetApiBase)GetProcAddress(r->library, "OrtGetApiBase");
#else
  if (*path) {
    r->library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!r->library) return fail(r, dlerror());
  } else {
    const char *names[] = {
#ifdef __APPLE__
        "libonnxruntime.dylib", "libonnxruntime.1.dylib",
#else
        "libonnxruntime.so", "libonnxruntime.so.1", "libonnxruntime.so.1.23",
#endif
        NULL};
    for (int i = 0; names[i] && !r->library; ++i)
      r->library = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!r->library)
      return fail(r, "install ONNX Runtime 1.23+ or set MTC_ONNXRUNTIME_LIBRARY");
  }
  GetApiBase base = (GetApiBase)dlsym(r->library, "OrtGetApiBase");
#endif
  if (!base) return fail(r, "library does not export OrtGetApiBase");
  const OrtApiBase *api_base = base();
  if (!api_base) return fail(r, "library returned no API");
  r->version = api_base->GetVersionString();
  r->api = api_base->GetApi(ORT_API_VERSION);
  if (!r->api) return fail(r, "ONNX Runtime C API version 23 is required");
  return 1;
}

static int load_ports(Runtime *r, Ports *ports, int input) {
  const OrtApi *api = r->api;
  OrtStatus *status = input ? api->SessionGetInputCount(r->session, &ports->count)
                            : api->SessionGetOutputCount(r->session, &ports->count);
  if (!ok(r, status)) return 0;
  if (!ports->count && input) return 1;
  if (!ports->count || ports->count > INT32_MAX)
    return fail(r, "expected a model with at least one tensor output");
  ports->names = calloc(ports->count, sizeof(char *));
  ports->values = calloc(ports->count, sizeof(OrtValue *));
  if (!ports->names || !ports->values) return fail(r, "cannot allocate model ports");
  for (size_t i = 0; i < ports->count; ++i) {
    char **name = &ports->names[i];
    status = input ? api->SessionGetInputName(r->session, i, r->allocator, name)
                   : api->SessionGetOutputName(r->session, i, r->allocator, name);
    if (!ok(r, status)) return 0;
  }
  return 1;
}

static int get_providers(Runtime *r) {
  if (!r->api->GetAvailableProviders || !r->api->ReleaseAvailableProviders)
    return fail(r, "ONNX Runtime does not expose provider discovery");
  if (!ok(r, r->api->GetAvailableProviders(&r->providers, &r->provider_count))) return 0;
  if (!r->providers || r->provider_count <= 0)
    return fail(r, "ONNX Runtime returned no execution providers");
  return 1;
}

MOONBIT_FFI_EXPORT Runtime *mtc_ort_probe(moonbit_bytes_t library) {
  Runtime *r = moonbit_make_external_object(mtc_ort_close, sizeof(Runtime));
  memset(r, 0, sizeof(*r));
  if (open_library(r, (const char *)library)) get_providers(r);
  return r;
}

MOONBIT_FFI_EXPORT int32_t mtc_ort_provider_count(Runtime *r) {
  return r->provider_count;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_provider(Runtime *r, int32_t index) {
  return text_bytes(index >= 0 && index < r->provider_count ? r->providers[index] : NULL);
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_version(Runtime *r) {
  return text_bytes(r->version);
}

// CPU is implicit at the end of a chain. Earlier positions require the
// separate CPU factory export so that ORT receives the exact requested order.
typedef OrtStatus *(ORT_API_CALL *AppendCPU)(OrtSessionOptions *, int);

static int append_provider(Runtime *r, OrtSessionOptions *options, const char *name,
                           int device, int last) {
  const OrtApi *api = r->api;
  if (strcmp(name, "CPUExecutionProvider") == 0) {
    if (last) return 1;
#ifdef _WIN32
    AppendCPU append = (AppendCPU)GetProcAddress(r->library, "OrtSessionOptionsAppendExecutionProvider_CPU");
#else
    AppendCPU append = (AppendCPU)dlsym(r->library, "OrtSessionOptionsAppendExecutionProvider_CPU");
#endif
    if (!append)
      return fail(r, "this ONNX Runtime build requires CPU last in the priority list");
    return ok(r, append(options, 1));
  }
  char id[16];
  snprintf(id, sizeof(id), "%d", device);
  const char *keys[] = {"device_id"};
  const char *values[] = {id};
  int success;
  if (strcmp(name, "CUDAExecutionProvider") == 0) {
    if (!api->CreateCUDAProviderOptions || !api->UpdateCUDAProviderOptions ||
        !api->SessionOptionsAppendExecutionProvider_CUDA_V2 || !api->ReleaseCUDAProviderOptions)
      return fail(r, "ONNX Runtime does not expose the CUDA provider API");
    OrtCUDAProviderOptionsV2 *cuda = NULL;
    if (!ok(r, api->CreateCUDAProviderOptions(&cuda))) return 0;
    success = ok(r, api->UpdateCUDAProviderOptions(cuda, keys, values, 1)) &&
              ok(r, api->SessionOptionsAppendExecutionProvider_CUDA_V2(options, cuda));
    api->ReleaseCUDAProviderOptions(cuda);
  } else if (strcmp(name, "TensorrtExecutionProvider") == 0) {
    if (!api->CreateTensorRTProviderOptions || !api->UpdateTensorRTProviderOptions ||
        !api->SessionOptionsAppendExecutionProvider_TensorRT_V2 || !api->ReleaseTensorRTProviderOptions)
      return fail(r, "ONNX Runtime does not expose the TensorRT provider API");
    OrtTensorRTProviderOptionsV2 *trt = NULL;
    if (!ok(r, api->CreateTensorRTProviderOptions(&trt))) return 0;
    success = ok(r, api->UpdateTensorRTProviderOptions(trt, keys, values, 1)) &&
              ok(r, api->SessionOptionsAppendExecutionProvider_TensorRT_V2(options, trt));
    api->ReleaseTensorRTProviderOptions(trt);
  } else if (strcmp(name, "CANNExecutionProvider") == 0) {
    if (!api->CreateCANNProviderOptions || !api->UpdateCANNProviderOptions ||
        !api->SessionOptionsAppendExecutionProvider_CANN || !api->ReleaseCANNProviderOptions)
      return fail(r, "ONNX Runtime does not expose the CANN provider API");
    OrtCANNProviderOptions *cann = NULL;
    if (!ok(r, api->CreateCANNProviderOptions(&cann))) return 0;
    success = ok(r, api->UpdateCANNProviderOptions(cann, keys, values, 1)) &&
              ok(r, api->SessionOptionsAppendExecutionProvider_CANN(options, cann));
    api->ReleaseCANNProviderOptions(cann);
  } else {
    // Use the name returned by GetAvailableProviders, never arbitrary user
    // text. Propagate any unsupported provider or registration error.
    if (!api->SessionOptionsAppendExecutionProvider)
      return fail(r, "ONNX Runtime does not expose generic provider registration");
    success = ok(r, api->SessionOptionsAppendExecutionProvider(options, name, NULL, NULL, 0));
  }
  return success;
}

static int configure_providers(Runtime *r, OrtSessionOptions *options,
                               const int32_t *indices, int device) {
  size_t count = Moonbit_array_length(indices);
  if (!count) return fail(r, "empty ONNX Runtime provider list");
  for (size_t i = 0; i < count; ++i) {
    int index = indices[i];
    if (index < 0 || index >= r->provider_count || !r->providers[index])
      return fail(r, "invalid ONNX Runtime provider index");
    if (!append_provider(r, options, r->providers[index], device, i + 1 == count))
      return 0;
  }
  return 1;
}

// An ordered list may be advertised by the runtime even when its device
// libraries cannot be loaded. Check registration separately from inference.
MOONBIT_FFI_EXPORT void mtc_ort_verify_providers(Runtime *r, const int32_t *providers,
                                                 int32_t device) {
  const OrtApi *api = r->api;
  OrtSessionOptions *options = NULL;
  if (!ok(r, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "MoonTensorCheck", &r->env)) ||
      !ok(r, api->CreateSessionOptions(&options))) return;
  configure_providers(r, options, providers, device);
  api->ReleaseSessionOptions(options);
}

// The provider indices and session use the same library handle as the
// preceding probe. A failed registration never falls through to inference.
MOONBIT_FFI_EXPORT void mtc_ort_create_session(Runtime *r, moonbit_bytes_t path,
                                               moonbit_bytes_t model, int32_t optimization,
                                               int32_t threads, const int32_t *providers,
                                               int32_t device, int32_t disable_cpu) {
  const uint16_t little = 1;
  if (*(const uint8_t *)&little != 1) {
    fail(r, "ONNX Runtime requires a little-endian host");
    return;
  }
  const OrtApi *api = r->api;
  OrtSessionOptions *options = NULL;
  if (!ok(r, api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "MoonTensorCheck", &r->env)) ||
      !ok(r, api->GetAllocatorWithDefaultOptions(&r->allocator)) ||
      !ok(r, api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &r->cpu)) ||
      !ok(r, api->CreateSessionOptions(&options))) return;
  if (ok(r, api->SetSessionGraphOptimizationLevel(options, (GraphOptimizationLevel)optimization)) &&
      (!threads || ok(r, api->SetIntraOpNumThreads(options, threads))) &&
      (!disable_cpu || ok(r, api->AddSessionConfigEntry(
          options, "session.disable_cpu_ep_fallback", "1"))) &&
      configure_providers(r, options, providers, device)) {
    if (Moonbit_array_length(model)) {
      ok(r, api->CreateSessionFromArray(r->env, model, (size_t)Moonbit_array_length(model),
                                         options, &r->session));
    } else {
#ifdef _WIN32
      wchar_t *file = wide((const char *)path);
      if (!file) fail(r, "invalid model path");
      else ok(r, api->CreateSession(r->env, file, options, &r->session));
      free(file);
#else
      ok(r, api->CreateSession(r->env, (const char *)path, options, &r->session));
#endif
    }
  }
  api->ReleaseSessionOptions(options);
  if (!r->session || !load_ports(r, &r->inputs, 1) || !load_ports(r, &r->outputs, 0))
    return;
  if (!r->inputs.count) return;
  r->buffers = calloc(r->inputs.count, sizeof(void *));
  if (!r->buffers) fail(r, "cannot allocate ONNX Runtime input references");
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_error(Runtime *r) {
  return text_bytes(r->error);
}

MOONBIT_FFI_EXPORT int32_t mtc_ort_count(Runtime *r, int32_t output) {
  return (int32_t)(output ? r->outputs.count : r->inputs.count);
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_name(Runtime *r, int32_t output, int32_t index) {
  Ports *ports = output ? &r->outputs : &r->inputs;
  if (index < 0 || (size_t)index >= ports->count) return text_bytes("");
  return text_bytes(ports->names[index]);
}

// kind 0 = model input, 1 = model output, 2 = actual output of this run.
// Symbol pointers live in the owned type info until the next description.
MOONBIT_FFI_EXPORT int32_t mtc_ort_describe(Runtime *r, int32_t kind, int32_t index) {
  clear_type(r);
  const OrtApi *api = r->api;
  const OrtTensorTypeAndShapeInfo *tensor = NULL;
  if (index < 0 || (size_t)index >= (kind ? r->outputs.count : r->inputs.count))
    return fail(r, "invalid port index");
  if (kind == 2) {
    OrtValue *value = r->outputs.values[index];
    if (!value) return fail(r, "missing runtime output");
    if (!ok(r, api->GetTensorTypeAndShape(value, &r->actual))) return 0;
    tensor = r->actual;
  } else {
    OrtStatus *status = kind ? api->SessionGetOutputTypeInfo(r->session, index, &r->type)
                             : api->SessionGetInputTypeInfo(r->session, index, &r->type);
    if (!ok(r, status) || !ok(r, api->CastTypeInfoToTensorInfo(r->type, &tensor))) return 0;
  }
  if (!tensor) return fail(r, "only dense tensor ports are supported");
  ONNXTensorElementDataType dtype;
  size_t rank = 0;
  if (!ok(r, api->GetTensorElementType(tensor, &dtype)) ||
      !ok(r, api->GetDimensionsCount(tensor, &rank))) return 0;
  if (rank > INT32_MAX) return fail(r, "tensor rank exceeds Int32");
  r->rank = (int32_t)rank;
  if (rank) {
    r->shape = calloc(rank, sizeof(int64_t));
    r->symbols = calloc(rank, sizeof(const char *));
    if (!r->shape || !r->symbols) return fail(r, "cannot allocate shape");
    if (!ok(r, api->GetDimensions(tensor, r->shape, rank))) return 0;
    if (kind != 2 && !ok(r, api->GetSymbolicDimensions(tensor, r->symbols, rank))) return 0;
    for (size_t i = 0; i < rank; ++i) {
      if (r->shape[i] < (kind == 2 ? 0 : -1) || r->shape[i] > INT32_MAX)
        return fail(r, "unsupported tensor dimension");
    }
  }
  return (int32_t)dtype;
}

MOONBIT_FFI_EXPORT int32_t mtc_ort_rank(Runtime *r) { return r->rank; }

MOONBIT_FFI_EXPORT int32_t mtc_ort_dim(Runtime *r, int32_t i) {
  return i >= 0 && i < r->rank ? (int32_t)r->shape[i] : -1;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_symbol(Runtime *r, int32_t i) {
  return text_bytes(i >= 0 && i < r->rank ? r->symbols[i] : NULL);
}

static int32_t bind_buffer(Runtime *r, int32_t i, int32_t dtype,
                           int64_t *shape, void *data, size_t bytes) {
  if (i < 0 || (size_t)i >= r->inputs.count || r->inputs.values[i])
    return fail(r, "unexpected or duplicate input binding");
  size_t rank = (size_t)Moonbit_array_length(shape);
  if (!ok(r, r->api->CreateTensorWithDataAsOrtValue(
                 r->cpu, data, bytes, shape, rank, (ONNXTensorElementDataType)dtype,
                 &r->inputs.values[i]))) return 0;
  moonbit_incref(data);
  r->buffers[i] = data;
  return 1;
}

MOONBIT_FFI_EXPORT int32_t mtc_ort_bind(Runtime *r, int32_t i, int32_t dtype,
                                        int64_t *shape, moonbit_bytes_t data) {
  return bind_buffer(r, i, dtype, shape, data, (size_t)Moonbit_array_length(data));
}

// Feed doubles directly. Narrow float32 in one pass, avoiding a byte writer
// and a second full-sized copy. bind_buffer pins the storage until reset.
MOONBIT_FFI_EXPORT int32_t mtc_ort_bind_floats(Runtime *r, int32_t i, int32_t dtype,
                                               int64_t *shape, double *data) {
  int32_t n = Moonbit_array_length(data);
  if (dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE) {
    if ((size_t)n > SIZE_MAX / sizeof(double)) return fail(r, "input too large");
    return bind_buffer(r, i, dtype, shape, data, (size_t)n * sizeof(double));
  }
  if (dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    return fail(r, "expected a float or double input");
  float *buf = moonbit_make_float_array_raw(n);
  for (int32_t j = 0; j < n; ++j) buf[j] = (float)data[j];
  int32_t success = bind_buffer(r, i, dtype, shape, buf, (size_t)n * sizeof(float));
  moonbit_decref(buf);
  return success;
}

MOONBIT_FFI_EXPORT int32_t mtc_ort_run(Runtime *r) {
  for (size_t i = 0; i < r->inputs.count; ++i)
    if (!r->inputs.values[i]) return fail(r, "unbound model input");
  return ok(r, r->api->Run(
      r->session, NULL, (const char *const *)r->inputs.names,
      (const OrtValue *const *)r->inputs.values, r->inputs.count,
      (const char *const *)r->outputs.names, r->outputs.count, r->outputs.values));
}

static const void *output_data(Runtime *r, int32_t i, size_t *length) {
  if (i < 0 || (size_t)i >= r->outputs.count || !r->outputs.values[i]) {
    fail(r, "missing model output");
    return NULL;
  }
  const OrtApi *api = r->api;
  OrtValue *value = r->outputs.values[i];
  const OrtMemoryInfo *memory;
  OrtMemoryInfoDeviceType location;
  if (!ok(r, api->GetTensorMemoryInfo(value, &memory))) return NULL;
  api->MemoryInfoGetDeviceType(memory, &location);
  if (location != OrtMemoryInfoDeviceType_CPU) {
    fail(r, "expected CPU-accessible output");
    return NULL;
  }
  if (!ok(r, api->GetTensorSizeInBytes(value, length)) || !*length) return NULL;
  const void *data = NULL;
  if (!ok(r, api->GetTensorData(value, &data))) return NULL;
  if (!data) fail(r, "empty ONNX Runtime data pointer");
  return data;
}

MOONBIT_FFI_EXPORT moonbit_bytes_t mtc_ort_output(Runtime *r, int32_t i) {
  size_t length = 0;
  const void *data = output_data(r, i, &length);
  if (!data) return text_bytes("");
  if (length > INT32_MAX) {
    fail(r, "output tensor exceeds MoonBit byte limit");
    return text_bytes("");
  }
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)length);
  memcpy(result, data, length);
  return result;
}

// The preceding description supplies the actual element type. Materialize
// directly in the immutable array returned to MoonBit before releasing OrtValue.
MOONBIT_FFI_EXPORT double *mtc_ort_output_floats(Runtime *r, int32_t i, int32_t dtype) {
  size_t length = 0;
  const void *data = output_data(r, i, &length);
  if (!data) return moonbit_make_double_array_raw(0);
  const int wide = dtype == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
  const size_t size = wide ? sizeof(double) : sizeof(float);
  size_t n = length / size;
  if ((!wide && dtype != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) ||
      length % size || n > INT32_MAX || n > SIZE_MAX / sizeof(double)) {
    fail(r, "invalid floating-point output size or type");
    return moonbit_make_double_array_raw(0);
  }
  double *result = moonbit_make_double_array_raw((int32_t)n);
  if (wide) {
    memcpy(result, data, length);
  } else {
    const float *source = data;
    for (size_t j = 0; j < n; ++j) result[j] = source[j];
  }
  return result;
}
