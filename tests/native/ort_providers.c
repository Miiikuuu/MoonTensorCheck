// SPDX-License-Identifier: Apache-2.0
// Exercise session registration and provider option lifetimes without devices.
#include <assert.h>
#include "../../backend/onnxrt/ort.c"

_Noreturn void moonbit_panic(void) { abort(); }

struct OrtStatus { int unused; };
struct OrtEnv { int unused; };
struct OrtSessionOptions {
  char order[8];
  size_t count;
};

static OrtStatus failure;
static int reject_update;
static int reject_append;
static int live_options;
static int released_errors;
static int active_sessions;
static int active_envs;

static OrtStatus *ORT_API_CALL create_env(OrtLoggingLevel level, const char *logid,
                                          OrtEnv **out) {
  assert(level == ORT_LOGGING_LEVEL_ERROR && logid);
  *out = calloc(1, sizeof(OrtEnv));
  assert(*out);
  ++active_envs;
  return NULL;
}

static void ORT_API_CALL release_env(OrtEnv *env) {
  --active_envs;
  free(env);
}

static OrtStatus *ORT_API_CALL create_options(OrtSessionOptions **out) {
  *out = calloc(1, sizeof(OrtSessionOptions));
  assert(*out);
  ++active_sessions;
  return NULL;
}

static void ORT_API_CALL release_options(OrtSessionOptions *options) {
  assert(strcmp(options->order, reject_append ? "TGN" : "TGNA") == 0);
  --active_sessions;
  free(options);
}

static const char *ORT_API_CALL message(const OrtStatus *s) {
  assert(s == &failure);
  return "provider rejected";
}

static void ORT_API_CALL release_error(OrtStatus *s) {
  assert(s == &failure);
  ++released_errors;
}

static OrtStatus *record(OrtSessionOptions *session, char name) {
  assert(session->count + 1 < sizeof(session->order));
  session->order[session->count++] = name;
  return name == reject_append ? &failure : NULL;
}

// Keep the mock signatures typed. The three API families expose distinct
// options objects and must release them on both update and append errors.
#define PROVIDER(prefix, type, letter)                                           \
  struct type { int configured; };                                               \
  static OrtStatus *ORT_API_CALL prefix##_create(type **out) {                    \
    *out = calloc(1, sizeof(type));                                              \
    assert(*out);                                                               \
    ++live_options;                                                             \
    return NULL;                                                                \
  }                                                                             \
  static OrtStatus *ORT_API_CALL prefix##_update(                                 \
      type *options, const char *const *keys, const char *const *values,          \
      size_t count) {                                                           \
    assert(count == 1 && strcmp(keys[0], "device_id") == 0);                     \
    assert(strcmp(values[0], "27") == 0);                                        \
    options->configured = 1;                                                    \
    return letter == reject_update ? &failure : NULL;                            \
  }                                                                             \
  static OrtStatus *ORT_API_CALL prefix##_append(                                 \
      OrtSessionOptions *session, const type *options) {                         \
    assert(options->configured);                                                \
    return record(session, letter);                                              \
  }                                                                             \
  static void ORT_API_CALL prefix##_release(type *options) {                      \
    --live_options;                                                             \
    free(options);                                                              \
  }

PROVIDER(cuda, OrtCUDAProviderOptionsV2, 'G')
PROVIDER(trt, OrtTensorRTProviderOptionsV2, 'T')
PROVIDER(cann, OrtCANNProviderOptions, 'N')

static OrtStatus *ORT_API_CALL append_generic(
    OrtSessionOptions *session, const char *provider, const char *const *keys,
    const char *const *values, size_t count) {
  assert(!count && !keys && !values);
  assert(strcmp(provider, "AzureExecutionProvider") == 0);
  return record(session, 'A');
}

int main(void) {
  OrtApi api = {
      .CreateEnv = create_env,
      .ReleaseEnv = release_env,
      .CreateSessionOptions = create_options,
      .ReleaseSessionOptions = release_options,
      .GetErrorMessage = message,
      .ReleaseStatus = release_error,
      .CreateCUDAProviderOptions = cuda_create,
      .UpdateCUDAProviderOptions = cuda_update,
      .SessionOptionsAppendExecutionProvider_CUDA_V2 = cuda_append,
      .ReleaseCUDAProviderOptions = cuda_release,
      .CreateTensorRTProviderOptions = trt_create,
      .UpdateTensorRTProviderOptions = trt_update,
      .SessionOptionsAppendExecutionProvider_TensorRT_V2 = trt_append,
      .ReleaseTensorRTProviderOptions = trt_release,
      .CreateCANNProviderOptions = cann_create,
      .UpdateCANNProviderOptions = cann_update,
      .SessionOptionsAppendExecutionProvider_CANN = cann_append,
      .ReleaseCANNProviderOptions = cann_release,
      .SessionOptionsAppendExecutionProvider = append_generic,
  };
  char *providers[] = {"CPUExecutionProvider", "CUDAExecutionProvider",
                       "CANNExecutionProvider", "TensorrtExecutionProvider",
                       "AzureExecutionProvider"};
  Runtime r = {.api = &api, .providers = providers, .provider_count = 5};
  int32_t *order = moonbit_make_int32_array_raw(5);
  memcpy(order, (int32_t[]){3, 1, 2, 4, 0}, 5 * sizeof(*order));
  OrtSessionOptions session = {0};
  assert(configure_providers(&r, &session, order, 27));
  assert(strcmp(session.order, "TGNA") == 0 && !live_options);

  reject_update = 'N';
  session = (OrtSessionOptions){0};
  assert(!configure_providers(&r, &session, order, 27));
  assert(strcmp(session.order, "TG") == 0 && !live_options);
  assert(!strcmp(r.error, "provider rejected") && released_errors == 1);

  reject_update = 0;
  reject_append = 'G';
  session = (OrtSessionOptions){0};
  assert(!configure_providers(&r, &session, order, 27));
  assert(strcmp(session.order, "TG") == 0 && !live_options && released_errors == 2);

  for (int fail_registration = 0; fail_registration <= 1; ++fail_registration) {
    reject_append = fail_registration ? 'N' : 0;
    Runtime probe = {.api = &api, .providers = providers, .provider_count = 5};
    mtc_ort_verify_providers(&probe, order, 27);
    assert((!!probe.error[0]) == fail_registration && active_envs == 1);
    assert(!probe.session && !active_sessions && !live_options);
    probe.providers = NULL;  // The provider list belongs to this test.
    mtc_ort_close(&probe);
    assert(!active_envs);
  }
  assert(released_errors == 3);
  reject_append = 0;
  api.CreateCANNProviderOptions = NULL;
  session = (OrtSessionOptions){0};
  assert(!configure_providers(&r, &session, order, 27));
  assert(strstr(r.error, "CANN") && !live_options);
  api.CreateCUDAProviderOptions = NULL;
  session = (OrtSessionOptions){0};
  assert(!configure_providers(&r, &session, order, 27));
  assert(strstr(r.error, "CUDA") && !live_options);
  api.ReleaseTensorRTProviderOptions = NULL;
  assert(!configure_providers(&r, &session, order, 27));
  assert(strstr(r.error, "TensorRT") && !live_options);
  api.SessionOptionsAppendExecutionProvider = NULL;
  order[0] = 4;
  assert(!configure_providers(&r, &session, order, 27));
  assert(strstr(r.error, "generic") && !live_options);
  assert(!get_providers(&r) && strstr(r.error, "discovery"));
  order[0] = 5;
  assert(!configure_providers(&r, &session, order, 27));
  assert(strstr(r.error, "index"));
  moonbit_decref(order);
  return 0;
}
