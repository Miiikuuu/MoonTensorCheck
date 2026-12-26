// SPDX-License-Identifier: Apache-2.0
#ifndef MTC_ASCEND_LOADER_H
#define MTC_ASCEND_LOADER_H

#include "acl_api.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  char message[1024];
} MtcAclStatus;

static MtcAclApi api;

static int acl_ok(MtcAclStatus *status, aclError code, const char *operation) {
  if (!code)
    return 1;
  const char *detail = api.aclGetRecentErrMsg();
  if (!status->message[0])
    snprintf(status->message, sizeof(status->message),
             "AscendCL %s failed (%d)%s%s", operation, (int)code,
             detail && *detail ? ": " : "", detail ? detail : "");
  return 0;
}

#ifdef __linux__
#include <dlfcn.h>
#include <pthread.h>

// aclInit/aclFinalize are process-wide. In particular, closing the first
// runner must not invalidate another runner or a caller's existing runtime.
static pthread_mutex_t runtime_lock = PTHREAD_MUTEX_INITIALIZER;
static void *runtime_library;
static int runtime_owned;

static size_t runtime_users;

// Tear down before returning to the host. Registering aclFinalize with
// atexit can run it after CANN has already destroyed its stream callbacks.
static void release_runtime(void) {
  pthread_mutex_lock(&runtime_lock);
  if (--runtime_users == 0 && runtime_owned) {
    api.aclFinalize();
    runtime_owned = 0;
  }
  pthread_mutex_unlock(&runtime_lock);
}

static int load_runtime(MtcAclStatus *status, const char *path) {
  if (!*path)
    path = "libascendcl.so";
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    snprintf(status->message, sizeof(status->message),
             "could not load AscendCL. Source CANN set_env.sh or set "
             "MTC_ASCENDCL_LIBRARY: %s",
             dlerror());
    return 0;
  }
  if (runtime_library) {
    int same = library == runtime_library;
    dlclose(library);
    if (!same) {
      snprintf(status->message, sizeof(status->message),
               "another AscendCL library is already active in this process");
      return 0;
    }
    return 1;
  }
#define MTC_RESOLVE(result, name, args)                                        \
  do {                                                                         \
    void *function = dlsym(library, #name);                                    \
    if (!function) {                                                           \
      snprintf(status->message, sizeof(status->message),                       \
               "missing AscendCL symbol: %s", #name);                          \
      goto error;                                                              \
    }                                                                          \
    memcpy(&api.name, &function, sizeof(function));                            \
  } while (0);
  MTC_ACL_FUNCTIONS(MTC_RESOLVE)
#undef MTC_RESOLVE
  // Retain one DSO reference for the process lifetime. Even after a
  // successful finalize, CANN may have registered thread-local destructors.
  runtime_library = library;
  return 1;
error:
  dlclose(library);
  memset(&api, 0, sizeof(api));
  return 0;
}
#else
static void release_runtime(void) {}
#endif

static int acquire_runtime(MtcAclStatus *status, const char *path) {
#if defined(__linux__)
  if (sizeof(size_t) != 8 || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__) {
    snprintf(status->message, sizeof(status->message),
             "AscendCL requires a 64-bit little-endian host");
    return 0;
  }
  pthread_mutex_lock(&runtime_lock);
  int ready = load_runtime(status, path);
  if (ready && !runtime_users) {
    aclError code = api.aclInit(NULL);
    runtime_owned = code == 0;
    ready =
        code == ACL_ERROR_REPEAT_INITIALIZE || acl_ok(status, code, "aclInit");
  }
  if (ready)
    ++runtime_users;
  pthread_mutex_unlock(&runtime_lock);
  return ready;
#else
  (void)path;
  snprintf(status->message, sizeof(status->message),
           "the optional AscendCL backend requires Linux");
  return 0;
#endif
}
#endif
