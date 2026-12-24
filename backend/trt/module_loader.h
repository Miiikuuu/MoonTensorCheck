// SPDX-License-Identifier: Apache-2.0
#ifndef MTC_TRT_MODULE_LOADER_H
#define MTC_TRT_MODULE_LOADER_H

#include "mtc_trt.h"
#ifndef _WIN32
#include <dlfcn.h>
#include <stdio.h>

// Called by both the MoonBit FFI and the optional Python extension. Always
// load the same explicit SDK module and validate the complete function table.
static inline const MtcTrtApi *mtc_trt_load(const char *path, void **library,
                                            MtcTrtStatus *status) {
  int flags = RTLD_LOCAL | RTLD_NOW;
#ifdef RTLD_NODELETE
  // CUDA plugins have process-wide registries with callbacks into this module.
  flags |= RTLD_NODELETE;
#endif
  *library = dlopen(path, flags);
  if (!*library) {
    snprintf(status->message, sizeof(status->message),
             "cannot load TensorRT module (set MTC_TRT_BRIDGE): %s", dlerror());
    return NULL;
  }
  MtcTrtEntry entry = (MtcTrtEntry)dlsym(*library, "mtc_trt_get_api");
  const MtcTrtApi *api = entry ? entry(MTC_TRT_ABI) : NULL;
  if (!api || !api->create || !api->destroy || !api->bind || !api->execute ||
      !api->get || !api->download) {
    snprintf(status->message, sizeof(status->message),
             "incompatible TensorRT module, rebuild for ABI %u", MTC_TRT_ABI);
    dlclose(*library);
    *library = NULL;
    return NULL;
  }
  return api;
}
#endif
#endif
