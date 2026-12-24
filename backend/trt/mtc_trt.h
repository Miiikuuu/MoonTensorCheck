// SPDX-License-Identifier: Apache-2.0
// The CLI and the optional TensorRT module share only this C interface.
// All pointer arguments are borrowed for the duration of one call. Returned
// views belong to the session and are invalid after its next mutation.
#ifndef MTC_TRT_H
#define MTC_TRT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MTC_TRT_ABI 4u

typedef struct {
  char message[4096];
} MtcTrtStatus;

typedef struct {
  const void *data;
  size_t size;
} MtcTrtView;

typedef struct {
  const MtcTrtView *data;
  size_t size;
} MtcTrtViews;

enum MtcTrtItem {
  MTC_TRT_INFO,
  MTC_TRT_ENGINE,
  MTC_TRT_TIMING_CACHE,
  MTC_TRT_OUTPUT,
  MTC_TRT_DIMS,
  MTC_TRT_LAYERS,
  MTC_TRT_CALIBRATION_CACHE,
  MTC_TRT_MEMORY_STATS,
  // JSON list of extra ports from this inference. Empty if none.
  MTC_TRT_DEBUG_OUTPUTS
};

typedef struct {
  void *(*create)(const char *options, MtcTrtView source,
                  MtcTrtViews calibration, MtcTrtStatus *status);
  void (*destroy)(void *session);
  void (*bind)(void *session, int32_t input, const int32_t *shape, size_t rank,
               MtcTrtView tensor, int32_t narrow_f32, MtcTrtStatus *status);
  void (*execute)(void *session, MtcTrtStatus *status);
  MtcTrtView (*get)(void *session, int32_t item, int32_t index,
                    MtcTrtStatus *status);
  // A nonempty MTC_TRT_OUTPUT with null data is still on the device.
  // Download copies it into the caller's owned result before returning.
  void (*download)(void *session, int32_t index, void *dest, size_t bytes,
                   int32_t widen_f32, MtcTrtStatus *status);
} MtcTrtApi;

typedef const MtcTrtApi *(*MtcTrtEntry)(uint32_t abi);
const MtcTrtApi *mtc_trt_get_api(uint32_t abi);

#ifdef __cplusplus
}
#endif
#endif
