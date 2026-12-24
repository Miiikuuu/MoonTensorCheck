// SPDX-License-Identifier: Apache-2.0
// Subset of the stable CUDA Runtime C ABI used by this package. Keep the
// default MoonBit build independent of installed CUDA headers and libraries.
#ifndef MTC_CUDA_BINDINGS_H
#define MTC_CUDA_BINDINGS_H

#include <stddef.h>

typedef struct CUstream_st *MtcStream;
typedef struct CUevent_st *MtcEvent;

enum {
  MTC_TO_DEVICE = 1,
  MTC_TO_HOST = 2,
  MTC_EVENT_DISABLE_TIMING = 2,
  MTC_CAPABILITY_MAJOR = 75,
  MTC_CAPABILITY_MINOR = 76,
};

typedef struct {
  const char *(*GetErrorString)(int);
  int (*RuntimeGetVersion)(int *);
  int (*DriverGetVersion)(int *);
  int (*GetDeviceCount)(int *);
  int (*DeviceGetAttribute)(int *, int, int);
  int (*GetDevice)(int *);
  int (*SetDevice)(int);
  int (*StreamCreate)(MtcStream *);
  int (*StreamDestroy)(MtcStream);
  int (*StreamSynchronize)(MtcStream);
  int (*Malloc)(void **, size_t);
  int (*Free)(void *);
  int (*MallocHost)(void **, size_t);
  int (*FreeHost)(void *);
  int (*Memcpy)(void *, const void *, size_t, int);
  int (*MemcpyAsync)(void *, const void *, size_t, int, MtcStream);
  int (*EventCreateWithFlags)(MtcEvent *, unsigned);
  int (*EventDestroy)(MtcEvent);
  int (*EventRecord)(MtcEvent, MtcStream);
  int (*EventSynchronize)(MtcEvent);
} MtcCudaApi;

#endif
