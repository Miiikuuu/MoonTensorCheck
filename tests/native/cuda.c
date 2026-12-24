// SPDX-License-Identifier: Apache-2.0
// Use the exact stub declarations (including the opaque MoonBit handles).
#include "../../cuda/runtime.c"
#include <assert.h>
#include <limits.h>

extern int mtc_mock_allocations(void);
extern int mtc_mock_pending(void);
extern int mtc_mock_device(void);
extern void mtc_mock_fail(const char *name);

static void expect(Handle *h, const char *reason) {
  moonbit_bytes_t message = mtc_cuda_message(h);
  int n = Moonbit_array_length(message);
  if (reason) {
    char text[513];
    assert(n > 0 && n < (int)sizeof(text));
    memcpy(text, message, (size_t)n);
    text[n] = 0;
    assert(strstr(text, reason));
  } else {
    assert(!n);
  }
  moonbit_decref(message);
  assert(mtc_mock_device() == 0);
}

static void close_handle(Handle *h) {
  mtc_cuda_release(h);
  mtc_cuda_release(h);
  expect(h, NULL);
  moonbit_decref(h);
}

static void matches(moonbit_bytes_t bytes, const char *expected, int count) {
  assert((int)Moonbit_array_length(bytes) == count);
  if (count)
    assert(!memcmp(bytes, expected, (size_t)count));
  moonbit_decref(bytes);
}

static Handle *open_device(const char *library, int device) {
  int n = (int)strlen(library) + 1;
  moonbit_bytes_t path = moonbit_make_bytes_raw(n);
  memcpy(path, library, (size_t)n);
  Handle *h = mtc_cuda_open(path, device);
  moonbit_decref(path);
  return h;
}

static void delayed(const char *library, int discard) {
  Handle *dev = open_device(library, 1);
  expect(dev, NULL);
  assert(mtc_cuda_query(dev, 2) == 2);
  Handle *s = mtc_cuda_stream(dev, 8);
  Handle *a = mtc_cuda_allocate(dev, 8);
  assert(mtc_cuda_pointer(a) && mtc_cuda_pointer(s));
  expect(s, NULL);
  expect(a, NULL);
  close_handle(dev);

  moonbit_bytes_t bytes = moonbit_make_bytes_raw(8);
  memcpy(bytes, "abcd1234", 8);
  Handle *u = mtc_cuda_enqueue(s, a, 0, 8, bytes, 1);
  Handle *d = mtc_cuda_enqueue(s, a, 2, 4, bytes, 0);
  expect(u, NULL);
  expect(d, NULL);
  memset(bytes, 0, 8);
  moonbit_decref(bytes);
  // Destroying both parents must not free the active buffers.
  close_handle(a);
  close_handle(s);
  assert(mtc_mock_pending() == 2);
  if (discard) {
    moonbit_decref(d); // Finalizer must wait for the read and previous write.
    moonbit_decref(u);
  } else {
    matches(mtc_cuda_finish(u, 0), NULL, 0);
    assert(mtc_mock_pending() == 1);
    matches(mtc_cuda_finish(d, 1), "cd12", 4);
    expect(d, NULL);
    matches(mtc_cuda_finish(d, 1), NULL, 0);
    expect(d, "closed");
    close_handle(u);
    close_handle(d);
  }
  assert(!mtc_mock_pending() && !mtc_mock_allocations());
}

static void failures(const char *library) {
  Handle *dev = open_device(library, 1);
  expect(dev, NULL);
  const char *alloc_errors[] = {"cudaGetDevice", "cudaSetDevice", "cudaMalloc",
                                NULL};
  for (int i = 0; alloc_errors[i]; i++) {
    mtc_mock_fail(alloc_errors[i]);
    Handle *bad = mtc_cuda_allocate(dev, 4);
    expect(bad, alloc_errors[i]);
    close_handle(bad);
    assert(!mtc_mock_allocations());
  }
  mtc_mock_fail("cudaStreamCreate");
  Handle *invalid_stream = mtc_cuda_stream(dev, 8);
  expect(invalid_stream, "cudaStreamCreate");
  close_handle(invalid_stream);

  Handle *s = mtc_cuda_stream(dev, 8);
  Handle *a = mtc_cuda_allocate(dev, 8);
  int baseline = mtc_mock_allocations();
  moonbit_bytes_t bytes = moonbit_make_bytes(8, 42);
  mtc_cuda_upload(a, bytes);
  expect(a, NULL);
  matches(mtc_cuda_download(a, 4, 4), "****", 4);
  matches(mtc_cuda_download(a, INT_MAX, 2), NULL, 0);
  expect(a, "exceeds");
  matches(mtc_cuda_download(a, -1, 2), NULL, 0);
  expect(a, "exceeds");
  mtc_mock_fail("cudaMemcpy");
  matches(mtc_cuda_download(a, 0, 2), "\0\0", 2);
  expect(a, "cudaMemcpy");
  const char *queue_errors[] = {"cudaMallocHost", "cudaEventCreateWithFlags",
                                "cudaMemcpyAsync", "cudaEventRecord", NULL};
  for (int i = 0; queue_errors[i]; i++) {
    mtc_mock_fail(queue_errors[i]);
    Handle *bad = mtc_cuda_enqueue(s, a, 0, 8, bytes, 1);
    expect(bad, queue_errors[i]);
    close_handle(bad);
    assert(mtc_mock_allocations() == baseline && !mtc_mock_pending());
  }
  Handle *read = mtc_cuda_enqueue(s, a, 0, 8, bytes, 0);
  mtc_mock_fail("cudaEventSynchronize");
  matches(mtc_cuda_finish(read, 1), NULL, 0);
  expect(read, "cudaEventSynchronize");
  close_handle(read);
  assert(mtc_mock_allocations() == baseline && !mtc_mock_pending());

  Handle *bad_size = mtc_cuda_enqueue(s, a, 0, 4, bytes, 1);
  expect(bad_size, "length");
  close_handle(bad_size);
  Handle *other = open_device(library, 0);
  Handle *foreign = mtc_cuda_stream(other, 8);
  Handle *mixed = mtc_cuda_enqueue(foreign, a, 0, 8, bytes, 1);
  expect(mixed, "same device");
  close_handle(mixed);
  close_handle(foreign);
  close_handle(other);
  mtc_cuda_sync(s);
  expect(s, NULL);
  mtc_cuda_release(s);
  mtc_cuda_sync(s);
  expect(s, "closed");
  close_handle(s);
  mtc_cuda_release(a);
  mtc_cuda_upload(a, bytes);
  expect(a, "closed");
  close_handle(a);
  moonbit_decref(bytes);
  close_handle(dev);
  assert(!mtc_mock_allocations() && !mtc_mock_pending());
}

static void reuse(const char *library, int limit) {
  Handle *dev = open_device(library, 1);
  Handle *s = mtc_cuda_stream(dev, limit);
  Handle *a = mtc_cuda_allocate(dev, 16);
  assert(mtc_cuda_pinned(s) == 0);
  int sizes[] = {4, 8, 4, 16, 8};
  uint64_t capacity = 0;
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    int n = sizes[i];
    moonbit_bytes_t one = moonbit_make_bytes(n, 65);
    moonbit_bytes_t two = moonbit_make_bytes(n, 66);
    Handle *u1 = mtc_cuda_enqueue(s, a, 0, n, one, 1);
    Handle *d1 = mtc_cuda_enqueue(s, a, 0, n, one, 0);
    Handle *u2 = mtc_cuda_enqueue(s, a, 0, n, two, 1);
    Handle *d2 = mtc_cuda_enqueue(s, a, 0, n, two, 0);
    moonbit_decref(one);
    moonbit_decref(two);
    if (n <= limit && n > (int)capacity)
      capacity = n;
    assert(mtc_cuda_pinned(s) == 2 * capacity);
    assert(mtc_mock_pending() == 4);
    matches(mtc_cuda_finish(d2, 1), "BBBBBBBBBBBBBBBB", n);
    matches(mtc_cuda_finish(d1, 1), "AAAAAAAAAAAAAAAA", n);
    close_handle(u1);
    close_handle(u2);
    close_handle(d1);
    close_handle(d2);
    assert(mtc_cuda_pinned(s) == 2 * capacity);
    assert(!mtc_mock_pending());
    expect(s, NULL);
  }
  mtc_cuda_release(s);
  assert(mtc_cuda_pinned(s) == 0);
  close_handle(s);
  close_handle(a);
  close_handle(dev);
  assert(!mtc_mock_allocations());
}

static void pageable_failure(const char *library) {
  Handle *dev = open_device(library, 1);
  Handle *s = mtc_cuda_stream(dev, 0);
  Handle *a = mtc_cuda_allocate(dev, 4);
  const char *errors[] = {"cudaEventCreateWithFlags", "cudaMemcpyAsync",
                          "cudaEventRecord", NULL};
  for (int i = 0; errors[i]; i++) {
    for (int up = 0; up <= 1; up++) {
      moonbit_bytes_t bytes = moonbit_make_bytes(4, 17);
      mtc_mock_fail(errors[i]);
      Handle *bad = mtc_cuda_enqueue(s, a, 0, 4, bytes, up);
      moonbit_decref(bytes);
      expect(bad, errors[i]);
      close_handle(bad);
      assert(!mtc_cuda_pinned(s) && !mtc_mock_pending());
    }
  }
  close_handle(s);
  close_handle(a);
  close_handle(dev);
  assert(!mtc_mock_allocations());
}

int main(int argc, char **argv) {
  assert(argc == 2);
  Handle *bad = open_device(argv[1], 2);
  expect(bad, "not visible");
  close_handle(bad);
  Handle *device = open_device(argv[1], 1);
  Handle *empty = mtc_cuda_allocate(device, 0);
  assert(!mtc_cuda_pointer(empty));
  matches(mtc_cuda_download(empty, 0, 0), NULL, 0);
  expect(empty, NULL);
  close_handle(empty);
  close_handle(device);
  for (int i = 0; i < 16; ++i) {
    delayed(argv[1], 0);
    delayed(argv[1], 1);
    failures(argv[1]);
    reuse(argv[1], 8);
    reuse(argv[1], 0);
    pageable_failure(argv[1]);
  }
  puts("CUDA transfer ordering, device restoration and cleanup passed");
  return 0;
}

_Noreturn void moonbit_panic(void) { abort(); }
