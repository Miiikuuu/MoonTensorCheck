// SPDX-License-Identifier: Apache-2.0
// Exercise allocation, error and lifetime paths under ASan/UBSan.
#include "../../backend/ascend/acl.c"
#include <assert.h>

extern int fake_acl_live(void);
extern int fake_acl_allocations(void);
extern int fake_acl_active(void);
extern void fake_acl_fail(const char *, int);
extern aclError aclInit(const char *);
extern aclError aclFinalize(void);
extern aclError aclrtCreateContext(aclrtContext *, int32_t);
extern aclError aclrtGetCurrentContext(aclrtContext *);
extern aclError aclrtDestroyContext(aclrtContext);

_Noreturn void moonbit_panic(void) { abort(); }

static Session *open_session(const char *library) {
  Session *s =
      mtc_acl_open((moonbit_bytes_t)library, (moonbit_bytes_t) "test.om", 1);
  if (s->status.message[0])
    return s;
  for (int out = 0; out <= 1; ++out) {
    int n = mtc_acl_count(s, out);
    assert(n == 1 + out);
    for (int i = 0; i < n; ++i) {
      int32_t *data = mtc_acl_spec(s, out, i);
      assert(Moonbit_array_length(data) >= 4 && data[0] == 0 && data[1] == 2);
      moonbit_decref(data);
    }
  }
  return s;
}

static void close_session(Session *s) {
  mtc_acl_close(s);
  mtc_acl_close(s);
  moonbit_decref(s);
}

static void **run(Session *s, int size, int batch) {
  float data[8] = {-1, 0, 2.5f, -4, 3, 1, 2, 4};
  assert(size >= 0 && (size_t)size <= sizeof(data));
  void **feed = moonbit_make_ref_array_raw(1);
  feed[0] = moonbit_make_bytes_raw(size);
  memcpy(feed[0], data, (size_t)size);
  void **result = mtc_acl_infer(s, (moonbit_bytes_t *)feed, batch);
  moonbit_decref(feed);
  return result;
}

static void **infer(Session *s, int size) { return run(s, size, 0); }

static void batches(const char *library) {
  assert(setenv("MTC_FAKE_ACL_CASE", "batch", 1) == 0);
  Session *s = open_session(library);
  assert(!s->status.message[0] && s->control == 0 && s->max_batch == 4);
  int before = fake_acl_allocations();
  const int sizes[] = {1, 2, 4, 1, 2};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
    int n = sizes[i];
    void **out = run(s, n * 8, n);
    assert(!s->status.message[0] && Moonbit_array_length(out) == 2);
    for (int j = 0; j < 2; ++j) {
      int32_t *shape = mtc_acl_shape(s, j);
      assert(Moonbit_array_length(shape) == 2 - j && shape[0] == n);
      assert(Moonbit_array_length(out[j]) == n * (j ? 4 : 8));
      moonbit_decref(shape);
    }
    moonbit_decref(out);
  }
  // One control buffer, one user input, two outputs across all five calls.
  assert(fake_acl_allocations() == before + 4);
  close_session(s);
  const char *failures[] = {"set-batch", "output-shape", "download"};
  for (size_t i = 0; i < sizeof(failures) / sizeof(failures[0]); ++i) {
    s = open_session(library);
    fake_acl_fail(failures[i], i == 0 ? 0 : 1);
    moonbit_decref(run(s, 8, 1));
    assert(s->status.message[0]);
    close_session(s);
  }
  assert(setenv("MTC_FAKE_ACL_CASE", "bad-output", 1) == 0);
  s = open_session(library);
  moonbit_decref(run(s, 8, 1));
  assert(strstr(s->status.message, "invalid dynamic OM output size"));
  close_session(s);
  assert(unsetenv("MTC_FAKE_ACL_CASE") == 0);
  assert(!fake_acl_active() && !fake_acl_live());
}

static void lost_context(const char *library) {
  assert(setenv("MTC_FAKE_ACL_CASE", "lost", 1) == 0);
  Session *s = open_session(library);
  moonbit_decref(infer(s, 16));
  assert(!s->status.message[0]);
  fake_acl_fail("query", 0);
  close_session(s);
  assert(unsetenv("MTC_FAKE_ACL_CASE") == 0);
  assert(!fake_acl_active() && !fake_acl_live());
}

static void ownership(const char *library, int borrowed) {
  aclrtContext caller = NULL, current = NULL;
  if (borrowed) {
    assert(!aclInit(NULL));
    assert(!aclrtCreateContext(&caller, 0));
  }
  Session *a = open_session(library);
  Session *b = open_session(library);
  assert(!a->status.message[0] && !b->status.message[0]);
  int before = fake_acl_allocations();
  void **outputs = infer(a, 16);
  assert(Moonbit_array_length(outputs) == 2);
  for (int i = 0; i < 4; ++i) {
    void **other = infer(a, 16);
    assert(other[0] != outputs[0]);
    moonbit_decref(other);
  }
  assert(fake_acl_allocations() == before + 3);
  close_session(a);
  assert(fake_acl_active());
  moonbit_decref(infer(b, 16));
  assert(!b->status.message[0]);
  // Last-session finalization must also work through the MoonBit finalizer.
  moonbit_decref(b);
  float values[4];
  memcpy(values, outputs[0], sizeof(values));
  assert(values[0] == 0.125f && values[2] == 2.625f);
  moonbit_decref(outputs);
  if (borrowed) {
    assert(fake_acl_active());
    assert(!aclrtGetCurrentContext(&current) && current == caller);
    assert(!aclrtDestroyContext(caller));
    assert(!aclFinalize());
  }
  assert(!fake_acl_active() && !fake_acl_live());
}

static void reject(const char *library, const char *fault, int after) {
  if (fault)
    fake_acl_fail(fault, after);
  Session *s = open_session(library);
  if (!s->status.message[0])
    moonbit_decref(infer(s, fault ? 16 : 12));
  assert(s->status.message[0]);
  close_session(s);
  assert(!fake_acl_active() && !fake_acl_live());
}

int main(int argc, char **argv) {
  assert(argc == 2);
  const char *library = argv[1];
  const char *errors[] = {"init", "context", "load",    "desc",
                          "read", "dataset", "malloc",  "buffer",
                          "add",  "upload",  "execute", "download"};
  ownership(library, 0);
  ownership(library, 1);
  batches(library);
  lost_context(library);
  for (size_t i = 0; i < sizeof(errors) / sizeof(errors[0]); ++i)
    reject(library, errors[i], 0);
  reject(library, "dataset", 1);
  reject(library, "malloc", 2);
  reject(library, "buffer", 2);
  reject(library, "add", 2);
  reject(library, "download", 1);
  reject(library, NULL, 0);
  ownership(library, 0);
  return 0;
}
