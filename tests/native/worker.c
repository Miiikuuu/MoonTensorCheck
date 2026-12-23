// SPDX-License-Identifier: Apache-2.0
// Exercise the worker transport without importing third-party packages.
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <errno.h>
#include <moonbit.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct Worker Worker;
extern Worker *mtc_worker_open(moonbit_bytes_t, moonbit_bytes_t, int32_t);
extern void mtc_worker_close(void *);
extern void mtc_worker_begin(Worker *);
extern int32_t mtc_worker_write(Worker *, moonbit_bytes_t);
extern moonbit_bytes_t mtc_worker_read(Worker *, int32_t);
extern moonbit_bytes_t mtc_worker_error(Worker *);
extern int32_t mtc_worker_put_floats(Worker *, double *, int32_t);
extern double *mtc_worker_get_floats(Worker *, int32_t, int32_t);
extern int32_t mtc_worker_put_bytes(Worker *, moonbit_bytes_t);
extern moonbit_bytes_t mtc_worker_get_bytes(Worker *, int32_t);

static moonbit_bytes_t arg(const char *input) {
  size_t n = strlen(input) + 1;
  moonbit_bytes_t result = moonbit_make_bytes_raw((int32_t)n);
  memcpy(result, input, n);
  return result;
}

static Worker *start(const char *exe, const char *code, int32_t timeout) {
  moonbit_bytes_t python = arg(exe);
  moonbit_bytes_t script = arg(code);
  Worker *worker = mtc_worker_open(python, script, timeout);
  moonbit_decref(python);
  moonbit_decref(script);
  mtc_worker_begin(worker);
  return worker;
}

static void check_error(Worker *w, const char *text) {
  moonbit_bytes_t message = mtc_worker_error(w);
  size_t len = (size_t)Moonbit_array_length(message);
  if (text) {
    assert(len >= strlen(text));
    char copy[513];
    assert(len < sizeof(copy));
    memcpy(copy, message, len);
    copy[len] = 0;
    assert(strstr(copy, text));
  } else
    assert(len == 0);
  moonbit_decref(message);
}

static void finished(Worker *w) {
  mtc_worker_close(w);
  mtc_worker_close(w);
  moonbit_decref(w);
  // This harness owns all its children. Every explicit or failed close
  // must reap the interpreter, with neither live children nor zombies.
  assert(waitpid(-1, NULL, WNOHANG) == -1 && errno == ECHILD);
}

static void fault(const char *code, int32_t expected, const char *reason,
                  int timeout) {
  Worker *w = start("python3", code, timeout);
  check_error(w, NULL);
  moonbit_bytes_t result = mtc_worker_read(w, expected);
  check_error(w, reason);
  moonbit_decref(result);
  finished(w);
}

static void tensors(const char *mode) {
  assert(setenv("MTC_WORKER_SHM", mode, 1) == 0);
  Worker *w = start("python3",
                    "import socket,struct,mmap,sys\n"
                    "s=socket.socket(fileno=3)\n"
                    "mem=mmap.mmap(4,0) if sys.argv[1]=='shared' else None\n"
                    "with s.makefile('rb') as f:\n"
                    " while head:=f.read(4):\n"
                    "  n=struct.unpack('<I',head)[0]\n"
                    "  if n & 2**31:\n"
                    "   n-=2**31\n"
                    "   split=len(mem)//2\n"
                    "   mem[split:split+n]=mem[:n]\n"
                    "   s.sendall(head)\n"
                    "  else:\n"
                    "   s.sendall(head+f.read(n))\n",
                    5000);
  check_error(w, NULL);
  const int32_t sizes[] = {0, 3, 8191, 8192, 8193, 16384, 16385, 1000001};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    int32_t n = sizes[i];
    double *input = moonbit_make_double_array_raw(n);
    for (int32_t k = 0; k < n; k++)
      input[k] = (k % 133 - 37) / 17.0;
    for (int wide = 0; wide <= 1; wide++) {
      mtc_worker_begin(w);
      assert(mtc_worker_put_floats(w, input, wide));
      double *result = mtc_worker_get_floats(w, n, wide);
      check_error(w, NULL);
      assert(Moonbit_array_length(result) == n);
      for (int32_t k = 0; k < n; k++)
        assert(result[k] == (wide ? input[k] : (double)(float)input[k]));
      moonbit_decref(result);
    }
    moonbit_decref(input);
  }
  // Both ends must fall back to the socket beyond the shared capacity.
  moonbit_bytes_t previous = NULL;
  for (int i = 0; i < 3; i++) {
    int32_t n = i == 2 ? (16 << 20) + 1 : 65539;
    mtc_worker_begin(w);
    moonbit_bytes_t src = moonbit_make_bytes(n, i);
    assert(mtc_worker_put_bytes(w, src));
    moonbit_bytes_t copy = mtc_worker_get_bytes(w, n);
    check_error(w, NULL);
    assert(Moonbit_array_length(copy) == n && !memcmp(src, copy, (size_t)n));
    moonbit_decref(src);
    if (previous) {
      assert(previous[42] == i - 1);
      moonbit_decref(previous);
    }
    previous = copy;
  }
  finished(w);
  assert(previous[42] == 2);
  moonbit_decref(previous);
}

int main(void) {
  tensors("0");
  tensors("1");
  Worker *w = start("python3",
                    "import socket,struct\n"
                    "s=socket.socket(fileno=3)\n"
                    "with s.makefile('rb') as f:\n"
                    " while head:=f.read(4):\n"
                    "  n=struct.unpack('<I',head)[0]\n"
                    "  s.sendall(head+f.read(n))\n",
                    3000);
  check_error(w, NULL);
  int32_t sizes[] = {0, 1, 3, 78, 1048577, 6400017, 7};
  for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
    mtc_worker_begin(w);
    int32_t n = sizes[i];
    moonbit_bytes_t data = moonbit_make_bytes_raw(n);
    for (int32_t j = 0; j < n; j++)
      data[j] = (uint8_t)(j % 233);
    assert(mtc_worker_write(w, data) == 1);
    moonbit_bytes_t response = mtc_worker_read(w, n);
    check_error(w, NULL);
    assert(Moonbit_array_length(response) == n);
    assert(memcmp(data, response, (size_t)n) == 0);
    moonbit_decref(data);
    moonbit_decref(response);
  }
  finished(w);
  fault("import time; time.sleep(30)", -1, "timed out", 25);
  w = start("python3",
            "import os,struct;os.write(3,struct.pack('<I',0x81000001))", 3000);
  moonbit_bytes_t bad = mtc_worker_get_bytes(w, 16777217);
  check_error(w, "shared tensor span");
  moonbit_decref(bad);
  finished(w);
  fault("raise SystemExit(1)", -1, "exited", 2000);
  fault("import os;os.write(3,b'\\xff'*4)", -1, "length", 2000);
  fault("import os;os.write(3,b'\\x04\\0\\0\\0x')", 4, "exited", 2000);
  fault("import os;os.write(3,b'\\x08\\0\\0\\0')", 2, "length", 2000);
  w = start("/no/such/mtc-test-python", "pass", 1000);
  check_error(w, "could not start");
  finished(w);
  w = start("python3", "import os;os.close(3)", 3000);
  moonbit_bytes_t large = moonbit_make_bytes(1048576, 0);
  assert(mtc_worker_write(w, large) == 0);
  moonbit_decref(large);
  check_error(w, "I/O failed");
  finished(w);
  w = start("python3", "import os;os.read(3,1)", 2000);
  moonbit_decref(w);
  assert(waitpid(-1, NULL, WNOHANG) == -1 && errno == ECHILD);
  puts("Worker frames, timeout, early exit and process cleanup passed");
}

_Noreturn void moonbit_panic(void) { abort(); }
