// SPDX-License-Identifier: Apache-2.0
// Keep TensorRT's Python callbacks inside a compatible pybind11 call scope.
// In particular, serialization converts temporary PluginFieldCollections.
// Calling the builder via ctypes alone loses their lifetime context.
#include "../module_loader.h"
#include <cstring>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace {

void check(const MtcTrtStatus &status) {
  if (status.message[0])
    throw std::runtime_error(status.message);
}

MtcTrtView borrow(const py::array &data) {
  if (!(data.flags() & py::array::c_style) || data.nbytes() > INT32_MAX)
    throw std::runtime_error("invalid TensorRT input layout or size");
  return {data.data(), static_cast<size_t>(data.nbytes())};
}

class Session {
  std::unique_ptr<void, int (*)(void *)> library{nullptr, dlclose};
  const MtcTrtApi *api;
  void *handle{};

  MtcTrtView get(int item, int index = 0) const {
    MtcTrtStatus status{};
    auto result = api->get(handle, item, index, &status);
    check(status);
    if (result.size > INT32_MAX ||
        (item != MTC_TRT_OUTPUT && result.size && !result.data))
      throw std::runtime_error("invalid TensorRT output size or buffer");
    return result;
  }

public:
  Session(const std::string &path, const std::string &options,
          const py::list &attachments) {
    if (attachments.empty())
      throw std::runtime_error("expected a TensorRT source attachment");
    std::vector<MtcTrtView> blobs;
    for (auto value : attachments) {
      // Borrow only existing arrays kept alive by the attachments list.
      if (!py::isinstance<py::array>(value))
        throw std::runtime_error("expected packed TensorRT attachments");
      blobs.push_back(borrow(py::reinterpret_borrow<py::array>(value)));
    }
    MtcTrtStatus status{};
    void *lib{};
    api = mtc_trt_load(path.c_str(), &lib, &status);
    check(status);
    library.reset(lib);
    // TensorRT may enter Python on builder threads while the caller waits.
    py::gil_scoped_release release;
    handle = api->create(options.c_str(), blobs.front(),
                         {blobs.data() + 1, blobs.size() - 1}, &status);
    check(status);
    if (!handle)
      throw std::runtime_error("empty TensorRT session");
  }

  ~Session() {
    py::gil_scoped_release release;
    api->destroy(handle);
  }

  py::bytes debug_outputs() const {
    const auto data = get(MTC_TRT_DEBUG_OUTPUTS);
    if (!data.size)
      return py::bytes();
    return py::bytes(static_cast<const char *>(data.data), data.size);
  }

  py::bytes memory_stats() const {
    const auto data = get(MTC_TRT_MEMORY_STATS);
    return py::bytes(static_cast<const char *>(data.data), data.size);
  }

  py::bytes metadata(bool layers) const {
    const auto data = get(layers ? MTC_TRT_LAYERS : MTC_TRT_INFO);
    return py::bytes(static_cast<const char *>(data.data), data.size);
  }

  py::array_t<uint8_t> artifact(int item) {
    if (item != MTC_TRT_ENGINE && item != MTC_TRT_TIMING_CACHE &&
        item != MTC_TRT_CALIBRATION_CACHE)
      throw std::runtime_error("invalid TensorRT build artifact");
    const auto view = get(item);
    if (!view.size)
      return py::array_t<uint8_t>(0);
    // A completed build never mutates its artifacts. The NumPy base object
    // retains this session until the worker has finished sending the frame.
    py::array_t<uint8_t> data(
        view.size, static_cast<const uint8_t *>(view.data),
        py::cast(this, py::return_value_policy::reference));
    data.attr("setflags")(false);
    return data;
  }

  void bind(int index, const py::array &input) {
    const auto bytes = borrow(input);
    std::vector<int32_t> dims;
    for (py::ssize_t i = 0; i < input.ndim(); ++i) {
      if (input.shape(i) > INT32_MAX)
        throw std::runtime_error("invalid TensorRT input dimension");
      dims.push_back(static_cast<int32_t>(input.shape(i)));
    }
    MtcTrtStatus status{};
    py::gil_scoped_release release;
    api->bind(handle, index, dims.data(), dims.size(), bytes, 0, &status);
    check(status);
  }

  void execute() {
    MtcTrtStatus status{};
    py::gil_scoped_release release;
    api->execute(handle, &status);
    check(status);
  }

  py::tuple shape(int index) const {
    const auto dims = get(MTC_TRT_DIMS, index);
    if (dims.size % sizeof(int32_t))
      throw std::runtime_error("invalid TensorRT output dimensions");
    const auto *values = static_cast<const int32_t *>(dims.data);
    py::tuple shape(dims.size / sizeof(int32_t));
    for (size_t i = 0; i < shape.size(); ++i)
      shape[i] = values[i];
    return shape;
  }

  void copy(int index, py::array &dest) {
    const auto view = get(MTC_TRT_OUTPUT, index);
    if (borrow(dest).size != view.size)
      throw std::runtime_error("invalid TensorRT output byte count");
    if (!view.size)
      return;
    void *target = dest.mutable_data();
    py::gil_scoped_release release;
    if (view.data) {
      std::memcpy(target, view.data, view.size);
    } else {
      MtcTrtStatus status{};
      api->download(handle, index, target, view.size, 0, &status);
      check(status);
    }
  }
};
} // namespace

PYBIND11_MODULE(_mtc_trt_plugins, m) {
  m.attr("ENGINE") = int(MTC_TRT_ENGINE);
  m.attr("TIMING") = int(MTC_TRT_TIMING_CACHE);
  m.attr("CALIBRATION") = int(MTC_TRT_CALIBRATION_CACHE);
  py::class_<Session>(m, "Session")
      .def(py::init<const std::string &, const std::string &,
                    const py::list &>())
      .def("metadata", &Session::metadata)
      .def("memory_stats", &Session::memory_stats)
      .def("debug_outputs", &Session::debug_outputs)
      .def("artifact", &Session::artifact)
      .def("bind", &Session::bind)
      .def("execute", &Session::execute)
      .def("shape", &Session::shape)
      .def("copy", &Session::copy);
}
