// SPDX-License-Identifier: Apache-2.0
// The stable C ABI keeps the C++ runtime and SDK optional for MoonBit users.
#include "session.hpp"
#include <NvInferPlugin.h>
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <mutex>
#include <set>

namespace mtc {
Logger logger;
thread_local std::string Logger::error;

void Logger::log(Severity severity, const char *message) noexcept {
  if (severity > Severity::kERROR || !message)
    return;
  try {
    if (error.size() < 3000) {
      if (!error.empty())
        error += '\n';
      error += message;
    }
  } catch (...) {
    // Never propagate an allocation error into the SDK's logger callback.
  }
}

Bytes read_file(const std::string &path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  require(file.good(), "cannot open " + path);
  const auto size = file.tellg();
  require(size > 0, "empty or unreadable file: " + path);
  Bytes bytes(static_cast<size_t>(size));
  file.seekg(0);
  require(file.read(reinterpret_cast<char *>(bytes.data()), size).good(),
          "short read: " + path);
  return bytes;
}

static void load_plugins(const Json &config) {
  static const bool loaded = initLibNvInferPlugins(&logger, "");
  require(loaded, "failed to register TensorRT plugins");
  // Deserialized engines may retain plugin creator pointers. Keep the
  // libraries registered until process exit, just like the SDK registry.
  static std::mutex mutex;
  static std::set<std::string> libraries;
  std::lock_guard<std::mutex> lock(mutex);
  for (const auto &item : config.at("plugins")) {
    const auto path = item.get<std::string>();
    if (libraries.count(path))
      continue;
    if (!dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL))
      throw std::runtime_error(std::string("TensorRT plugin: ") + dlerror());
    libraries.insert(path);
  }
}

void Session::init(const Json &cfg, MtcTrtView source, MtcTrtViews samples) {
  const std::string action = cfg.at("action");
  if (action == "runtime") {
    int count{}, driver{}, runtime_version{};
    cuda_check(cudaGetDeviceCount(&count), "enumerate CUDA devices");
    cuda_check(cudaDriverGetVersion(&driver), "get CUDA driver version");
    cuda_check(cudaRuntimeGetVersion(&runtime_version),
               "get CUDA runtime version");
    auto devices = Json::array();
    for (int i = 0; i < count; ++i) {
      cudaDeviceProp prop{};
      cuda_check(cudaGetDeviceProperties(&prop, i),
                 "get CUDA device properties");
      devices.push_back(
          {{"id", i},
           {"name", prop.name},
           {"memory_bytes", prop.totalGlobalMem},
           {"compute_capability",
            std::to_string(prop.major) + "." + std::to_string(prop.minor)}});
    }
    info = Json{{"tensorrt", getInferLibVersion()},
                {"sdk", NV_TENSORRT_VERSION},
                {"cuda_driver", driver},
                {"cuda_runtime", runtime_version},
                {"devices", devices}}
               .dump();
    return;
  }
  load_plugins(cfg);
  if (action == "build" || action == "capability" || action == "network") {
    build(cfg, source, samples);
  } else if (action == "load" || action == "inspect") {
    load(cfg, source);
  } else {
    throw std::runtime_error("unknown TensorRT action");
  }
}

MtcTrtView Session::get(int item, int index) {
  switch (item) {
  case MTC_TRT_INFO:
    return {info.data(), info.size()};
  case MTC_TRT_MEMORY_STATS: {
    require(context != nullptr, "no active TensorRT context");
    auto stats = activations.stats(true);
    stats["debug_tensor_bytes"] = capture.bytes();
    stats["channel_staging_bytes"] = channels.staging_bytes();
    activation_stats = stats.dump();
    return {activation_stats.data(), activation_stats.size()};
  }
  case MTC_TRT_ENGINE:
    require(plan != nullptr, "no serialized engine");
    return {plan->data(), plan->size()};
  case MTC_TRT_TIMING_CACHE:
    if (!timing)
      return {};
    return {timing->data(), timing->size()};
  case MTC_TRT_CALIBRATION_CACHE:
    return {calibration_cache.data(), calibration_cache.size()};
  case MTC_TRT_LAYERS:
    if (layers.empty()) {
      require(engine != nullptr, "no engine to inspect");
      std::unique_ptr<nvinfer1::IEngineInspector> inspector(
          engine->createEngineInspector());
      require(inspector != nullptr, "cannot create engine inspector");
      const auto *text = inspector->getEngineInformation(
          nvinfer1::LayerInformationFormat::kJSON);
      require(text != nullptr, "cannot inspect engine");
      layers = text;
    }
    return {layers.data(), layers.size()};
  case MTC_TRT_DEBUG_OUTPUTS:
    require(complete, "no completed inference");
    return capture.metadata();
  case MTC_TRT_OUTPUT:
  case MTC_TRT_DIMS: {
    require(complete, "no completed inference");
    require(index >= 0, "negative TensorRT output index");
    if (static_cast<size_t>(index) >= outputs.size()) {
      const auto &value =
          capture.at(static_cast<size_t>(index) - outputs.size());
      if (item == MTC_TRT_DIMS)
        return {value.shape.data(), value.shape.size() * sizeof(int32_t)};
      return {value.data.data(), value.data.size()};
    }
    const Buffer &out = *outputs.at(index);
    if (item == MTC_TRT_DIMS)
      return {out.extents.data(), out.extents.size() * sizeof(int32_t)};
    return {out.deferred ? nullptr : out.host(), out.length};
  }
  default:
    throw std::runtime_error("unknown TensorRT result item");
  }
}

template <class F> static void checked(MtcTrtStatus *status, F f) noexcept {
  status->message[0] = '\0';
  Logger::error.clear();
  try {
    f();
  } catch (const std::exception &e) {
    std::snprintf(status->message, sizeof(status->message), "TensorRT: %s%s%s",
                  e.what(), Logger::error.empty() ? "" : "\n",
                  Logger::error.c_str());
  } catch (...) {
    std::snprintf(status->message, sizeof(status->message),
                  "unknown TensorRT failure");
  }
}

static void *create(const char *options, MtcTrtView source, MtcTrtViews samples,
                    MtcTrtStatus *status) noexcept {
  Session *out = nullptr;
  checked(status, [&] {
    const auto cfg = Json::parse(options);
    const int index = cfg.at("device");
    Device guard(index);
    auto session = std::make_unique<Session>(index);
    session->init(cfg, source, samples);
    out = session.release();
  });
  return out;
}

static void destroy(void *raw) noexcept {
  auto *session = static_cast<Session *>(raw);
  if (!session)
    return;
  int previous{};
  const bool restore = cudaGetDevice(&previous) == cudaSuccess;
  cudaSetDevice(session->device);
  delete session;
  if (restore)
    cudaSetDevice(previous);
}

static void bind(void *raw, int32_t index, const int32_t *dims, size_t n,
                 MtcTrtView data, int32_t narrow,
                 MtcTrtStatus *status) noexcept {
  auto &session = *static_cast<Session *>(raw);
  checked(status, [&] {
    Device guard(session.device);
    session.bind(index, dims, n, data, narrow != 0);
  });
}
static void run(void *raw, MtcTrtStatus *status) noexcept {
  auto &session = *static_cast<Session *>(raw);
  checked(status, [&] {
    Device guard(session.device);
    session.run();
  });
}
static MtcTrtView fetch(void *raw, int32_t item, int32_t index,
                        MtcTrtStatus *status) noexcept {
  MtcTrtView result{};
  checked(status, [&] {
    auto &session = *static_cast<Session *>(raw);
    if (item == MTC_TRT_LAYERS) {
      Device guard(session.device);
      result = session.get(item, index);
    } else {
      result = session.get(item, index);
    }
  });
  return result;
}

static void download(void *raw, int32_t index, void *dest, size_t bytes,
                     int32_t widen, MtcTrtStatus *status) noexcept {
  auto &session = *static_cast<Session *>(raw);
  checked(status, [&] {
    Device guard(session.device);
    session.download(index, dest, bytes, widen != 0);
  });
}
} // namespace mtc

extern "C" __attribute__((visibility("default"))) const MtcTrtApi *
mtc_trt_get_api(uint32_t abi) {
  static const MtcTrtApi api{mtc::create, mtc::destroy, mtc::bind,
                             mtc::run,    mtc::fetch,   mtc::download};
  return abi == MTC_TRT_ABI ? &api : nullptr;
}
