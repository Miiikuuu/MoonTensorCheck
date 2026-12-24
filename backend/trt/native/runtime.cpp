// SPDX-License-Identifier: Apache-2.0
#include "file_reader.hpp"
#include "session.hpp"

namespace mtc {
using namespace nvinfer1;

// Logical byte width for both linear and channel-vectorized ports.
size_t component_width(DataType type) {
  switch (type) {
  case DataType::kINT64:
    return 8;
  case DataType::kINT32:
  case DataType::kFLOAT:
    return 4;
  case DataType::kHALF:
  case DataType::kBF16:
    return 2;
  case DataType::kINT8:
  case DataType::kUINT8:
  case DataType::kBOOL:
    return 1;
  default:
    throw std::runtime_error(std::string("unsupported I/O type ") +
                             type_name(type));
  }
}

Session::~Session() {
  if (stream)
    cudaStreamSynchronize(stream);
  context.reset();
  for (auto e : events)
    if (e)
      cudaEventDestroy(e);
  if (stream)
    cudaStreamDestroy(stream);
}

static bool dynamic(const Dims &dims) {
  return dims.nbDims >= 0 && std::any_of(dims.d, dims.d + dims.nbDims,
                                         [](int64_t d) { return d < 0; });
}

static Json ranges(const ICudaEngine &engine, const char *name, int profile) {
  Json result = Json::object();
  const auto shape = engine.getTensorShape(name);
  for (auto which : {OptProfileSelector::kMIN, OptProfileSelector::kOPT,
                     OptProfileSelector::kMAX}) {
    std::string key = which == OptProfileSelector::kMIN   ? "min"
                      : which == OptProfileSelector::kOPT ? "opt"
                                                          : "max";
    auto value = engine.getProfileShape(name, profile, which);
    result[key] = dimensions(value.nbDims < 0 ? shape : value);
    if (engine.isShapeInferenceIO(name) &&
        (shape.nbDims == 0 || (shape.nbDims == 1 && shape.d[0] >= 0))) {
      int64_t n = shape.nbDims ? shape.d[0] : 1;
      if (auto *ptr = engine.getProfileTensorValuesV2(name, profile, which))
        result[key + "_values"] = std::vector<int64_t>(ptr, ptr + n);
    }
  }
  return result;
}

void Session::load(const Json &cfg, MtcTrtView source) {
  runtime.reset(createInferRuntime(logger));
  require(runtime != nullptr, "cannot create TensorRT runtime");
  if (cfg.at("host_code").get<bool>())
    runtime->setEngineHostCodeAllowed(true);
  Json input;
  if (source.size) {
    engine.reset(runtime->deserializeCudaEngine(source.data, source.size));
    input = {{"mode", "memory"}, {"size", source.size}};
  } else {
    EngineReader reader(cfg.at("path").get<std::string>());
    engine.reset(runtime->deserializeCudaEngine(reader));
    reader.finish();
    input = {{"mode", "stream"},
             {"size", reader.file_bytes()},
             {"host_bytes", reader.host_bytes()},
             {"device_bytes", reader.device_bytes()},
             {"staging_bytes", reader.staging_bytes()},
             {"seeks", reader.seeks()}};
  }
  require(engine != nullptr, "cannot deserialize engine");
  const int profile = cfg.at("profile");
  const int count = engine->getNbOptimizationProfiles();
  require(profile >= 0 && profile < count,
          "optimization profile index out of range");
  const bool run = cfg.at("action") == "load";
  // The weight budget affects context scratch sizes. Set it first and
  // never mix legacy budget calls with the V2 allocation interface.
  const auto weights = configure_weights(*engine, cfg);
  activations.configure(*engine, profile, cfg);
  Json description{{"name", engine->getName()},
                   {"weight_streaming", weights},
                   {"activation_memory", activations.stats(run)},
                   {"deserialization", std::move(input)},
                   {"tensorrt", getInferLibVersion()},
                   {"device", device},
                   {"profile", profile},
                   {"num_profiles", count},
                   {"num_layers", engine->getNbLayers()},
                   {"device_memory", engine->getDeviceMemorySizeV2()},
                   {"aux_streams", engine->getNbAuxStreams()},
                   {"inputs", Json::array()},
                   {"outputs", Json::array()},
                   {"profiles", Json::array()}};
  for (int p = 0; p < count; ++p)
    description["profiles"].push_back(Json::object());
  for (int i = 0; i < engine->getNbIOTensors(); ++i) {
    const auto *name = engine->getIOTensorName(i);
    require(name, "invalid I/O tensor name");
    const bool input = engine->getTensorIOMode(name) == TensorIOMode::kINPUT;
    const bool host = engine->getTensorLocation(name) == TensorLocation::kHOST;
    const auto dtype = engine->getTensorDataType(name);
    const auto shape = engine->getTensorShape(name);
    const auto *format = engine->getTensorFormatDesc(name, profile);
    Json port{
        {"name", name},
        {"dtype", type_name(dtype)},
        {"shape", dimensions(shape)},
        {"location", host ? "host" : "device"},
        {"format", format ? format : ""},
        {"format_name", format_name(engine->getTensorFormat(name, profile))},
        {"vectorized_dim", engine->getTensorVectorizedDim(name, profile)},
        {"shape_inference", engine->isShapeInferenceIO(name)}};
    if (input) {
      for (int p = 0; p < count; ++p)
        description["profiles"][p][name] = ranges(*engine, name, p);
      const auto &range = description["profiles"][profile][name];
      if (dynamic(shape)) {
        port["min_shape"] = range.at("min");
        port["max_shape"] = range.at("max");
      }
    }
    description[input ? "inputs" : "outputs"].push_back(port);
    if (run) {
      auto width = component_width(dtype);
      auto order = tensor_layout(*engine, name, profile, width);
      auto &buffers = input ? inputs : outputs;
      buffers.push_back(std::make_unique<Buffer>(
          name, width, host, cfg.value("direct_io", false), order));
    }
  }
  const auto debug_limit = cfg.value("debug_tensor_limit", 0);
  if (run) {
    require(debug_limit >= 0, "negative TensorRT debug tensor limit");
    description["debug_tensor_limit"] = debug_limit;
  }
  info = description.dump();
  if (!run)
    return;
  require(!outputs.empty(), "expected at least one output");
  cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
             "create CUDA stream");
  context.reset(engine->createExecutionContext(activations.policy()));
  require(context != nullptr, "cannot create execution context");
  capture.enable(*context, outputs, static_cast<size_t>(debug_limit));
  require(context->setOptimizationProfileAsync(profile, stream),
          "cannot activate optimization profile");
  cuda_check(cudaStreamSynchronize(stream), "activate optimization profile");
}

// Pipeline writes to disjoint pinned pages with H2D copies. For small
// transfers the extra launches cost more than the overlap saves.
static constexpr size_t chunk_size = 256 * 1024;
static bool pipeline(const Buffer &input) {
  return input.address() != input.host() && input.length >= 4 * chunk_size;
}

// A worker passes packed NumPy buffers and can register the existing shared
// mapping with CUDA. Keep both registered and ordinary transfers synchronous
// at the ABI boundary so the caller may reuse its storage immediately.
static void copy_direct(void *dest, const void *source, size_t bytes,
                        cudaMemcpyKind direction, cudaStream_t stream) {
  if (!bytes)
    return;
  cuda_check(cudaMemcpyAsync(dest, source, bytes, direction, stream),
             "copy worker tensor");
  cuda_check(cudaStreamSynchronize(stream), "finish worker transfer");
}

static void stage(Buffer &input, MtcTrtView data, bool narrow,
                  cudaStream_t stream, ChannelTransfer &channels) {
  if (narrow) {
    require(data.size % sizeof(double) == 0 &&
                data.size / sizeof(double) == input.length / sizeof(float),
            input.name + ": invalid float32 input");
  } else {
    require(input.length == data.size,
            input.name + ": input byte count mismatch");
  }
  if (input.layout.enabled()) {
    channels.upload(input, data.data, narrow, stream);
    return;
  }
  if (input.direct()) {
    require(!narrow, "worker input must be packed");
    copy_direct(input.address(), data.data, data.size, cudaMemcpyHostToDevice,
                stream);
    return;
  }
  const bool chunked = pipeline(input);
  const size_t step = chunked ? chunk_size : input.length;
  auto *host = static_cast<unsigned char *>(input.host());
  auto *device = static_cast<unsigned char *>(input.address());
  try {
    for (size_t pos = 0; pos < input.length; pos += step) {
      size_t bytes = std::min(step, input.length - pos);
      if (narrow) {
        auto *dest = reinterpret_cast<float *>(host + pos);
        auto *source =
            static_cast<const double *>(data.data) + pos / sizeof(float);
        for (size_t j = 0; j < bytes / sizeof(float); ++j)
          dest[j] = static_cast<float>(source[j]);
      } else {
        std::memcpy(host + pos,
                    static_cast<const unsigned char *>(data.data) + pos, bytes);
      }
      if (chunked)
        cuda_check(cudaMemcpyAsync(device + pos, host + pos, bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "stage input on GPU");
    }
    if (chunked)
      cuda_check(cudaStreamSynchronize(stream), "complete input transfer");
  } catch (...) {
    if (chunked)
      cudaStreamSynchronize(stream);
    throw;
  }
}

void Session::bind(int32_t i, const int32_t *dims, size_t rank, MtcTrtView data,
                   bool narrow) {
  require(context != nullptr, "inactive execution context");
  complete = false;
  auto &input = *inputs.at(i);
  input.bound = false;
  const char *name = input.name.c_str();
  auto shape = engine->getTensorShape(name);
  require(rank <= Dims::MAX_DIMS && static_cast<int>(rank) == shape.nbDims,
          input.name + ": invalid input rank");
  const bool is_dynamic = dynamic(shape);
  for (size_t j = 0; j < rank; ++j) {
    require(dims[j] >= 0 && (shape.d[j] == -1 || dims[j] == shape.d[j]),
            input.name + ": invalid input shape");
    shape.d[j] = dims[j];
  }
  if (is_dynamic)
    require(context->setInputShape(name, shape),
            input.name + ": cannot set dimensions");
  input.resize(shape, true);
  require(!narrow || engine->getTensorDataType(name) == DataType::kFLOAT,
          input.name + ": expected a float32 input");
  stage(input, data, narrow, stream, channels);
  require(context->setTensorAddress(name, input.address()),
          input.name + ": cannot bind input");
  input.bound = true;
}

void Session::run() {
  require(context != nullptr, "inactive execution context");
  complete = false;
  capture.reset();
  try {
    bool shape_inputs = false;
    for (auto &in : inputs) {
      require(in->bound, in->name + ": unbound input");
      in->bound = false;
      if (!pipeline(*in))
        in->transfer(true, stream);
      shape_inputs |= engine->isShapeInferenceIO(in->name.c_str());
    }
    if (shape_inputs)
      cuda_check(cudaStreamSynchronize(stream), "prepare shape inputs");
    const char *missing = nullptr;
    const int unresolved = context->inferShapes(1, &missing);
    require(unresolved == 0, missing
                                 ? std::string("missing shape for ") + missing
                                 : "cannot infer output shapes");
    for (const auto &in : inputs)
      if (in->layout.enabled())
        in->check_strides(*context);
    bool delayed = false;
    for (auto &out : outputs) {
      auto *name = out->name.c_str();
      const auto dims = context->getTensorShape(name);
      out->dynamic = dynamic(dims);
      if (out->dynamic) {
        delayed = true;
        out->shape.nbDims = -1;
        require(context->setOutputAllocator(name, out.get()) &&
                    context->setTensorAddress(name, nullptr),
                out->name + ": cannot register output allocator");
      } else {
        out->resize(dims, true);
        if (out->layout.enabled())
          out->check_strides(*context);
        require(context->setOutputAllocator(name, nullptr) &&
                    context->setTensorAddress(name, out->address()),
                out->name + ": cannot bind output");
      }
    }
    activations.prepare(*context);
    const auto enqueued = context->enqueueV3(stream);
    capture.check();
    require(enqueued, "inference failed");
    if (delayed)
      cuda_check(cudaStreamSynchronize(stream),
                 "resolve data-dependent output sizes");
    for (auto &out : outputs) {
      if (out->dynamic) {
        out->resize(out->shape, false);
        if (out->layout.enabled())
          out->check_strides(*context);
      }
      out->deferred = out->layout.enabled() || out->direct() || pipeline(*out);
      if (!out->deferred)
        out->transfer(false, stream);
    }
    cuda_check(cudaStreamSynchronize(stream), "finish inference");
    capture.check();
    complete = true;
  } catch (...) {
    // Drain pending transfers before the owner can resize or free a buffer.
    cudaStreamSynchronize(stream);
    capture.reset();
    throw;
  }
}

// Stream each chunk into a distinct pinned region. Two alternating CUDA
// events let the calling CPU materialize the preceding chunk while the DMA
// engine transfers the next one. The destination never outlives this call.
void Session::download(int32_t i, void *dest, size_t bytes, bool widen) {
  auto &out = *outputs.at(i);
  require(complete && out.deferred && dest, "no pending device output");
  require(widen ? (engine->getTensorDataType(out.name.c_str()) ==
                       DataType::kFLOAT &&
                   out.length / sizeof(float) == bytes / sizeof(double) &&
                   bytes % sizeof(double) == 0)
                : out.length == bytes,
          "output size or type mismatch");
  if (out.layout.enabled()) {
    channels.download(out, dest, widen, stream);
    return;
  }
  if (out.direct()) {
    require(!widen, "worker output must be packed");
    copy_direct(dest, out.address(), bytes, cudaMemcpyDeviceToHost, stream);
    return;
  }
  for (auto &e : events)
    if (!e)
      cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
                 "create transfer event");
  auto *host = static_cast<unsigned char *>(out.host());
  auto *device = static_cast<unsigned char *>(out.address());
  auto consume = [&](size_t pos) {
    const size_t size = std::min(chunk_size, out.length - pos);
    cuda_check(cudaEventSynchronize(events[(pos / chunk_size) % 2]),
               "wait for output chunk");
    if (widen) {
      auto *values = reinterpret_cast<const float *>(host + pos);
      auto *target = static_cast<double *>(dest) + pos / sizeof(float);
      for (size_t j = 0; j < size / sizeof(float); ++j)
        target[j] = values[j];
    } else {
      std::memcpy(static_cast<unsigned char *>(dest) + pos, host + pos, size);
    }
  };
  try {
    size_t pos = 0;
    for (; pos < out.length; pos += chunk_size) {
      size_t size = std::min(chunk_size, out.length - pos);
      cuda_check(cudaMemcpyAsync(host + pos, device + pos, size,
                                 cudaMemcpyDeviceToHost, stream),
                 "transfer output chunk");
      cuda_check(cudaEventRecord(events[(pos / chunk_size) % 2], stream),
                 "record output event");
      if (pos)
        consume(pos - chunk_size);
    }
    consume(pos - chunk_size);
    out.deferred = false;
  } catch (...) {
    cudaStreamSynchronize(stream);
    throw;
  }
}
} // namespace mtc
