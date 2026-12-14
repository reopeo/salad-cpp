#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
  }
};

static Logger logger;

struct DestroyBuilder {
  void operator()(nvinfer1::IBuilder* value) const { delete value; }
};
struct DestroyNetwork {
  void operator()(nvinfer1::INetworkDefinition* value) const { delete value; }
};
struct DestroyConfig {
  void operator()(nvinfer1::IBuilderConfig* value) const { delete value; }
};
struct DestroyParser {
  void operator()(nvonnxparser::IParser* value) const { delete value; }
};
struct DestroyPlan {
  void operator()(nvinfer1::IHostMemory* value) const { delete value; }
};

static void write_engine(const std::string& output, const nvinfer1::IHostMemory& plan) {
  std::ofstream file(output, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open output engine: " + output);
  file.write(static_cast<const char*>(plan.data()), static_cast<std::streamsize>(plan.size()));
  if (!file) throw std::runtime_error("failed to write engine: " + output);
}

int main(int argc, char** argv) {
  if (argc < 3 || argc > 4) {
    std::cerr << "usage: onnx_to_engine <input.onnx> <output.engine> [fp16|fp32]\n";
    return 2;
  }

  try {
    const std::string precision = argc > 3 ? argv[3] : "fp16";
    if (precision != "fp16" && precision != "fp32") throw std::runtime_error("precision must be fp16 or fp32");
    int device_count = 0;
    const cudaError_t cuda_status = cudaGetDeviceCount(&device_count);
    if (cuda_status != cudaSuccess || device_count == 0) {
      throw std::runtime_error("no CUDA-capable GPU is available for TensorRT engine building");
    }
    std::unique_ptr<nvinfer1::IBuilder, DestroyBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder) throw std::runtime_error("cannot create TensorRT builder");
    std::unique_ptr<nvinfer1::INetworkDefinition, DestroyNetwork> network(builder->createNetworkV2(0));
    std::unique_ptr<nvinfer1::IBuilderConfig, DestroyConfig> config(builder->createBuilderConfig());
    if (!network || !config) throw std::runtime_error("cannot create TensorRT network/config");

    std::unique_ptr<nvonnxparser::IParser, DestroyParser> parser(
        nvonnxparser::createParser(*network, logger));
    if (!parser || !parser->parseFromFile(argv[1], static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
      if (parser) {
        for (int i = 0; i < parser->getNbErrors(); ++i) std::cerr << parser->getError(i)->desc() << '\n';
      }
      throw std::runtime_error("failed to parse ONNX: " + std::string(argv[1]));
    }

    if (precision == "fp16") {
      // kFP16 is deprecated from TensorRT 10.16 in favour of strongly typed networks, but still works.
      // LayerNormalization keeps computing in FP32 in this mode.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
      config->setFlag(nvinfer1::BuilderFlag::kFP16);
#pragma GCC diagnostic pop
    }
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    std::unique_ptr<nvinfer1::IHostMemory, DestroyPlan> plan(
        builder->buildSerializedNetwork(*network, *config));
    if (!plan) throw std::runtime_error("failed to build engine");
    write_engine(argv[2], *plan);
    std::cout << "wrote " << (precision == "fp16" ? "FP16" : "FP32") << " engine: " << argv[2] << '\n';
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
