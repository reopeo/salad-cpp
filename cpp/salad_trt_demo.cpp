#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) std::cerr << "[TensorRT] " << message << '\n';
  }
};

static Logger logger;

static void check_cuda(cudaError_t status, const char* what) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(status));
}

static size_t volume(const nvinfer1::Dims& dims) {
  size_t result = 1;
  for (int i = 0; i < dims.nbDims; ++i) {
    if (dims.d[i] < 0) throw std::runtime_error("dynamic engine dimensions are not supported");
    result *= static_cast<size_t>(dims.d[i]);
  }
  return result;
}

static size_t type_size(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT: return sizeof(float);
    case nvinfer1::DataType::kHALF: return sizeof(uint16_t);
    case nvinfer1::DataType::kINT32: return sizeof(int32_t);
    case nvinfer1::DataType::kINT64: return sizeof(int64_t);
    case nvinfer1::DataType::kBOOL: return sizeof(bool);
    default: throw std::runtime_error("unsupported TensorRT data type");
  }
}

static const char* type_name(nvinfer1::DataType type) {
  switch (type) {
    case nvinfer1::DataType::kFLOAT: return "FP32";
    case nvinfer1::DataType::kHALF: return "FP16";
    case nvinfer1::DataType::kINT32: return "INT32";
    case nvinfer1::DataType::kINT64: return "INT64";
    case nvinfer1::DataType::kBOOL: return "BOOL";
    default: return "UNKNOWN";
  }
}

// Engine with one FP32/FP16 input and one FP32/FP16 output, both fixed-shape.
// The host side always uses FP32; FP16 tensors are converted on copy.
class TrtEngine {
 public:
  explicit TrtEngine(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open engine: " + path);
    file.seekg(0, std::ios::end);
    const auto size = static_cast<size_t>(file.tellg());
    file.seekg(0);
    std::vector<char> bytes(size);
    file.read(bytes.data(), static_cast<std::streamsize>(size));
    runtime_.reset(nvinfer1::createInferRuntime(logger));
    if (!runtime_) throw std::runtime_error("cannot create TensorRT runtime");
    engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), size));
    if (!engine_) throw std::runtime_error("cannot deserialize engine: " + path);
    context_.reset(engine_->createExecutionContext());
    if (!context_) throw std::runtime_error("cannot create TensorRT context");
    for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
      const char* name = engine_->getIOTensorName(i);
      const bool is_input = engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
      std::string& slot = is_input ? input_name_ : output_name_;
      if (!slot.empty()) throw std::runtime_error("engine must have exactly one input and one output");
      slot = name;
      const auto type = engine_->getTensorDataType(name);
      if (type != nvinfer1::DataType::kFLOAT && type != nvinfer1::DataType::kHALF) {
        throw std::runtime_error(std::string("unsupported tensor type for ") + name + ": " + type_name(type));
      }
      const size_t bytes_needed = volume(engine_->getTensorShape(name)) * type_size(type);
      void* buffer = nullptr;
      check_cuda(cudaMalloc(&buffer, bytes_needed), "cudaMalloc");
      buffers_.push_back(buffer);
      allocated_bytes_ += bytes_needed;
      if (!context_->setTensorAddress(name, buffer)) throw std::runtime_error(std::string("cannot bind ") + name);
      (is_input ? input_buffer_ : output_buffer_) = buffer;
    }
    if (input_name_.empty() || output_name_.empty()) {
      throw std::runtime_error("engine must have exactly one input and one output");
    }
    check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
  }

  ~TrtEngine() {
    for (void* buffer : buffers_) cudaFree(buffer);
    if (stream_) cudaStreamDestroy(stream_);
  }

  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  // input: volume(input_dims()) floats, output: volume(output_dims()) floats.
  void infer(const float* input, float* output) {
    const size_t input_elements = volume(input_dims());
    if (engine_->getTensorDataType(input_name_.c_str()) == nvinfer1::DataType::kHALF) {
      input_half_.resize(input_elements);
      for (size_t i = 0; i < input_elements; ++i) input_half_[i] = __float2half(input[i]);
      check_cuda(cudaMemcpyAsync(input_buffer_, input_half_.data(), input_elements * sizeof(__half),
                                 cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync");
    } else {
      check_cuda(cudaMemcpyAsync(input_buffer_, input, input_elements * sizeof(float),
                                 cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync");
    }
    if (!context_->enqueueV3(stream_)) throw std::runtime_error("TensorRT enqueue failed");
    const size_t output_elements = volume(output_dims());
    const bool half_output = engine_->getTensorDataType(output_name_.c_str()) == nvinfer1::DataType::kHALF;
    if (half_output) {
      output_half_.resize(output_elements);
      check_cuda(cudaMemcpyAsync(output_half_.data(), output_buffer_, output_elements * sizeof(__half),
                                 cudaMemcpyDeviceToHost, stream_), "cudaMemcpyAsync");
    } else {
      check_cuda(cudaMemcpyAsync(output, output_buffer_, output_elements * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream_), "cudaMemcpyAsync");
    }
    check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    if (half_output) {
      for (size_t i = 0; i < output_elements; ++i) output[i] = __half2float(output_half_[i]);
    }
  }

  nvinfer1::Dims input_dims() const { return engine_->getTensorShape(input_name_.c_str()); }
  nvinfer1::Dims output_dims() const { return engine_->getTensorShape(output_name_.c_str()); }
  size_t io_buffer_bytes() const { return allocated_bytes_; }

 private:
  struct DestroyRuntime { void operator()(nvinfer1::IRuntime* p) const { delete p; } };
  struct DestroyEngine { void operator()(nvinfer1::ICudaEngine* p) const { delete p; } };
  struct DestroyContext { void operator()(nvinfer1::IExecutionContext* p) const { delete p; } };
  std::unique_ptr<nvinfer1::IRuntime, DestroyRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine, DestroyEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext, DestroyContext> context_;
  std::string input_name_, output_name_;
  void* input_buffer_{nullptr};
  void* output_buffer_{nullptr};
  std::vector<void*> buffers_;
  std::vector<__half> input_half_, output_half_;
  size_t allocated_bytes_{0};
  cudaStream_t stream_{nullptr};
};

// Same resampling as PIL's Image.resize(size, Image.BILINEAR), which eval.py uses through
// torchvision's T.Resize: a triangle filter widened by the downscale factor (antialiasing),
// applied horizontally then vertically with PIL's 8-bit fixed-point rounding.
constexpr int kPrecisionBits = 32 - 8 - 2;

struct ResampleCoefficients {
  int kernel_size;
  std::vector<int> first;  // first input pixel of each output pixel
  std::vector<int> count;  // number of input pixels of each output pixel
  std::vector<int32_t> weights;  // kernel_size fixed-point weights per output pixel
};

static ResampleCoefficients bilinear_coefficients(int in_size, int out_size) {
  const double scale = static_cast<double>(in_size) / out_size;
  const double filter_scale = std::max(scale, 1.0);
  const double support = filter_scale;  // the bilinear filter has support 1
  const double inverse_filter_scale = 1.0 / filter_scale;
  ResampleCoefficients result;
  result.kernel_size = static_cast<int>(std::ceil(support)) * 2 + 1;
  result.first.resize(out_size);
  result.count.resize(out_size);
  result.weights.assign(static_cast<size_t>(out_size) * result.kernel_size, 0);
  std::vector<double> weights(result.kernel_size);
  for (int out = 0; out < out_size; ++out) {
    const double center = (out + 0.5) * scale;
    const int first = std::max(static_cast<int>(center - support + 0.5), 0);
    const int count = std::min(static_cast<int>(center + support + 0.5), in_size) - first;
    double total = 0.0;
    for (int i = 0; i < count; ++i) {
      const double distance = std::abs((i + first - center + 0.5) * inverse_filter_scale);
      weights[i] = distance < 1.0 ? 1.0 - distance : 0.0;
      total += weights[i];
    }
    for (int i = 0; i < count; ++i) {
      const double weight = total != 0.0 ? weights[i] / total : weights[i];
      result.weights[static_cast<size_t>(out) * result.kernel_size + i] =
          static_cast<int32_t>(weight * (1 << kPrecisionBits) + (weight < 0.0 ? -0.5 : 0.5));
    }
    result.first[out] = first;
    result.count[out] = count;
  }
  return result;
}

static uint8_t clip8(int32_t value) {
  return static_cast<uint8_t>(std::clamp(value >> kPrecisionBits, 0, 255));
}

// Resamples along x when horizontal, otherwise along y. 8-bit images with interleaved channels.
static cv::Mat resample_pass(const cv::Mat& source, int out_size, bool horizontal) {
  const int channels = source.channels();
  const auto coefficients = bilinear_coefficients(horizontal ? source.cols : source.rows, out_size);
  cv::Mat target(horizontal ? source.rows : out_size, horizontal ? out_size : source.cols, source.type());
  for (int y = 0; y < target.rows; ++y) {
    uint8_t* out = target.ptr<uint8_t>(y);
    for (int x = 0; x < target.cols; ++x) {
      const int index = horizontal ? x : y;
      const int32_t* weights = &coefficients.weights[static_cast<size_t>(index) * coefficients.kernel_size];
      for (int c = 0; c < channels; ++c) {
        int32_t sum = 1 << (kPrecisionBits - 1);
        for (int i = 0; i < coefficients.count[index]; ++i) {
          const int source_index = coefficients.first[index] + i;
          const uint8_t value = horizontal ? source.ptr<uint8_t>(y)[source_index * channels + c]
                                           : source.ptr<uint8_t>(source_index)[x * channels + c];
          sum += value * weights[i];
        }
        out[x * channels + c] = clip8(sum);
      }
    }
  }
  return target;
}

static cv::Mat resize_like_pil(const cv::Mat& image, int width, int height) {
  cv::Mat result = image;
  if (result.cols != width) result = resample_pass(result, width, true);
  if (result.rows != height) result = resample_pass(result, height, false);
  return result;
}

// Same as eval.py: T.Resize((H, W), BILINEAR), T.ToTensor() and the ImageNet T.Normalize().
static void preprocess(const std::string& path, int width, int height, float* chw) {
  const cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);  // BGR
  if (image.empty()) throw std::runtime_error("cannot read image: " + path);
  const cv::Mat resized = resize_like_pil(image, width, height);
  constexpr float kMean[3] = {0.485F, 0.456F, 0.406F};
  constexpr float kStd[3] = {0.229F, 0.224F, 0.225F};
  const size_t plane = static_cast<size_t>(width) * height;
  for (int y = 0; y < height; ++y) {
    const uint8_t* row = resized.ptr<uint8_t>(y);
    for (int x = 0; x < width; ++x) {
      for (int c = 0; c < 3; ++c) {
        const float value = row[x * 3 + (2 - c)] / 255.0F;  // BGR -> RGB
        chw[c * plane + static_cast<size_t>(y) * width + x] = (value - kMean[c]) / kStd[c];
      }
    }
  }
}

// float32 array of shape (rows, cols) in NumPy's .npy format.
static void write_npy(const std::string& path, const std::vector<float>& data, size_t rows, size_t cols) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " +
                       std::to_string(cols) + "), }";
  const size_t preamble = 10;  // magic string, version and header length
  header.append((64 - (preamble + header.size() + 1) % 64) % 64, ' ');
  header.push_back('\n');
  std::ofstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot open output: " + path);
  const uint16_t header_size = static_cast<uint16_t>(header.size());
  file.write("\x93NUMPY\x01\x00", 8);
  file.put(static_cast<char>(header_size & 0xff));
  file.put(static_cast<char>(header_size >> 8));
  file.write(header.data(), static_cast<std::streamsize>(header.size()));
  file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!file) throw std::runtime_error("failed to write output: " + path);
}

static double milliseconds_since(const std::chrono::steady_clock::time_point& start) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

static void print_usage(const char* program) {
  std::cerr << "usage: " << program
            << " <dino_salad.engine> <image> [image ...] [-r repetitions] [-o descriptors.npy]\n";
}

int main(int argc, char** argv) {
  if (argc < 3) {
    print_usage(argv[0]);
    return 2;
  }
  try {
    std::vector<std::string> image_paths;
    std::string output_path;
    int repetitions = 10;
    for (int i = 2; i < argc; ++i) {
      const std::string argument = argv[i];
      if (argument == "-r" || argument == "--repetitions" || argument == "-o" || argument == "--output") {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + argument);
        if (argument == "-o" || argument == "--output") {
          output_path = argv[++i];
        } else {
          repetitions = std::stoi(argv[++i]);
        }
      } else {
        image_paths.push_back(argument);
      }
    }
    if (image_paths.empty()) {
      print_usage(argv[0]);
      return 2;
    }
    if (repetitions < 1) throw std::runtime_error("repetitions must be at least 1");

    TrtEngine engine(argv[1]);
    const nvinfer1::Dims input_dims = engine.input_dims();
    const nvinfer1::Dims output_dims = engine.output_dims();
    if (input_dims.nbDims != 4 || input_dims.d[1] != 3 || output_dims.nbDims != 2 ||
        output_dims.d[0] != input_dims.d[0]) {
      throw std::runtime_error("expected an engine with image [B, 3, H, W] and descriptor [B, D]");
    }
    const int batch = static_cast<int>(input_dims.d[0]);
    const int height = static_cast<int>(input_dims.d[2]);
    const int width = static_cast<int>(input_dims.d[3]);
    const size_t descriptor_dim = static_cast<size_t>(output_dims.d[1]);
    const size_t image_elements = static_cast<size_t>(3) * height * width;
    const size_t image_count = image_paths.size();

    std::vector<float> images(image_count * image_elements);
    for (size_t i = 0; i < image_count; ++i) {
      preprocess(image_paths[i], width, height, images.data() + i * image_elements);
    }

    // Fills the engine batch with images [first, first + batch); the last image pads a partial batch.
    std::vector<float> input(static_cast<size_t>(batch) * image_elements);
    std::vector<float> output(static_cast<size_t>(batch) * descriptor_dim);
    const auto fill_batch = [&](size_t first) {
      for (int slot = 0; slot < batch; ++slot) {
        const size_t index = std::min(first + slot, image_count - 1);
        std::copy_n(images.begin() + index * image_elements, image_elements,
                    input.begin() + static_cast<size_t>(slot) * image_elements);
      }
    };

    fill_batch(0);
    engine.infer(input.data(), output.data());  // warm-up
    double inference_total_ms = 0.0;
    for (int repetition = 0; repetition < repetitions; ++repetition) {
      const auto start = std::chrono::steady_clock::now();
      engine.infer(input.data(), output.data());
      inference_total_ms += milliseconds_since(start);
    }
    const double inference_average_ms = inference_total_ms / repetitions;

    std::vector<float> descriptors(image_count * descriptor_dim);
    for (size_t first = 0; first < image_count; first += batch) {
      fill_batch(first);
      engine.infer(input.data(), output.data());
      const size_t valid = std::min(static_cast<size_t>(batch), image_count - first);
      std::copy_n(output.begin(), valid * descriptor_dim, descriptors.begin() + first * descriptor_dim);
    }

    size_t free_memory = 0, total_memory = 0;
    check_cuda(cudaMemGetInfo(&free_memory, &total_memory), "cudaMemGetInfo");
    std::cout << "batch: " << batch << '\n';
    std::cout << "input size: " << width << "x" << height << '\n';
    std::cout << "images: " << image_count << '\n';
    std::cout << "descriptor dim: " << descriptor_dim << '\n';
    std::cout << std::fixed << std::setprecision(3)
              << "inference average: " << inference_average_ms << " ms\n"
              << "inference per image: " << inference_average_ms / batch << " ms\n"
              << "engine IO buffers: " << engine.io_buffer_bytes() / (1024.0 * 1024.0) << " MiB\n"
              << "GPU memory total: " << total_memory / (1024.0 * 1024.0) << " MiB\n"
              << "GPU memory free after run: " << free_memory / (1024.0 * 1024.0) << " MiB\n";

    if (image_count > 1) {
      // Descriptors are L2-normalized, so the dot product is the cosine similarity.
      const float* query = descriptors.data();
      std::vector<std::pair<float, size_t>> ranking;
      for (size_t i = 1; i < image_count; ++i) {
        const float* other = descriptors.data() + i * descriptor_dim;
        ranking.emplace_back(std::inner_product(query, query + descriptor_dim, other, 0.0F), i);
      }
      std::sort(ranking.begin(), ranking.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
      std::cout << "similarity to " << image_paths[0] << ":\n" << std::setprecision(4);
      for (const auto& [similarity, index] : ranking) {
        std::cout << "  " << similarity << "  " << image_paths[index] << '\n';
      }
    }
    if (!output_path.empty()) {
      write_npy(output_path, descriptors, image_count, descriptor_dim);
      std::cout << "descriptors: " << output_path << '\n';
    }
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
