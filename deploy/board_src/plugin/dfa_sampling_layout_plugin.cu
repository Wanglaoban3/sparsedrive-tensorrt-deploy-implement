#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "dfa_sampling_layout_kernel.cuh"

using namespace nvinfer1;

namespace sp_dfa_layout_trt {

class DFASamplingLayoutPlugin final : public IPluginV2DynamicExt {
 public:
  DFASamplingLayoutPlugin() = default;
  DFASamplingLayoutPlugin(const void* data, size_t size) {
    (void)data;
    (void)size;
  }

  const char* getPluginType() const noexcept override { return "DFASamplingLayout"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const* inputs,
                                int32_t nbInputs,
                                IExprBuilder& exprBuilder) noexcept override {
    (void)outputIndex;
    (void)nbInputs;
    (void)exprBuilder;
    DimsExprs out{};
    out.nbDims = 5;
    out.d[0] = inputs[0].d[0];
    out.d[1] = inputs[0].d[2];
    out.d[2] = inputs[0].d[3];
    out.d[3] = inputs[0].d[1];
    out.d[4] = inputs[0].d[4];
    return out;
  }

  DataType getOutputDataType(int32_t index, DataType const* inputTypes,
                             int32_t nbInputs) const noexcept override {
    (void)index;
    (void)nbInputs;
    return inputTypes[0];
  }

  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* inOut,
                                  int32_t nbInputs,
                                  int32_t nbOutputs) noexcept override {
    (void)nbInputs;
    (void)nbOutputs;
    if (inOut[pos].format != PluginFormat::kLINEAR) return false;
    return inOut[pos].type == DataType::kFLOAT ||
           inOut[pos].type == DataType::kHALF;
  }

  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  size_t getSerializationSize() const noexcept override { return 0; }
  void serialize(void* buffer) const noexcept override { (void)buffer; }
  void destroy() noexcept override { delete this; }
  void setPluginNamespace(const char* ns) noexcept override {
    std::snprintf(ns_, sizeof(ns_), "%s", ns ? ns : "");
  }
  const char* getPluginNamespace() const noexcept override { return ns_; }
  IPluginV2DynamicExt* clone() const noexcept override {
    auto* p = new DFASamplingLayoutPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }

  void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                       DynamicPluginTensorDesc const* out,
                       int32_t nbOutputs) noexcept override {
    valid_ = false;
    if (nbInputs != 1 || nbOutputs != 1) return;
    const Dims& x = in[0].desc.dims;
    const Dims& y = out[0].desc.dims;
    if (x.nbDims != 5 || y.nbDims != 5 || x.d[1] != 6 || x.d[4] != 2) return;
    if (y.d[0] != x.d[0] || y.d[1] != x.d[2] || y.d[2] != x.d[3] ||
        y.d[3] != 6 || y.d[4] != 2) return;
    if (in[0].desc.type != out[0].desc.type) return;
    valid_ = true;
  }

  size_t getWorkspaceSize(PluginTensorDesc const* inputs, int32_t nbInputs,
                          PluginTensorDesc const* outputs,
                          int32_t nbOutputs) const noexcept override {
    (void)inputs;
    (void)nbInputs;
    (void)outputs;
    (void)nbOutputs;
    return 0;
  }

  int32_t enqueue(PluginTensorDesc const* inputDesc,
                  PluginTensorDesc const* outputDesc,
                  void const* const* inputs, void* const* outputs,
                  void* workspace, cudaStream_t stream) noexcept override {
    (void)outputDesc;
    (void)workspace;
    if (!valid_) return -1;
    const Dims& x = inputDesc[0].dims;
    const int batch = x.d[0];
    const int anchors = x.d[2];
    const int points = x.d[3];
    if (inputDesc[0].type == DataType::kFLOAT) {
      sp::dfa_layout::launch_dfa_sampling_layout(
          static_cast<const float*>(inputs[0]),
          static_cast<float*>(outputs[0]), batch, anchors, points, stream);
    } else if (inputDesc[0].type == DataType::kHALF) {
      sp::dfa_layout::launch_dfa_sampling_layout(
          static_cast<const half*>(inputs[0]),
          static_cast<half*>(outputs[0]), batch, anchors, points, stream);
    } else {
      return -1;
    }
    return 0;
  }

 private:
  char ns_[64] = {0};
  bool valid_ = false;
};

class DFASamplingLayoutPluginCreator final : public IPluginCreator {
 public:
  DFASamplingLayoutPluginCreator() {
    fc_.nbFields = 0;
    fc_.fields = nullptr;
  }
  const char* getPluginName() const noexcept override { return "DFASamplingLayout"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  IPluginV2* createPlugin(const char* name,
                          PluginFieldCollection const* fc) noexcept override {
    (void)name;
    (void)fc;
    auto* p = new DFASamplingLayoutPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }
  IPluginV2* deserializePlugin(const char* name, const void* serialData,
                               size_t serialLength) noexcept override {
    (void)name;
    auto* p = new DFASamplingLayoutPlugin(serialData, serialLength);
    p->setPluginNamespace(ns_);
    return p;
  }
  void setPluginNamespace(const char* ns) noexcept override {
    std::snprintf(ns_, sizeof(ns_), "%s", ns ? ns : "");
  }
  const char* getPluginNamespace() const noexcept override { return ns_; }

 private:
  char ns_[64] = {0};
  PluginFieldCollection fc_;
};

}  // namespace sp_dfa_layout_trt

#ifndef SP_DFA_LAYOUT_NO_REGISTER
namespace {
struct Registrar {
  Registrar() {
    getPluginRegistry()->registerCreator(*new sp_dfa_layout_trt::DFASamplingLayoutPluginCreator(),
                                         "SparseDrive");
    getPluginRegistry()->registerCreator(*new sp_dfa_layout_trt::DFASamplingLayoutPluginCreator(), "");
  }
};
static Registrar g_registrar;
}
#endif
