#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "learnable_fc_kernel.cuh"

using namespace nvinfer1;

namespace sp_kps_trt {

class LearnableFCPlugin final : public IPluginV2DynamicExt {
 public:
  LearnableFCPlugin() = default;
  LearnableFCPlugin(const void* data, size_t size) {
    (void)data;
    (void)size;
  }

  const char* getPluginType() const noexcept override { return "LearnableFC"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const* inputs,
                                int32_t nbInputs,
                                IExprBuilder& exprBuilder) noexcept override {
    (void)outputIndex;
    (void)nbInputs;
    (void)exprBuilder;
    DimsExprs out{};
    out.nbDims = inputs[0].nbDims;
    for (int i = 0; i < inputs[0].nbDims; ++i) out.d[i] = inputs[0].d[i];
    out.d[out.nbDims - 1] = inputs[1].d[1];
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
    return inOut[pos].format == PluginFormat::kLINEAR &&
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
    auto* p = new LearnableFCPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }

  void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                       DynamicPluginTensorDesc const* out,
                       int32_t nbOutputs) noexcept override {
    valid_ = false;
    if (nbInputs != 3 || nbOutputs != 1) return;
    const Dims& a = in[0].desc.dims;
    const Dims& w = in[1].desc.dims;
    const Dims& b = in[2].desc.dims;
    const Dims& y = out[0].desc.dims;
    if (a.nbDims != 3 || w.nbDims != 2 || b.nbDims != 1 || y.nbDims != 3) return;
    if (a.d[0] != y.d[0] || a.d[1] != y.d[1] || y.d[2] != w.d[1]) return;
    if (a.d[2] != w.d[0] || w.d[0] != sp::kps::kK ||
        w.d[1] != sp::kps::kN || b.d[0] != sp::kps::kN) return;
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
    if (!valid_ || inputDesc[0].type != DataType::kHALF ||
        inputDesc[1].type != DataType::kHALF ||
        inputDesc[2].type != DataType::kHALF) {
      return -1;
    }
    const Dims& a = inputDesc[0].dims;
    const int m = a.d[0] * a.d[1];
    sp::kps::launch_learnable_fc(
        static_cast<const half*>(inputs[0]),
        static_cast<const half*>(inputs[1]),
        static_cast<const half*>(inputs[2]),
        static_cast<half*>(outputs[0]), m, stream);
    return 0;
  }

 private:
  char ns_[64] = {0};
  bool valid_ = false;
};

class LearnableFCPluginCreator final : public IPluginCreator {
 public:
  LearnableFCPluginCreator() {
    fc_.nbFields = 0;
    fc_.fields = nullptr;
  }
  const char* getPluginName() const noexcept override { return "LearnableFC"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  IPluginV2* createPlugin(const char* name,
                          PluginFieldCollection const* fc) noexcept override {
    (void)name;
    (void)fc;
    auto* p = new LearnableFCPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }
  IPluginV2* deserializePlugin(const char* name, const void* serialData,
                               size_t serialLength) noexcept override {
    (void)name;
    auto* p = new LearnableFCPlugin(serialData, serialLength);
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

}  // namespace sp_kps_trt

#ifndef SP_KPS_NO_REGISTER
namespace {
struct Registrar {
  Registrar() {
    getPluginRegistry()->registerCreator(*new sp_kps_trt::LearnableFCPluginCreator(),
                                         "SparseDrive");
    getPluginRegistry()->registerCreator(*new sp_kps_trt::LearnableFCPluginCreator(),
                                         "");
  }
};
static Registrar g_registrar;
}
#endif
