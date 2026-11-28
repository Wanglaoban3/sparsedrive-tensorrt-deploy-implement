#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "fpn_pack_kernel.cuh"

using namespace nvinfer1;

namespace sp_fpn_trt {

class FpnPackPlugin final : public IPluginV2DynamicExt {
 public:
  FpnPackPlugin() = default;
  FpnPackPlugin(const void* data, size_t size) {
    (void)data;
    (void)size;
  }

  const char* getPluginType() const noexcept override { return "FpnPack"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int32_t getNbOutputs() const noexcept override { return 1; }

  DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const* inputs,
                                int32_t nbInputs,
                                IExprBuilder& exprBuilder) noexcept override {
    (void)outputIndex;
    (void)inputs;
    (void)nbInputs;
    DimsExprs out{};
    out.nbDims = 3;
    out.d[0] = exprBuilder.constant(1);
    out.d[1] = exprBuilder.constant(sp::fpn::kCams * sp::fpn::kTotal);
    out.d[2] = exprBuilder.constant(sp::fpn::kChannels);
    return out;
  }

  DataType getOutputDataType(int32_t index, DataType const* inputTypes,
                             int32_t nbInputs) const noexcept override {
    (void)index;
    (void)inputTypes;
    (void)nbInputs;
    return DataType::kFLOAT;
  }

  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* inOut,
                                  int32_t nbInputs,
                                  int32_t nbOutputs) noexcept override {
    (void)nbInputs;
    (void)nbOutputs;
    if (inOut[pos].format != PluginFormat::kLINEAR) return false;
    if (pos < 4)
      return inOut[pos].type == DataType::kFLOAT ||
             inOut[pos].type == DataType::kHALF;
    return inOut[pos].type == DataType::kFLOAT;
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
    auto* p = new FpnPackPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }

  void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                       DynamicPluginTensorDesc const* out,
                       int32_t nbOutputs) noexcept override {
    valid_ = false;
    if (nbInputs != 4 || nbOutputs != 1) return;
    for (int i = 0; i < 4; ++i) {
      const Dims& d = in[i].desc.dims;
      if (d.nbDims != 4 || d.d[0] != sp::fpn::kCams ||
          d.d[1] != sp::fpn::kChannels || d.d[2] != sp::fpn::kH[i] ||
          d.d[3] != sp::fpn::kW[i]) return;
    }
    const Dims& y = out[0].desc.dims;
    if (y.nbDims != 3 || y.d[0] != 1 ||
        y.d[1] != sp::fpn::kCams * sp::fpn::kTotal ||
        y.d[2] != sp::fpn::kChannels) return;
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
    bool all_float = true, all_half = true;
    for (int i = 0; i < 4; ++i) {
      all_float = all_float && inputDesc[i].type == DataType::kFLOAT;
      all_half = all_half && inputDesc[i].type == DataType::kHALF;
    }
    if (all_float) {
      sp::fpn::launch_fpn_pack(
          static_cast<const float*>(inputs[0]),
          static_cast<const float*>(inputs[1]),
          static_cast<const float*>(inputs[2]),
          static_cast<const float*>(inputs[3]),
          static_cast<float*>(outputs[0]), stream);
    } else if (all_half) {
      sp::fpn::launch_fpn_pack(
          static_cast<const half*>(inputs[0]),
          static_cast<const half*>(inputs[1]),
          static_cast<const half*>(inputs[2]),
          static_cast<const half*>(inputs[3]),
          static_cast<float*>(outputs[0]), stream);
    } else {
      return -1;
    }
    return 0;
  }

 private:
  char ns_[64] = {0};
  bool valid_ = false;
};

class FpnPackPluginCreator final : public IPluginCreator {
 public:
  FpnPackPluginCreator() {
    fc_.nbFields = 0;
    fc_.fields = nullptr;
  }
  const char* getPluginName() const noexcept override { return "FpnPack"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  IPluginV2* createPlugin(const char* name,
                          PluginFieldCollection const* fc) noexcept override {
    (void)name;
    (void)fc;
    auto* p = new FpnPackPlugin();
    p->setPluginNamespace(ns_);
    return p;
  }
  IPluginV2* deserializePlugin(const char* name, const void* serialData,
                               size_t serialLength) noexcept override {
    (void)name;
    auto* p = new FpnPackPlugin(serialData, serialLength);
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

}  // namespace sp_fpn_trt

#ifndef SP_FPN_NO_REGISTER
namespace {
struct Registrar {
  Registrar() {
    getPluginRegistry()->registerCreator(*new sp_fpn_trt::FpnPackPluginCreator(),
                                         "SparseDrive");
    getPluginRegistry()->registerCreator(*new sp_fpn_trt::FpnPackPluginCreator(), "");
  }
};
static Registrar g_registrar;
}
#endif
