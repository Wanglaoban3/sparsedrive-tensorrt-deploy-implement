#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>
#include <cstdio>

#include "fpn_transpose_kernel.cuh"

using namespace nvinfer1;

namespace sp_fpn_transpose_trt {

class FpnTransposePlugin final : public IPluginV2DynamicExt {
 public:
  FpnTransposePlugin() = default;
  FpnTransposePlugin(const void* data, size_t size) { (void)data; (void)size; }
  const char* getPluginType() const noexcept override { return "FpnTranspose"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  DimsExprs getOutputDimensions(int32_t outputIndex, DimsExprs const* inputs,
                                int32_t nbInputs, IExprBuilder& e) noexcept override {
    (void)outputIndex; (void)inputs; (void)nbInputs;
    DimsExprs out{}; out.nbDims = 3;
    out.d[0] = e.constant(1);
    out.d[1] = e.constant(sp::fpn_transpose::kCams * sp::fpn_transpose::kSpatial);
    out.d[2] = e.constant(sp::fpn_transpose::kChannels);
    return out;
  }
  DataType getOutputDataType(int32_t index, DataType const* inputTypes,
                             int32_t nbInputs) const noexcept override {
    (void)index; (void)inputTypes; (void)nbInputs; return DataType::kHALF;
  }
  bool supportsFormatCombination(int32_t pos, PluginTensorDesc const* inOut,
                                  int32_t nbInputs, int32_t nbOutputs) noexcept override {
    (void)nbInputs; (void)nbOutputs;
    if (inOut[pos].format != PluginFormat::kLINEAR) return false;
    if (pos == 0) return inOut[pos].type == DataType::kHALF ||
                          inOut[pos].type == DataType::kFLOAT;
    return inOut[pos].type == DataType::kHALF;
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
    auto* p = new FpnTransposePlugin(); p->setPluginNamespace(ns_); return p;
  }
  void configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                       DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override {
    valid_ = false;
    if (nbInputs != 1 || nbOutputs != 1) return;
    const Dims& x = in[0].desc.dims; const Dims& y = out[0].desc.dims;
    if (x.nbDims != 4 || y.nbDims != 3 || x.d[0] != 1 ||
        x.d[1] != sp::fpn_transpose::kCams ||
        x.d[2] != sp::fpn_transpose::kChannels ||
        x.d[3] != sp::fpn_transpose::kSpatial || y.d[0] != 1 ||
        y.d[1] != sp::fpn_transpose::kCams * sp::fpn_transpose::kSpatial ||
        y.d[2] != sp::fpn_transpose::kChannels) return;
    if (out[0].desc.type != DataType::kHALF) return;
    if (in[0].desc.type != DataType::kHALF &&
        in[0].desc.type != DataType::kFLOAT) return;
    valid_ = true;
  }
  size_t getWorkspaceSize(PluginTensorDesc const* inputs, int32_t nbInputs,
                          PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override {
    (void)inputs; (void)nbInputs; (void)outputs; (void)nbOutputs; return 0;
  }
  int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                  void const* const* inputs, void* const* outputs, void* workspace,
                  cudaStream_t stream) noexcept override {
    (void)outputDesc; (void)workspace;
    if (!valid_) return -1;
    if (inputDesc[0].type == DataType::kHALF) {
      sp::fpn_transpose::launch_fpn_transpose(
          static_cast<const half*>(inputs[0]),
          static_cast<half*>(outputs[0]), stream);
      return 0;
    }
    if (inputDesc[0].type == DataType::kFLOAT) {
      sp::fpn_transpose::launch_fpn_transpose(
          static_cast<const float*>(inputs[0]),
          static_cast<half*>(outputs[0]), stream);
      return 0;
    }
    return -1;
  }
 private:
  char ns_[64] = {0};
  bool valid_ = false;
};

class FpnTransposePluginCreator final : public IPluginCreator {
 public:
  FpnTransposePluginCreator() { fc_.nbFields = 0; fc_.fields = nullptr; }
  const char* getPluginName() const noexcept override { return "FpnTranspose"; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  PluginFieldCollection const* getFieldNames() noexcept override { return &fc_; }
  IPluginV2* createPlugin(const char* name, PluginFieldCollection const* fc) noexcept override {
    (void)name; (void)fc; auto* p = new FpnTransposePlugin(); p->setPluginNamespace(ns_); return p;
  }
  IPluginV2* deserializePlugin(const char* name, const void* data, size_t size) noexcept override {
    (void)name; auto* p = new FpnTransposePlugin(data, size); p->setPluginNamespace(ns_); return p;
  }
  void setPluginNamespace(const char* ns) noexcept override {
    std::snprintf(ns_, sizeof(ns_), "%s", ns ? ns : "");
  }
  const char* getPluginNamespace() const noexcept override { return ns_; }
 private:
  char ns_[64] = {0};
  PluginFieldCollection fc_;
};

}  // namespace sp_fpn_transpose_trt

#ifndef SP_FPN_TRANSPOSE_NO_REGISTER
namespace {
struct Registrar {
  Registrar() {
    getPluginRegistry()->registerCreator(*new sp_fpn_transpose_trt::FpnTransposePluginCreator(), "SparseDrive");
    getPluginRegistry()->registerCreator(*new sp_fpn_transpose_trt::FpnTransposePluginCreator(), "");
  }
};
static Registrar g_registrar;
}
#endif
