/**
 * @file vulkanshaders.cpp
 * @author Dohoon Kim(https://github.com/dhkim92-dev)
 * @details connect external symbols data to cpp variables
 */
#ifdef USE_VULKAN_BACKEND
#include "../neuralnet/vulkanshaders.h"

#include <iostream>
#include <cstring>

using namespace vk_shader;
using namespace vk_shader::push;
using namespace vk_shader::spec;
using namespace vk_shader::tune;

namespace vk_shader {

  namespace {
#if defined(VK_EXT_subgroup_size_control)
    constexpr VkPipelineShaderStageCreateFlags fullSubgroupStageFlags =
      VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
#else
    constexpr VkPipelineShaderStageCreateFlags fullSubgroupStageFlags = 0;
#endif

    uint64_t directGemmSharedBytes(const XgemmDirectTuneParams& params, bool useFP16Compute) {
      return static_cast<uint64_t>(params.WGD) * (2ull * params.WGD + params.PADA + params.PADB) *
        (useFP16Compute ? sizeof(half_t) : sizeof(float));
    }

    int vectorWidthSlot(uint32_t width) {
      return width == 1 ? 0 : width == 2 ? 1 : width == 4 ? 2 : -1;
    }

    int xgemmVariantIndex(uint32_t firstWidth, uint32_t secondWidth, int precision) {
      const int firstSlot = vectorWidthSlot(firstWidth);
      const int secondSlot = vectorWidthSlot(secondWidth);
      return firstSlot < 0 || secondSlot < 0 ? -1 : precision * 9 + firstSlot * 3 + secondSlot;
    }

    int hgemmVariantIndex(uint32_t vwm, uint32_t vwn) {
      const int mSlot = vectorWidthSlot(vwm);
      const int nSlot = vectorWidthSlot(vwn);
      return mSlot < 0 || nSlot < 0 ? -1 : mSlot * 3 + nSlot;
    }

    std::string hgemmVariantName(const char* stem, const char* suffix, uint32_t vwm, uint32_t vwn) {
      return std::string(stem) + "_vwm" + std::to_string(vwm) + "_vwn" + std::to_string(vwn) + suffix;
    }

    std::string hgemmNHWCVariantName(const char* stem, const char* suffix, uint32_t vwk, uint32_t vwn) {
      return std::string(stem) + "_vwk" + std::to_string(vwk) + "_vwn" + std::to_string(vwn) + suffix;
    }

    const char* xgemmPrecisionName(int precision) {
      return precision == 0 ? "p32s32" : precision == 1 ? "p32s16" : "p16s16";
    }

    std::string xgemmVariantName(const char* base, const char* firstPrefix, const char* secondPrefix,
                                 uint32_t firstWidth, uint32_t secondWidth, int precision) {
      return std::string(base) + "_" + firstPrefix + std::to_string(firstWidth) + "_" +
        secondPrefix + std::to_string(secondWidth) + "_" + xgemmPrecisionName(precision);
    }

    template <typename Spec>
    struct SpecializationData {
      std::vector<int32_t> data;
      std::vector<VkSpecializationMapEntry> mapEntries;
      VkSpecializationInfo info;

      explicit SpecializationData(Spec& spec)
        : data(vk_helper::createSpecData(&spec, sizeof(Spec))),
          mapEntries(vk_helper::createSpecMapEntries(data.size())),
          info(vk_helper::createSpecializationInfo(data, mapEntries))
      {}
    };

  }


  // conv2d_fp32
  const unsigned char* spirv_conv2d_fp32 = _binary_conv2d_fp32_start;
  size_t spirv_conv2d_fp32_size = _binary_conv2d_fp32_size;

  // conv2d_p32s16
  const unsigned char* spirv_conv2d_p32s16 = _binary_conv2d_p32s16_start;
  size_t spirv_conv2d_p32s16_size = _binary_conv2d_p32s16_size;

  // conv2d_p16s16
  const unsigned char* spirv_conv2d_p16s16 = _binary_conv2d_p16s16_start;
  size_t spirv_conv2d_p16s16_size = _binary_conv2d_p16s16_size;

  const unsigned char* spirv_nchw_to_nhwc_p16s16 = _binary_nchw_to_nhwc_p16s16_start;
  size_t spirv_nchw_to_nhwc_p16s16_size = _binary_nchw_to_nhwc_p16s16_size;
  const unsigned char* spirv_nhwc_to_nchw_p16s16 = _binary_nhwc_to_nchw_p16s16_start;
  size_t spirv_nhwc_to_nchw_p16s16_size = _binary_nhwc_to_nchw_p16s16_size;
  const unsigned char* spirv_nhwc_matrix_to_nchw_p16s16 = _binary_nhwc_matrix_to_nchw_p16s16_start;
  size_t spirv_nhwc_matrix_to_nchw_p16s16_size = _binary_nhwc_matrix_to_nchw_p16s16_size;
  const unsigned char* spirv_hgemm_cooperative_matrix_nhwc_acc_fp16 = _binary_hgemm_cooperative_matrix_nhwc_acc_fp16_start;
  size_t spirv_hgemm_cooperative_matrix_nhwc_acc_fp16_size = _binary_hgemm_cooperative_matrix_nhwc_acc_fp16_size;
  const unsigned char* spirv_hgemm_cooperative_matrix_nhwc_acc_fp32 = _binary_hgemm_cooperative_matrix_nhwc_acc_fp32_start;
  size_t spirv_hgemm_cooperative_matrix_nhwc_acc_fp32_size = _binary_hgemm_cooperative_matrix_nhwc_acc_fp32_size;

#define DEFINE_HGEMM_VARIANT(name) \
  const unsigned char* spirv_##name = _binary_##name##_start; \
  size_t spirv_##name##_size = _binary_##name##_size;

#define DEFINE_HGEMM_WIDTH_VARIANTS(stem, suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm1_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm1_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm1_vwn4##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm2_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm2_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm2_vwn4##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm4_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm4_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwm4_vwn4##suffix)

#define DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(stem, suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk1_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk1_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk1_vwn4##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk2_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk2_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk2_vwn4##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk4_vwn1##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk4_vwn2##suffix) \
  DEFINE_HGEMM_VARIANT(stem##_vwk4_vwn4##suffix)

  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp16, _sa0_sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp16, _sa0_sb1)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp16, _sa1_sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp16, _sa1_sb1)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_nchw_acc_fp16, _sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_nchw_acc_fp16, _sb1)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp32, _sa0_sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp32, _sa0_sb1)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp32, _sa1_sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_acc_fp32, _sa1_sb1)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_nchw_acc_fp32, _sb0)
  DEFINE_HGEMM_WIDTH_VARIANTS(hgemm_cooperative_matrix_nchw_acc_fp32, _sb1)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa0_sb0)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa0_sb1)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa1_sb0)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa1_sb1)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa0_sb0)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa0_sb1)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa1_sb0)
  DEFINE_HGEMM_NHWC_WIDTH_VARIANTS(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa1_sb1)
  DEFINE_HGEMM_VARIANT(transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0)
  DEFINE_HGEMM_VARIANT(transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1)
  DEFINE_HGEMM_VARIANT(transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0)
  DEFINE_HGEMM_VARIANT(transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1)

#undef DEFINE_HGEMM_WIDTH_VARIANTS
#undef DEFINE_HGEMM_NHWC_WIDTH_VARIANTS
#undef DEFINE_HGEMM_VARIANT

  // winograd_input_transform 
  const unsigned char* spirv_winograd_input_transform_fp32 = _binary_winograd_input_transform_fp32_start;
  size_t spirv_winograd_input_transform_fp32_size = _binary_winograd_input_transform_fp32_size;
  const unsigned char* spirv_winograd_input_transform_p32s16 = _binary_winograd_input_transform_p32s16_start;
  size_t spirv_winograd_input_transform_p32s16_size = _binary_winograd_input_transform_p32s16_size;
  const unsigned char* spirv_winograd_input_transform_p16s16 = _binary_winograd_input_transform_p16s16_start;
  size_t spirv_winograd_input_transform_p16s16_size = _binary_winograd_input_transform_p16s16_size;

  // winograd_input_transform_bnact
  const unsigned char* spirv_winograd_input_transform_bnact_fp32 = _binary_winograd_input_transform_bnact_fp32_start;
  size_t spirv_winograd_input_transform_bnact_fp32_size = _binary_winograd_input_transform_bnact_fp32_size;
  const unsigned char* spirv_winograd_input_transform_bnact_p32s16 = _binary_winograd_input_transform_bnact_p32s16_start;
  size_t spirv_winograd_input_transform_bnact_p32s16_size = _binary_winograd_input_transform_bnact_p32s16_size;
  const unsigned char* spirv_winograd_input_transform_bnact_p16s16 = _binary_winograd_input_transform_bnact_p16s16_start;
  size_t spirv_winograd_input_transform_bnact_p16s16_size = _binary_winograd_input_transform_bnact_p16s16_size;

  // winograd_output_transform
  const unsigned char* spirv_winograd_output_transform_fp32 = _binary_winograd_output_transform_fp32_start;
  size_t spirv_winograd_output_transform_fp32_size = _binary_winograd_output_transform_fp32_size;
  const unsigned char* spirv_winograd_output_transform_p32s16 = _binary_winograd_output_transform_p32s16_start;
  size_t spirv_winograd_output_transform_p32s16_size = _binary_winograd_output_transform_p32s16_size;
  const unsigned char* spirv_winograd_output_transform_p16s16 = _binary_winograd_output_transform_p16s16_start;
  size_t spirv_winograd_output_transform_p16s16_size = _binary_winograd_output_transform_p16s16_size;

  // add_pointwise_fp32
  const unsigned char* spirv_add_pointwise_fp32 = _binary_add_pointwise_fp32_start;
  size_t spirv_add_pointwise_fp32_size = _binary_add_pointwise_fp32_size;
  const unsigned char* spirv_add_pointwise_p32s16 = _binary_add_pointwise_p32s16_start;
  size_t spirv_add_pointwise_p32s16_size = _binary_add_pointwise_p32s16_size;
  const unsigned char* spirv_add_pointwise_p16s16 = _binary_add_pointwise_p16s16_start;
  size_t spirv_add_pointwise_p16s16_size = _binary_add_pointwise_p16s16_size;

#define DEFINE_XGEMM_VARIANT(name) \
  const unsigned char* spirv_##name = _binary_##name##_start; \
  size_t spirv_##name##_size = _binary_##name##_size;
#define DEFINE_XGEMM_WIDTH_VARIANTS(base, mp, np) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##4_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##4_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##4_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##1_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##2_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##4_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##1_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##2_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##4_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##1_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##2_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##4_p32s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##1_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##2_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##4_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##1_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##2_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##4_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##1_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##2_p16s16) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##4_p16s16)

#define DEFINE_XGEMM_DIRECT_WIDTH_VARIANTS(base, mp, np) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##1_##np##4_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##2_##np##4_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##1_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##2_p32s32) \
  DEFINE_XGEMM_VARIANT(base##_##mp##4_##np##4_p32s32)

  DEFINE_XGEMM_WIDTH_VARIANTS(xgemm_batched_sa0_sb0, vwm, vwn)
  DEFINE_XGEMM_WIDTH_VARIANTS(xgemm_batched_sa0_sb1, vwm, vwn)
  DEFINE_XGEMM_WIDTH_VARIANTS(xgemm_batched_sa1_sb0, vwm, vwn)
  DEFINE_XGEMM_WIDTH_VARIANTS(xgemm_batched, vwm, vwn)
  DEFINE_XGEMM_DIRECT_WIDTH_VARIANTS(xgemm_direct_batched_tt, vwmd, vwnd)
  DEFINE_XGEMM_WIDTH_VARIANTS(xgemm_strided_batched_nn, vwmd, vwnd)
  DEFINE_XGEMM_WIDTH_VARIANTS(transformer_xgemm, vwmd, vwnd)
#undef DEFINE_XGEMM_DIRECT_WIDTH_VARIANTS
#undef DEFINE_XGEMM_WIDTH_VARIANTS
#undef DEFINE_XGEMM_VARIANT

  // bn_mask_identity_fp32
  const unsigned char* spirv_bn_mask_identity_fp32 = _binary_bn_mask_identity_fp32_start;
  size_t spirv_bn_mask_identity_fp32_size = _binary_bn_mask_identity_fp32_size;

  // bn_mask_identity_p32s16
  const unsigned char* spirv_bn_mask_identity_p32s16 = _binary_bn_mask_identity_p32s16_start;
  size_t spirv_bn_mask_identity_p32s16_size = _binary_bn_mask_identity_p32s16_size;

  // bn_mask_identity_p16s16
  const unsigned char* spirv_bn_mask_identity_p16s16 = _binary_bn_mask_identity_p16s16_start;
  size_t spirv_bn_mask_identity_p16s16_size = _binary_bn_mask_identity_p16s16_size;

  // bn_mask_relu_fp32
  const unsigned char* spirv_bn_mask_relu_fp32 = _binary_bn_mask_relu_fp32_start;
  size_t spirv_bn_mask_relu_fp32_size = _binary_bn_mask_relu_fp32_size;

  // bn_mask_relu_p32s16
  const unsigned char* spirv_bn_mask_relu_p32s16 = _binary_bn_mask_relu_p32s16_start;
  size_t spirv_bn_mask_relu_p32s16_size = _binary_bn_mask_relu_p32s16_size;

  // bn_mask_relu_p16s16
  const unsigned char* spirv_bn_mask_relu_p16s16 = _binary_bn_mask_relu_p16s16_start;
  size_t spirv_bn_mask_relu_p16s16_size = _binary_bn_mask_relu_p16s16_size;

  // bn_mask_mish_fp32
  const unsigned char* spirv_bn_mask_mish_fp32 = _binary_bn_mask_mish_fp32_start;
  size_t spirv_bn_mask_mish_fp32_size = _binary_bn_mask_mish_fp32_size;

  // bn_mask_mish_p32s16
  const unsigned char* spirv_bn_mask_mish_p32s16 = _binary_bn_mask_mish_p32s16_start;
  size_t spirv_bn_mask_mish_p32s16_size = _binary_bn_mask_mish_p32s16_size;

  // bn_mask_mish_p16s16
  const unsigned char* spirv_bn_mask_mish_p16s16 = _binary_bn_mask_mish_p16s16_start;
  size_t spirv_bn_mask_mish_p16s16_size = _binary_bn_mask_mish_p16s16_size;

  // bn_mask_mish_scale8_fp32
  const unsigned char* spirv_bn_mask_mish_scale8_fp32 = _binary_bn_mask_mish_scale8_fp32_start;
  size_t spirv_bn_mask_mish_scale8_fp32_size = _binary_bn_mask_mish_scale8_fp32_size;

  // bn_mask_mish_scale8_p32s16
  const unsigned char* spirv_bn_mask_mish_scale8_p32s16 = _binary_bn_mask_mish_scale8_p32s16_start;
  size_t spirv_bn_mask_mish_scale8_p32s16_size = _binary_bn_mask_mish_scale8_p32s16_size;

  // bn_mask_mish_scale8_p16s16
  const unsigned char* spirv_bn_mask_mish_scale8_p16s16 = _binary_bn_mask_mish_scale8_p16s16_start;
  size_t spirv_bn_mask_mish_scale8_p16s16_size = _binary_bn_mask_mish_scale8_p16s16_size;

  // bn_mask_silu_fp32
  const unsigned char* spirv_bn_mask_silu_fp32 = _binary_bn_mask_silu_fp32_start;
  size_t spirv_bn_mask_silu_fp32_size = _binary_bn_mask_silu_fp32_size;

  // bn_mask_silu_p32s16
  const unsigned char* spirv_bn_mask_silu_p32s16 = _binary_bn_mask_silu_p32s16_start;
  size_t spirv_bn_mask_silu_p32s16_size = _binary_bn_mask_silu_p32s16_size;

  // bn_mask_silu_p16s16
  const unsigned char* spirv_bn_mask_silu_p16s16 = _binary_bn_mask_silu_p16s16_start;
  size_t spirv_bn_mask_silu_p16s16_size = _binary_bn_mask_silu_p16s16_size;

  // sum_channels_fp32
  const unsigned char* spirv_sum_channels_fp32 = _binary_sum_channels_fp32_start;
  size_t spirv_sum_channels_fp32_size = _binary_sum_channels_fp32_size;

  // sum_channels_p32s16
  const unsigned char* spirv_sum_channels_p32s16 = _binary_sum_channels_p32s16_start;
  size_t spirv_sum_channels_p32s16_size = _binary_sum_channels_p32s16_size;

  // global_pooling_channels_fp32
  const unsigned char* spirv_global_pooling_channels_fp32 = _binary_global_pooling_channels_fp32_start;
  size_t spirv_global_pooling_channels_fp32_size = _binary_global_pooling_channels_fp32_size;

  // global_pooling_channels_p32s16
  const unsigned char* spirv_global_pooling_channels_p32s16 = _binary_global_pooling_channels_p32s16_start;
  size_t spirv_global_pooling_channels_p32s16_size = _binary_global_pooling_channels_p32s16_size;

  // value_head_pool_channels_fp32
  const unsigned char* spirv_value_head_pool_channels_fp32 = _binary_value_head_pool_channels_fp32_start;
  size_t spirv_value_head_pool_channels_fp32_size = _binary_value_head_pool_channels_fp32_size;

  // value_head_pool_channels_p32s16
  const unsigned char* spirv_value_head_pool_channels_p32s16 = _binary_value_head_pool_channels_p32s16_start;
  size_t spirv_value_head_pool_channels_p32s16_size = _binary_value_head_pool_channels_p32s16_size;

  // add_channel_bias_fp32
  const unsigned char* spirv_add_channel_bias_fp32 = _binary_add_channel_bias_fp32_start;
  size_t spirv_add_channel_bias_fp32_size = _binary_add_channel_bias_fp32_size;
  const unsigned char* spirv_add_channel_bias_p32s16 = _binary_add_channel_bias_p32s16_start;
  size_t spirv_add_channel_bias_p32s16_size = _binary_add_channel_bias_p32s16_size;
  const unsigned char* spirv_add_channel_bias_p16s16 = _binary_add_channel_bias_p16s16_start;
  size_t spirv_add_channel_bias_p16s16_size = _binary_add_channel_bias_p16s16_size;

  // add_channel_bias_nc_fp32
  const unsigned char* spirv_add_channel_bias_nc_identity_fp32 = _binary_add_channel_bias_nc_identity_fp32_start;
  size_t spirv_add_channel_bias_nc_identity_fp32_size = _binary_add_channel_bias_nc_identity_fp32_size;

  // add_channel_bias_nc_relu_fp32
  const unsigned char* spirv_add_channel_bias_nc_relu_fp32 = _binary_add_channel_bias_nc_relu_fp32_start;
  size_t spirv_add_channel_bias_nc_relu_fp32_size = _binary_add_channel_bias_nc_relu_fp32_size;

  // add_channel_bias_nc_mish_fp32
  const unsigned char* spirv_add_channel_bias_nc_mish_fp32 = _binary_add_channel_bias_nc_mish_fp32_start;
  size_t spirv_add_channel_bias_nc_mish_fp32_size = _binary_add_channel_bias_nc_mish_fp32_size;

  // add_channel_bias_nc_mish_scale8_fp32
  const unsigned char* spirv_add_channel_bias_nc_mish_scale8_fp32 = _binary_add_channel_bias_nc_mish_scale8_fp32_start;
  size_t spirv_add_channel_bias_nc_mish_scale8_fp32_size = _binary_add_channel_bias_nc_mish_scale8_fp32_size;


  // add_channel_bias_nc_silu_fp32
  const unsigned char* spirv_add_channel_bias_nc_silu_fp32 = _binary_add_channel_bias_nc_silu_fp32_start;
  size_t spirv_add_channel_bias_nc_silu_fp32_size = _binary_add_channel_bias_nc_silu_fp32_size;


  // extract_channel0_fp32
  const unsigned char* spirv_extract_channel0_fp32 = _binary_extract_channel0_fp32_start;
  size_t spirv_extract_channel0_fp32_size = _binary_extract_channel0_fp32_size;

  // extract_channel0_p32s16
  const unsigned char* spirv_extract_channel0_p32s16 = _binary_extract_channel0_p32s16_start;
  size_t spirv_extract_channel0_p32s16_size = _binary_extract_channel0_p32s16_size;

  // extract_channel0_p16s16
  const unsigned char* spirv_extract_channel0_p16s16 = _binary_extract_channel0_p16s16_start;
  size_t spirv_extract_channel0_p16s16_size = _binary_extract_channel0_p16s16_size;

  const unsigned char* spirv_transformer_rms_norm_subgroup_p16s16 = _binary_transformer_rms_norm_subgroup_p16s16_start;
  size_t spirv_transformer_rms_norm_subgroup_p16s16_size = _binary_transformer_rms_norm_subgroup_p16s16_size;

  const unsigned char* spirv_transformer_residual_rms_norm_subgroup_p16s16 = _binary_transformer_residual_rms_norm_subgroup_p16s16_start;
  size_t spirv_transformer_residual_rms_norm_subgroup_p16s16_size = _binary_transformer_residual_rms_norm_subgroup_p16s16_size;

  // transformer_rms_norm_fp32
  const unsigned char* spirv_transformer_rms_norm_fp32 = _binary_transformer_rms_norm_fp32_start;
  size_t spirv_transformer_rms_norm_fp32_size = _binary_transformer_rms_norm_fp32_size;
  const unsigned char* spirv_transformer_rms_norm_p32s16 = _binary_transformer_rms_norm_p32s16_start;
  size_t spirv_transformer_rms_norm_p32s16_size = _binary_transformer_rms_norm_p32s16_size;
  const unsigned char* spirv_transformer_rms_norm_p16s16 = _binary_transformer_rms_norm_p16s16_start;
  size_t spirv_transformer_rms_norm_p16s16_size = _binary_transformer_rms_norm_p16s16_size;
  const unsigned char* spirv_transformer_residual_rms_norm_p16s16 = _binary_transformer_residual_rms_norm_p16s16_start;
  size_t spirv_transformer_residual_rms_norm_p16s16_size = _binary_transformer_residual_rms_norm_p16s16_size;

  // transformer_rope_fp32
  const unsigned char* spirv_transformer_apply_rope_fp32 = _binary_transformer_apply_rope_fp32_start;
  size_t spirv_transformer_apply_rope_fp32_size = _binary_transformer_apply_rope_fp32_size;
  const unsigned char* spirv_transformer_apply_rope_p32s16 = _binary_transformer_apply_rope_p32s16_start;
  size_t spirv_transformer_apply_rope_p32s16_size = _binary_transformer_apply_rope_p32s16_size;
  const unsigned char* spirv_transformer_apply_rope_p16s16 = _binary_transformer_apply_rope_p16s16_start;
  size_t spirv_transformer_apply_rope_p16s16_size = _binary_transformer_apply_rope_p16s16_size;

  // transformer_scale_dot_product_fp32

  const unsigned char* spirv_transformer_scale_dot_product_fp32 = _binary_transformer_scale_dot_product_fp32_start;
  size_t spirv_transformer_scale_dot_product_fp32_size = _binary_transformer_scale_dot_product_fp32_size;
  const unsigned char* spirv_transformer_scale_dot_product_p32s16 = _binary_transformer_scale_dot_product_p32s16_start;
  size_t spirv_transformer_scale_dot_product_p32s16_size = _binary_transformer_scale_dot_product_p32s16_size;
  const unsigned char* spirv_transformer_scale_dot_product_p16s16 = _binary_transformer_scale_dot_product_p16s16_start;
  size_t spirv_transformer_scale_dot_product_p16s16_size = _binary_transformer_scale_dot_product_p16s16_size;

  // transformer_scale_dot_product_cooperative
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_p32s16 = _binary_transformer_scale_dot_product_cooperative_p32s16_start;
  size_t spirv_transformer_scale_dot_product_cooperative_p32s16_size = _binary_transformer_scale_dot_product_cooperative_p32s16_size;
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_p16s16 = _binary_transformer_scale_dot_product_cooperative_p16s16_start;
  size_t spirv_transformer_scale_dot_product_cooperative_p16s16_size = _binary_transformer_scale_dot_product_cooperative_p16s16_size;
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16 = _binary_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16_start;
  size_t spirv_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16_size = _binary_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16_size;
#if VULKAN_HAS_NV2_SHADER && defined(VK_KHR_cooperative_matrix) && defined(VK_NV_cooperative_matrix2)
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16 = _binary_transformer_scale_dot_product_cooperative_nhwc_register_p32s16_start;
  size_t spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16_size = _binary_transformer_scale_dot_product_cooperative_nhwc_register_p32s16_size;
#else
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16 = nullptr;
  size_t spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16_size = 0;
#endif
  const unsigned char* spirv_transformer_scale_dot_product_cooperative_nhwc_block_p32s16 = _binary_transformer_scale_dot_product_cooperative_nhwc_block_p32s16_start;
  size_t spirv_transformer_scale_dot_product_cooperative_nhwc_block_p32s16_size = _binary_transformer_scale_dot_product_cooperative_nhwc_block_p32s16_size;

  // transformer_scale_dot_product_naive_fp32
  const unsigned char* spirv_transformer_scale_dot_product_naive_fp32 = _binary_transformer_scale_dot_product_naive_fp32_start;
  size_t spirv_transformer_scale_dot_product_naive_fp32_size = _binary_transformer_scale_dot_product_naive_fp32_size;
  const unsigned char* spirv_transformer_scale_dot_product_naive_p32s16 = _binary_transformer_scale_dot_product_naive_p32s16_start;
  size_t spirv_transformer_scale_dot_product_naive_p32s16_size = _binary_transformer_scale_dot_product_naive_p32s16_size;
  const unsigned char* spirv_transformer_scale_dot_product_naive_p16s16 = _binary_transformer_scale_dot_product_naive_p16s16_start;
  size_t spirv_transformer_scale_dot_product_naive_p16s16_size = _binary_transformer_scale_dot_product_naive_p16s16_size;

  // transformer_swiglu_fp32
  const unsigned char* spirv_transformer_swiglu_fp32 = _binary_transformer_swiglu_fp32_start;
  size_t spirv_transformer_swiglu_fp32_size = _binary_transformer_swiglu_fp32_size;
  const unsigned char* spirv_transformer_swiglu_p32s16 = _binary_transformer_swiglu_p32s16_start;
  size_t spirv_transformer_swiglu_p32s16_size = _binary_transformer_swiglu_p32s16_size;
  const unsigned char* spirv_transformer_swiglu_p16s16 = _binary_transformer_swiglu_p16s16_start;
  size_t spirv_transformer_swiglu_p16s16_size = _binary_transformer_swiglu_p16s16_size;

  // transformer_spatial_rms_norm_apply_fp32
  const unsigned char* spirv_transformer_spatial_rms_norm_apply_fp32 = _binary_transformer_spatial_rms_norm_apply_fp32_start;
  size_t spirv_transformer_spatial_rms_norm_apply_fp32_size = _binary_transformer_spatial_rms_norm_apply_fp32_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_apply_p32s16 = _binary_transformer_spatial_rms_norm_apply_p32s16_start;
  size_t spirv_transformer_spatial_rms_norm_apply_p32s16_size = _binary_transformer_spatial_rms_norm_apply_p32s16_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_apply_p16s16 = _binary_transformer_spatial_rms_norm_apply_p16s16_start;
  size_t spirv_transformer_spatial_rms_norm_apply_p16s16_size = _binary_transformer_spatial_rms_norm_apply_p16s16_size;

  // transformer_spatial_rms_norm_reduce_fp32
  const unsigned char* spirv_transformer_spatial_rms_norm_reduce_fp32 = _binary_transformer_spatial_rms_norm_reduce_fp32_start;
  size_t spirv_transformer_spatial_rms_norm_reduce_fp32_size = _binary_transformer_spatial_rms_norm_reduce_fp32_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_reduce_p32s16 = _binary_transformer_spatial_rms_norm_reduce_p32s16_start;
  size_t spirv_transformer_spatial_rms_norm_reduce_p32s16_size = _binary_transformer_spatial_rms_norm_reduce_p32s16_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_reduce_p16s16 = _binary_transformer_spatial_rms_norm_reduce_p16s16_start;
  size_t spirv_transformer_spatial_rms_norm_reduce_p16s16_size = _binary_transformer_spatial_rms_norm_reduce_p16s16_size;

  // transformer_spatial_rms_norm_sum_sq_fp32
  const unsigned char* spirv_transformer_spatial_rms_norm_sum_sq_fp32 = _binary_transformer_spatial_rms_norm_sum_sq_fp32_start;
  size_t spirv_transformer_spatial_rms_norm_sum_sq_fp32_size = _binary_transformer_spatial_rms_norm_sum_sq_fp32_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_sum_sq_p32s16 = _binary_transformer_spatial_rms_norm_sum_sq_p32s16_start;
  size_t spirv_transformer_spatial_rms_norm_sum_sq_p32s16_size = _binary_transformer_spatial_rms_norm_sum_sq_p32s16_size;
  const unsigned char* spirv_transformer_spatial_rms_norm_sum_sq_p16s16 = _binary_transformer_spatial_rms_norm_sum_sq_p16s16_start;
  size_t spirv_transformer_spatial_rms_norm_sum_sq_p16s16_size = _binary_transformer_spatial_rms_norm_sum_sq_p16s16_size;

  VkResult ComputePipelines::createShaderModules() {
    struct ShaderSource {
      const unsigned char* bytes;
      size_t size;
      VkShaderModule* module;
      bool requiresFP16 = false;
      bool requiresCooperativeMatrix = false;
    };
#define XGEMM_WIDTH_SOURCES(base, mp, np, modules) \
      {spirv_##base##_##mp##1_##np##1_p32s32, spirv_##base##_##mp##1_##np##1_p32s32_size, &modules[0]}, \
      {spirv_##base##_##mp##1_##np##2_p32s32, spirv_##base##_##mp##1_##np##2_p32s32_size, &modules[1]}, \
      {spirv_##base##_##mp##1_##np##4_p32s32, spirv_##base##_##mp##1_##np##4_p32s32_size, &modules[2]}, \
      {spirv_##base##_##mp##2_##np##1_p32s32, spirv_##base##_##mp##2_##np##1_p32s32_size, &modules[3]}, \
      {spirv_##base##_##mp##2_##np##2_p32s32, spirv_##base##_##mp##2_##np##2_p32s32_size, &modules[4]}, \
      {spirv_##base##_##mp##2_##np##4_p32s32, spirv_##base##_##mp##2_##np##4_p32s32_size, &modules[5]}, \
      {spirv_##base##_##mp##4_##np##1_p32s32, spirv_##base##_##mp##4_##np##1_p32s32_size, &modules[6]}, \
      {spirv_##base##_##mp##4_##np##2_p32s32, spirv_##base##_##mp##4_##np##2_p32s32_size, &modules[7]}, \
      {spirv_##base##_##mp##4_##np##4_p32s32, spirv_##base##_##mp##4_##np##4_p32s32_size, &modules[8]}, \
      {spirv_##base##_##mp##1_##np##1_p32s16, spirv_##base##_##mp##1_##np##1_p32s16_size, &modules[9], true}, \
      {spirv_##base##_##mp##1_##np##2_p32s16, spirv_##base##_##mp##1_##np##2_p32s16_size, &modules[10], true}, \
      {spirv_##base##_##mp##1_##np##4_p32s16, spirv_##base##_##mp##1_##np##4_p32s16_size, &modules[11], true}, \
      {spirv_##base##_##mp##2_##np##1_p32s16, spirv_##base##_##mp##2_##np##1_p32s16_size, &modules[12], true}, \
      {spirv_##base##_##mp##2_##np##2_p32s16, spirv_##base##_##mp##2_##np##2_p32s16_size, &modules[13], true}, \
      {spirv_##base##_##mp##2_##np##4_p32s16, spirv_##base##_##mp##2_##np##4_p32s16_size, &modules[14], true}, \
      {spirv_##base##_##mp##4_##np##1_p32s16, spirv_##base##_##mp##4_##np##1_p32s16_size, &modules[15], true}, \
      {spirv_##base##_##mp##4_##np##2_p32s16, spirv_##base##_##mp##4_##np##2_p32s16_size, &modules[16], true}, \
      {spirv_##base##_##mp##4_##np##4_p32s16, spirv_##base##_##mp##4_##np##4_p32s16_size, &modules[17], true}, \
      {spirv_##base##_##mp##1_##np##1_p16s16, spirv_##base##_##mp##1_##np##1_p16s16_size, &modules[18], true}, \
      {spirv_##base##_##mp##1_##np##2_p16s16, spirv_##base##_##mp##1_##np##2_p16s16_size, &modules[19], true}, \
      {spirv_##base##_##mp##1_##np##4_p16s16, spirv_##base##_##mp##1_##np##4_p16s16_size, &modules[20], true}, \
      {spirv_##base##_##mp##2_##np##1_p16s16, spirv_##base##_##mp##2_##np##1_p16s16_size, &modules[21], true}, \
      {spirv_##base##_##mp##2_##np##2_p16s16, spirv_##base##_##mp##2_##np##2_p16s16_size, &modules[22], true}, \
      {spirv_##base##_##mp##2_##np##4_p16s16, spirv_##base##_##mp##2_##np##4_p16s16_size, &modules[23], true}, \
      {spirv_##base##_##mp##4_##np##1_p16s16, spirv_##base##_##mp##4_##np##1_p16s16_size, &modules[24], true}, \
      {spirv_##base##_##mp##4_##np##2_p16s16, spirv_##base##_##mp##4_##np##2_p16s16_size, &modules[25], true}, \
      {spirv_##base##_##mp##4_##np##4_p16s16, spirv_##base##_##mp##4_##np##4_p16s16_size, &modules[26], true},
#define XGEMM_DIRECT_WIDTH_SOURCES(base, mp, np, modules) \
      {spirv_##base##_##mp##1_##np##1_p32s32, spirv_##base##_##mp##1_##np##1_p32s32_size, &modules[0]}, \
      {spirv_##base##_##mp##1_##np##2_p32s32, spirv_##base##_##mp##1_##np##2_p32s32_size, &modules[1]}, \
      {spirv_##base##_##mp##1_##np##4_p32s32, spirv_##base##_##mp##1_##np##4_p32s32_size, &modules[2]}, \
      {spirv_##base##_##mp##2_##np##1_p32s32, spirv_##base##_##mp##2_##np##1_p32s32_size, &modules[3]}, \
      {spirv_##base##_##mp##2_##np##2_p32s32, spirv_##base##_##mp##2_##np##2_p32s32_size, &modules[4]}, \
      {spirv_##base##_##mp##2_##np##4_p32s32, spirv_##base##_##mp##2_##np##4_p32s32_size, &modules[5]}, \
      {spirv_##base##_##mp##4_##np##1_p32s32, spirv_##base##_##mp##4_##np##1_p32s32_size, &modules[6]}, \
      {spirv_##base##_##mp##4_##np##2_p32s32, spirv_##base##_##mp##4_##np##2_p32s32_size, &modules[7]}, \
      {spirv_##base##_##mp##4_##np##4_p32s32, spirv_##base##_##mp##4_##np##4_p32s32_size, &modules[8]},
#define HGEMM_WIDTH_SOURCES(stem, suffix, base) \
      {spirv_##stem##_vwm1_vwn1##suffix, spirv_##stem##_vwm1_vwn1##suffix##_size, &shaderModule_##base##_variants[0], true, true}, \
      {spirv_##stem##_vwm1_vwn2##suffix, spirv_##stem##_vwm1_vwn2##suffix##_size, &shaderModule_##base##_variants[1], true, true}, \
      {spirv_##stem##_vwm1_vwn4##suffix, spirv_##stem##_vwm1_vwn4##suffix##_size, &shaderModule_##base##_variants[2], true, true}, \
      {spirv_##stem##_vwm2_vwn1##suffix, spirv_##stem##_vwm2_vwn1##suffix##_size, &shaderModule_##base##_variants[3], true, true}, \
      {spirv_##stem##_vwm2_vwn2##suffix, spirv_##stem##_vwm2_vwn2##suffix##_size, &shaderModule_##base##_variants[4], true, true}, \
      {spirv_##stem##_vwm2_vwn4##suffix, spirv_##stem##_vwm2_vwn4##suffix##_size, &shaderModule_##base##_variants[5], true, true}, \
      {spirv_##stem##_vwm4_vwn1##suffix, spirv_##stem##_vwm4_vwn1##suffix##_size, &shaderModule_##base##_variants[6], true, true}, \
      {spirv_##stem##_vwm4_vwn2##suffix, spirv_##stem##_vwm4_vwn2##suffix##_size, &shaderModule_##base##_variants[7], true, true}, \
      {spirv_##stem##_vwm4_vwn4##suffix, spirv_##stem##_vwm4_vwn4##suffix##_size, &shaderModule_##base##_variants[8], true, true},
#define HGEMM_NHWC_WIDTH_SOURCES(stem, suffix, base) \
      {spirv_##stem##_vwk1_vwn1##suffix, spirv_##stem##_vwk1_vwn1##suffix##_size, &shaderModule_##base##_variants[0], true, true}, \
      {spirv_##stem##_vwk1_vwn2##suffix, spirv_##stem##_vwk1_vwn2##suffix##_size, &shaderModule_##base##_variants[1], true, true}, \
      {spirv_##stem##_vwk1_vwn4##suffix, spirv_##stem##_vwk1_vwn4##suffix##_size, &shaderModule_##base##_variants[2], true, true}, \
      {spirv_##stem##_vwk2_vwn1##suffix, spirv_##stem##_vwk2_vwn1##suffix##_size, &shaderModule_##base##_variants[3], true, true}, \
      {spirv_##stem##_vwk2_vwn2##suffix, spirv_##stem##_vwk2_vwn2##suffix##_size, &shaderModule_##base##_variants[4], true, true}, \
      {spirv_##stem##_vwk2_vwn4##suffix, spirv_##stem##_vwk2_vwn4##suffix##_size, &shaderModule_##base##_variants[5], true, true}, \
      {spirv_##stem##_vwk4_vwn1##suffix, spirv_##stem##_vwk4_vwn1##suffix##_size, &shaderModule_##base##_variants[6], true, true}, \
      {spirv_##stem##_vwk4_vwn2##suffix, spirv_##stem##_vwk4_vwn2##suffix##_size, &shaderModule_##base##_variants[7], true, true}, \
      {spirv_##stem##_vwk4_vwn4##suffix, spirv_##stem##_vwk4_vwn4##suffix##_size, &shaderModule_##base##_variants[8], true, true},
    const ShaderSource shaders[] = {
      {spirv_add_channel_bias_nc_identity_fp32, spirv_add_channel_bias_nc_identity_fp32_size, &shaderModule_add_channel_bias_nc_identity_fp32},
      {spirv_add_channel_bias_nc_mish_fp32, spirv_add_channel_bias_nc_mish_fp32_size, &shaderModule_add_channel_bias_nc_mish_fp32},
      {spirv_add_channel_bias_nc_mish_scale8_fp32, spirv_add_channel_bias_nc_mish_scale8_fp32_size, &shaderModule_add_channel_bias_nc_mish_scale8_fp32},
      {spirv_add_channel_bias_nc_relu_fp32, spirv_add_channel_bias_nc_relu_fp32_size, &shaderModule_add_channel_bias_nc_relu_fp32},
      {spirv_add_channel_bias_nc_silu_fp32, spirv_add_channel_bias_nc_silu_fp32_size, &shaderModule_add_channel_bias_nc_silu_fp32},
      {spirv_add_channel_bias_fp32, spirv_add_channel_bias_fp32_size, &shaderModule_add_channel_bias_fp32},
      {spirv_add_channel_bias_p16s16, spirv_add_channel_bias_p16s16_size, &shaderModule_add_channel_bias_p16s16, true},
      {spirv_add_channel_bias_p32s16, spirv_add_channel_bias_p32s16_size, &shaderModule_add_channel_bias_p32s16, true},
      {spirv_add_pointwise_fp32, spirv_add_pointwise_fp32_size, &shaderModule_add_pointwise_fp32},
      {spirv_add_pointwise_p16s16, spirv_add_pointwise_p16s16_size, &shaderModule_add_pointwise_p16s16, true},
      {spirv_add_pointwise_p32s16, spirv_add_pointwise_p32s16_size, &shaderModule_add_pointwise_p32s16, true},
      {spirv_bn_mask_identity_fp32, spirv_bn_mask_identity_fp32_size, &shaderModule_bn_mask_identity_fp32},
      {spirv_bn_mask_identity_p16s16, spirv_bn_mask_identity_p16s16_size, &shaderModule_bn_mask_identity_p16s16, true},
      {spirv_bn_mask_identity_p32s16, spirv_bn_mask_identity_p32s16_size, &shaderModule_bn_mask_identity_p32s16, true},
      {spirv_bn_mask_mish_fp32, spirv_bn_mask_mish_fp32_size, &shaderModule_bn_mask_mish_fp32},
      {spirv_bn_mask_mish_p16s16, spirv_bn_mask_mish_p16s16_size, &shaderModule_bn_mask_mish_p16s16, true},
      {spirv_bn_mask_mish_p32s16, spirv_bn_mask_mish_p32s16_size, &shaderModule_bn_mask_mish_p32s16, true},
      {spirv_bn_mask_mish_scale8_fp32, spirv_bn_mask_mish_scale8_fp32_size, &shaderModule_bn_mask_mish_scale8_fp32},
      {spirv_bn_mask_mish_scale8_p16s16, spirv_bn_mask_mish_scale8_p16s16_size, &shaderModule_bn_mask_mish_scale8_p16s16, true},
      {spirv_bn_mask_mish_scale8_p32s16, spirv_bn_mask_mish_scale8_p32s16_size, &shaderModule_bn_mask_mish_scale8_p32s16, true},
      {spirv_bn_mask_relu_fp32, spirv_bn_mask_relu_fp32_size, &shaderModule_bn_mask_relu_fp32},
      {spirv_bn_mask_relu_p16s16, spirv_bn_mask_relu_p16s16_size, &shaderModule_bn_mask_relu_p16s16, true},
      {spirv_bn_mask_relu_p32s16, spirv_bn_mask_relu_p32s16_size, &shaderModule_bn_mask_relu_p32s16, true},
      {spirv_bn_mask_silu_fp32, spirv_bn_mask_silu_fp32_size, &shaderModule_bn_mask_silu_fp32},
      {spirv_bn_mask_silu_p16s16, spirv_bn_mask_silu_p16s16_size, &shaderModule_bn_mask_silu_p16s16, true},
      {spirv_bn_mask_silu_p32s16, spirv_bn_mask_silu_p32s16_size, &shaderModule_bn_mask_silu_p32s16, true},
      {spirv_conv2d_fp32, spirv_conv2d_fp32_size, &shaderModule_conv2d_fp32},
      {spirv_conv2d_p16s16, spirv_conv2d_p16s16_size, &shaderModule_conv2d_p16s16, true},
      {spirv_conv2d_p32s16, spirv_conv2d_p32s16_size, &shaderModule_conv2d_p32s16, true},
      {spirv_nchw_to_nhwc_p16s16, spirv_nchw_to_nhwc_p16s16_size, &shaderModule_nchw_to_nhwc_p16s16, true},
      {spirv_nhwc_to_nchw_p16s16, spirv_nhwc_to_nchw_p16s16_size, &shaderModule_nhwc_to_nchw_p16s16, true},
      {spirv_nhwc_matrix_to_nchw_p16s16, spirv_nhwc_matrix_to_nchw_p16s16_size, &shaderModule_nhwc_matrix_to_nchw_p16s16, true},
      {spirv_hgemm_cooperative_matrix_nhwc_acc_fp16, spirv_hgemm_cooperative_matrix_nhwc_acc_fp16_size, &shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16, true, true},
      {spirv_hgemm_cooperative_matrix_nhwc_acc_fp32, spirv_hgemm_cooperative_matrix_nhwc_acc_fp32_size, &shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32, true, true},
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa0_sb0, hgemm_cooperative_matrix_nhwc_acc_fp16_sa0_sb0)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa0_sb1, hgemm_cooperative_matrix_nhwc_acc_fp16_sa0_sb1)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa1_sb0, hgemm_cooperative_matrix_nhwc_acc_fp16_sa1_sb0)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp16, _sa1_sb1, hgemm_cooperative_matrix_nhwc_acc_fp16_sa1_sb1)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa0_sb0, hgemm_cooperative_matrix_nhwc_acc_fp32_sa0_sb0)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa0_sb1, hgemm_cooperative_matrix_nhwc_acc_fp32_sa0_sb1)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa1_sb0, hgemm_cooperative_matrix_nhwc_acc_fp32_sa1_sb0)
      HGEMM_NHWC_WIDTH_SOURCES(hgemm_cooperative_matrix_nhwc_acc_fp32, _sa1_sb1, hgemm_cooperative_matrix_nhwc_acc_fp32_sa1_sb1)
      {spirv_extract_channel0_fp32, spirv_extract_channel0_fp32_size, &shaderModule_extract_channel0_fp32},
      {spirv_extract_channel0_p16s16, spirv_extract_channel0_p16s16_size, &shaderModule_extract_channel0_p16s16, true},
      {spirv_extract_channel0_p32s16, spirv_extract_channel0_p32s16_size, &shaderModule_extract_channel0_p32s16, true},
      {spirv_global_pooling_channels_fp32, spirv_global_pooling_channels_fp32_size, &shaderModule_global_pooling_channels_fp32},
      {spirv_global_pooling_channels_p32s16, spirv_global_pooling_channels_p32s16_size, &shaderModule_global_pooling_channels_p32s16, true},
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp16, _sa0_sb0, hgemm_cooperative_matrix_acc_fp16_sa0_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp16, _sa0_sb1, hgemm_cooperative_matrix_acc_fp16_sa0_sb1)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp16, _sa1_sb0, hgemm_cooperative_matrix_acc_fp16_sa1_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp16, _sa1_sb1, hgemm_cooperative_matrix_acc_fp16_sa1_sb1)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_nchw_acc_fp16, _sb0, hgemm_cooperative_matrix_nchw_acc_fp16_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_nchw_acc_fp16, _sb1, hgemm_cooperative_matrix_nchw_acc_fp16_sb1)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp32, _sa0_sb0, hgemm_cooperative_matrix_acc_fp32_sa0_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp32, _sa0_sb1, hgemm_cooperative_matrix_acc_fp32_sa0_sb1)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp32, _sa1_sb0, hgemm_cooperative_matrix_acc_fp32_sa1_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_acc_fp32, _sa1_sb1, hgemm_cooperative_matrix_acc_fp32_sa1_sb1)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_nchw_acc_fp32, _sb0, hgemm_cooperative_matrix_nchw_acc_fp32_sb0)
      HGEMM_WIDTH_SOURCES(hgemm_cooperative_matrix_nchw_acc_fp32, _sb1, hgemm_cooperative_matrix_nchw_acc_fp32_sb1)
      {spirv_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0, spirv_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0_size, &shaderModule_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0, true, true},
      {spirv_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1, spirv_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1_size, &shaderModule_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1, true, true},
      {spirv_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0, spirv_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0_size, &shaderModule_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0, true, true},
      {spirv_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1, spirv_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1_size, &shaderModule_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1, true, true},
      {spirv_sum_channels_fp32, spirv_sum_channels_fp32_size, &shaderModule_sum_channels_fp32},
      {spirv_sum_channels_p32s16, spirv_sum_channels_p32s16_size, &shaderModule_sum_channels_p32s16, true},
      {spirv_transformer_apply_rope_fp32, spirv_transformer_apply_rope_fp32_size, &shaderModule_transformer_apply_rope_fp32},
      {spirv_transformer_apply_rope_p16s16, spirv_transformer_apply_rope_p16s16_size, &shaderModule_transformer_apply_rope_p16s16, true},
      {spirv_transformer_apply_rope_p32s16, spirv_transformer_apply_rope_p32s16_size, &shaderModule_transformer_apply_rope_p32s16, true},
      {spirv_transformer_rms_norm_subgroup_p16s16, spirv_transformer_rms_norm_subgroup_p16s16_size, &shaderModule_transformer_rms_norm_subgroup_p16s16, true},
      {spirv_transformer_residual_rms_norm_subgroup_p16s16, spirv_transformer_residual_rms_norm_subgroup_p16s16_size, &shaderModule_transformer_residual_rms_norm_subgroup_p16s16, true},
      {spirv_transformer_rms_norm_fp32, spirv_transformer_rms_norm_fp32_size, &shaderModule_transformer_rms_norm_fp32},
      {spirv_transformer_rms_norm_p16s16, spirv_transformer_rms_norm_p16s16_size, &shaderModule_transformer_rms_norm_p16s16, true},
      {spirv_transformer_residual_rms_norm_p16s16, spirv_transformer_residual_rms_norm_p16s16_size, &shaderModule_transformer_residual_rms_norm_p16s16, true},
      {spirv_transformer_rms_norm_p32s16, spirv_transformer_rms_norm_p32s16_size, &shaderModule_transformer_rms_norm_p32s16, true},
      {spirv_transformer_scale_dot_product_fp32, spirv_transformer_scale_dot_product_fp32_size, &shaderModule_transformer_scale_dot_product_fp32},
      {spirv_transformer_scale_dot_product_naive_fp32, spirv_transformer_scale_dot_product_naive_fp32_size, &shaderModule_transformer_scale_dot_product_naive_fp32},
      {spirv_transformer_scale_dot_product_naive_p16s16, spirv_transformer_scale_dot_product_naive_p16s16_size, &shaderModule_transformer_scale_dot_product_naive_p16s16, true},
      {spirv_transformer_scale_dot_product_naive_p32s16, spirv_transformer_scale_dot_product_naive_p32s16_size, &shaderModule_transformer_scale_dot_product_naive_p32s16, true},
      {spirv_transformer_scale_dot_product_p16s16, spirv_transformer_scale_dot_product_p16s16_size, &shaderModule_transformer_scale_dot_product_p16s16, true},
      {spirv_transformer_scale_dot_product_p32s16, spirv_transformer_scale_dot_product_p32s16_size, &shaderModule_transformer_scale_dot_product_p32s16, true},
      {spirv_transformer_scale_dot_product_cooperative_p16s16, spirv_transformer_scale_dot_product_cooperative_p16s16_size, &shaderModule_transformer_scale_dot_product_cooperative_p16s16, true, true},
      {spirv_transformer_scale_dot_product_cooperative_p32s16, spirv_transformer_scale_dot_product_cooperative_p32s16_size, &shaderModule_transformer_scale_dot_product_cooperative_p32s16, true, true},
      {spirv_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16, spirv_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16_size, &shaderModule_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16, true, true},
      {spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16, spirv_transformer_scale_dot_product_cooperative_nhwc_register_p32s16_size, &shaderModule_transformer_scale_dot_product_cooperative_nhwc_register_p32s16, true, true},
      {spirv_transformer_scale_dot_product_cooperative_nhwc_block_p32s16, spirv_transformer_scale_dot_product_cooperative_nhwc_block_p32s16_size, &shaderModule_transformer_scale_dot_product_cooperative_nhwc_block_p32s16, true, true},
      {spirv_transformer_spatial_rms_norm_apply_fp32, spirv_transformer_spatial_rms_norm_apply_fp32_size, &shaderModule_transformer_spatial_rms_norm_apply_fp32},
      {spirv_transformer_spatial_rms_norm_apply_p16s16, spirv_transformer_spatial_rms_norm_apply_p16s16_size, &shaderModule_transformer_spatial_rms_norm_apply_p16s16, true},
      {spirv_transformer_spatial_rms_norm_apply_p32s16, spirv_transformer_spatial_rms_norm_apply_p32s16_size, &shaderModule_transformer_spatial_rms_norm_apply_p32s16, true},
      {spirv_transformer_spatial_rms_norm_reduce_fp32, spirv_transformer_spatial_rms_norm_reduce_fp32_size, &shaderModule_transformer_spatial_rms_norm_reduce_fp32},
      {spirv_transformer_spatial_rms_norm_reduce_p16s16, spirv_transformer_spatial_rms_norm_reduce_p16s16_size, &shaderModule_transformer_spatial_rms_norm_reduce_p16s16, true},
      {spirv_transformer_spatial_rms_norm_reduce_p32s16, spirv_transformer_spatial_rms_norm_reduce_p32s16_size, &shaderModule_transformer_spatial_rms_norm_reduce_p32s16, true},
      {spirv_transformer_spatial_rms_norm_sum_sq_fp32, spirv_transformer_spatial_rms_norm_sum_sq_fp32_size, &shaderModule_transformer_spatial_rms_norm_sum_sq_fp32},
      {spirv_transformer_spatial_rms_norm_sum_sq_p16s16, spirv_transformer_spatial_rms_norm_sum_sq_p16s16_size, &shaderModule_transformer_spatial_rms_norm_sum_sq_p16s16, true},
      {spirv_transformer_spatial_rms_norm_sum_sq_p32s16, spirv_transformer_spatial_rms_norm_sum_sq_p32s16_size, &shaderModule_transformer_spatial_rms_norm_sum_sq_p32s16, true},
      {spirv_transformer_swiglu_fp32, spirv_transformer_swiglu_fp32_size, &shaderModule_transformer_swiglu_fp32},
      {spirv_transformer_swiglu_p16s16, spirv_transformer_swiglu_p16s16_size, &shaderModule_transformer_swiglu_p16s16, true},
      {spirv_transformer_swiglu_p32s16, spirv_transformer_swiglu_p32s16_size, &shaderModule_transformer_swiglu_p32s16, true},
      {spirv_value_head_pool_channels_fp32, spirv_value_head_pool_channels_fp32_size, &shaderModule_value_head_pool_channels_fp32},
      {spirv_value_head_pool_channels_p32s16, spirv_value_head_pool_channels_p32s16_size, &shaderModule_value_head_pool_channels_p32s16, true},
      {spirv_winograd_input_transform_bnact_fp32, spirv_winograd_input_transform_bnact_fp32_size, &shaderModule_winograd_input_transform_bnact_fp32},
      {spirv_winograd_input_transform_bnact_p16s16, spirv_winograd_input_transform_bnact_p16s16_size, &shaderModule_winograd_input_transform_bnact_p16s16, true},
      {spirv_winograd_input_transform_bnact_p32s16, spirv_winograd_input_transform_bnact_p32s16_size, &shaderModule_winograd_input_transform_bnact_p32s16, true},
      {spirv_winograd_input_transform_fp32, spirv_winograd_input_transform_fp32_size, &shaderModule_winograd_input_transform_fp32},
      {spirv_winograd_input_transform_p16s16, spirv_winograd_input_transform_p16s16_size, &shaderModule_winograd_input_transform_p16s16, true},
      {spirv_winograd_input_transform_p32s16, spirv_winograd_input_transform_p32s16_size, &shaderModule_winograd_input_transform_p32s16, true},
      {spirv_winograd_output_transform_fp32, spirv_winograd_output_transform_fp32_size, &shaderModule_winograd_output_transform_fp32},
      {spirv_winograd_output_transform_p16s16, spirv_winograd_output_transform_p16s16_size, &shaderModule_winograd_output_transform_p16s16, true},
      {spirv_winograd_output_transform_p32s16, spirv_winograd_output_transform_p32s16_size, &shaderModule_winograd_output_transform_p32s16, true},
      XGEMM_WIDTH_SOURCES(xgemm_batched_sa0_sb0, vwm, vwn, shaderModule_xgemm_batched_variants[0])
      XGEMM_WIDTH_SOURCES(xgemm_batched_sa0_sb1, vwm, vwn, shaderModule_xgemm_batched_variants[1])
      XGEMM_WIDTH_SOURCES(xgemm_batched_sa1_sb0, vwm, vwn, shaderModule_xgemm_batched_variants[2])
      XGEMM_WIDTH_SOURCES(xgemm_batched, vwm, vwn, shaderModule_xgemm_batched_variants[3])
      XGEMM_DIRECT_WIDTH_SOURCES(xgemm_direct_batched_tt, vwmd, vwnd, shaderModule_xgemm_direct_batched_tt_variants)
      XGEMM_WIDTH_SOURCES(xgemm_strided_batched_nn, vwmd, vwnd, shaderModule_xgemm_strided_batched_nn_variants)
      XGEMM_WIDTH_SOURCES(transformer_xgemm, vwmd, vwnd, shaderModule_transformer_xgemm_variants)
    };
#undef XGEMM_DIRECT_WIDTH_SOURCES
#undef XGEMM_WIDTH_SOURCES
#undef HGEMM_WIDTH_SOURCES
#undef HGEMM_NHWC_WIDTH_SOURCES
    shaderModuleFields.clear();
    shaderModuleFields.reserve(sizeof(shaders) / sizeof(shaders[0]));
    for(const ShaderSource& shader: shaders)
      shaderModuleFields.push_back(shader.module);
    const uint32_t maxSpirvVersion = deviceInfo.apiVersion >= VK_MAKE_VERSION(1, 3, 0) ? 0x00010600u :
      deviceInfo.apiVersion >= VK_API_VERSION_1_2 ? 0x00010500u : 0x00010300u;
    for(const ShaderSource& shader: shaders) {
      if(shader.requiresFP16 &&
         (deviceInfo.shaderFloat16Int8Features.shaderFloat16 != VK_TRUE ||
          deviceInfo.storage16BitFeatures.storageBuffer16BitAccess != VK_TRUE))
        continue;
      if(shader.requiresCooperativeMatrix) {
#if defined(VK_KHR_cooperative_matrix)
        if(deviceInfo.cooperativeMatrixFeatures.cooperativeMatrix != VK_TRUE ||
           deviceInfo.vulkanMemoryModelFeatures.vulkanMemoryModel != VK_TRUE ||
           (deviceInfo.subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0 ||
           (deviceInfo.subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) == 0)
          continue;
#else
        continue;
#endif
      }
      if((shader.module == &shaderModule_transformer_rms_norm_subgroup_p16s16 ||
          shader.module == &shaderModule_transformer_residual_rms_norm_subgroup_p16s16) &&
         !canUseTransformerRMSNormSubgroup(deviceInfo, TransformerRMSNormTuneParms{
           static_cast<int>(deviceInfo.subgroupProperties.subgroupSize), 1, 4, 2}))
        continue;
      if(shader.module == &shaderModule_transformer_scale_dot_product_cooperative_nhwc_register_p32s16 &&
         !deviceInfo.canUseRegisterAttentionNHWC)
        continue;
      if(shader.module == &shaderModule_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16 &&
         ((deviceInfo.subgroupProperties.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) == 0 ||
          (deviceInfo.subgroupProperties.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0))
        continue;
      if(shader.size < 5 * sizeof(uint32_t) || shader.size % sizeof(uint32_t) != 0)
        return VK_ERROR_INITIALIZATION_FAILED;
      uint32_t header[2];
      std::memcpy(header, shader.bytes, sizeof(header));
      if(header[0] != 0x07230203u)
        return VK_ERROR_INITIALIZATION_FAILED;
      if(header[1] > maxSpirvVersion)
        continue;
      const std::vector<unsigned char> spirvBytes(shader.bytes, shader.bytes + shader.size);
      VkResult result = VK_ERROR_UNKNOWN;
      *shader.module = vk_helper::createShaderModuleFromSPIRVBytes(device, spirvBytes, &result);
      if(result != VK_SUCCESS)
        return result;
    }
    return VK_SUCCESS;
  }

  void ComputePipelines::destroyShaderModules() {
    for(VkShaderModule* shaderModule : shaderModuleFields) {
      if(*shaderModule != VK_NULL_HANDLE) {
        vkDestroyShaderModule(device, *shaderModule, nullptr);
        *shaderModule = VK_NULL_HANDLE;
      }
    }
    shaderModuleFields.clear();
  }

  ComputePipelines::ComputePipelines(
    VkDevice device_, const VulkanDeviceInfo& deviceInfo_, Logger* logger_, bool waitForDeviceIdle_
  ): device(device_), deviceInfo(deviceInfo_), logger(logger_), waitForDeviceIdle(waitForDeviceIdle_) {
    VkResult res = VK_ERROR_UNKNOWN;
    cache = vk_helper::createPipelineCache(device, &res);
    if(res != VK_SUCCESS)
      throw StringError("Failed to create Vulkan pipeline cache: " + vk_helper::vkErrorToString(res));
    res = createShaderModules();
    if(res != VK_SUCCESS) {
      destroyShaderModules();
      vkDestroyPipelineCache(device, cache, nullptr);
      cache = VK_NULL_HANDLE;
      throw StringError("Failed to create Vulkan shader modules: " + vk_helper::vkErrorToString(res));
    }
  }

  ComputePipelines::~ComputePipelines() {
    if(waitForDeviceIdle)
      vkDeviceWaitIdle(device);
    destroyPipelines();
    destroyShaderModules();
    if( cache != VK_NULL_HANDLE ) {
      vkDestroyPipelineCache(device, cache, nullptr);
      cache = VK_NULL_HANDLE;
    }
  }

  VkResult ComputePipelines::createPipelines(const VulkanTuneParams& tuneParams, int qHeadDim, int vHeadDim, bool print) {
    struct PrintGuard {
      bool& value;
      bool oldValue;
      ~PrintGuard() { value = oldValue; }
    } guard{printPipelineCreation, printPipelineCreation};
    printPipelineCreation = print;
    VkResult result;
    const bool supportsNHWC =
      tuneParams.vulkan.shouldUseNHWC && tuneParams.vulkan.canUseCooperativeMatrix &&
      tuneParams.vulkan.canUseFP16Storage && tuneParams.vulkan.canUseFP16Compute &&
      tuneParams.vulkan.shouldUseFP16Storage && tuneParams.vulkan.shouldUseFP16Compute;
    // HGemmCooperativeMatrixNHWCTuneParams transformerNHWCConvParams = tuneParams.hgemmCooperativeMatrixNHWC;
    // transformerNHWCConvParams.SA = 1;
    // transformerNHWCConvParams.SB = 1;
    const bool useConvNHWC =
      supportsNHWC &&
      tuneParams.hgemmCooperativeMatrixNHWC.isValid();
    const bool buildTransformerAttentionNHWC =
      qHeadDim > 0 && vHeadDim > 0 &&
      supportsNHWC;
    if(tuneParams.vulkan.shouldUseHgemmCooperativeMatrixNCHW &&
       tuneParams.vulkan.canUseCooperativeMatrix && tuneParams.vulkan.shouldUseFP16Storage &&
       tuneParams.hgemmCooperativeMatrixNCHW.isValid()) {
      if((result = createHgemmCooperativeMatrixNCHW(
           hgemmCooperativeMatrixNCHW, tuneParams.hgemmCooperativeMatrixNCHW
         )) != VK_SUCCESS)
        return result;
    }
    if(supportsNHWC) {
      if((result = createNchwToNhwc(nchwToNhwc)) != VK_SUCCESS) return result;
      if((result = createNhwcToNchw(nhwcToNchw)) != VK_SUCCESS) return result;
      if(useConvNHWC || tuneParams.hgemmCooperativeMatrixNHWC.isValid()) {
        if((result = createNHWCMatrixToNCHW(nhwcMatrixToNchw)) != VK_SUCCESS) return result;
        if(tuneParams.hgemmCooperativeMatrixNHWC.isValid()) {
          if((result = createHgemmCooperativeMatrixNHWC(hgemmCooperativeMatrixNHWC, tuneParams.hgemmCooperativeMatrixNHWC)) != VK_SUCCESS) return result;
          if((result = createHgemmCooperativeMatrixNHWC(transformerHgemmNHWC, tuneParams.transformerHgemmNHWC)) != VK_SUCCESS) return result;
        }
      }
    }
    if(supportsNHWC && tuneParams.vulkan.shouldUseTransformerDualGemmSwiGLU &&
       tuneParams.transformerDualGemmSwiGLU.isValid()) {
      if((result = createTransformerDualGemmSwiGLU(
           transformerDualGemmSwiGLU, tuneParams.transformerDualGemmSwiGLU
         )) != VK_SUCCESS)
        return result;
    }
    // Tile base conv no longer used.
    // createConv2dFp32();
    const bool useConvWinogradNHWC = supportsNHWC && tuneParams.hgemmCooperativeMatrixNHWC.isValid();
    if((result = createWinogradInputTransform(winogradInputTransform3x3, tuneParams.conv3x3, 3, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createWinogradInputTransform(winogradInputTransform5x5, tuneParams.conv5x5, 5, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(useConvWinogradNHWC) {
      if((result = createWinogradInputTransform(winogradInputTransform3x3NHWC, tuneParams.conv3x3, 3, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createWinogradInputTransform(winogradInputTransform5x5NHWC, tuneParams.conv5x5, 5, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    }
    struct PipelineActivation { Pipeline* pipeline; int activation; };
    const PipelineActivation winogradBnActPipelines[] = {
      {&winogradInputTransform3x3_bnact_identity, ACTIVATION_IDENTITY},
      {&winogradInputTransform3x3_bnact_relu, ACTIVATION_RELU},
      {&winogradInputTransform3x3_bnact_mish, ACTIVATION_MISH},
      {&winogradInputTransform3x3_bnact_mish_scale8, ACTIVATION_MISH_SCALE8},
      {&winogradInputTransform3x3_bnact_silu, ACTIVATION_SILU},
      {&winogradInputTransform5x5_bnact_identity, ACTIVATION_IDENTITY},
      {&winogradInputTransform5x5_bnact_relu, ACTIVATION_RELU},
      {&winogradInputTransform5x5_bnact_mish, ACTIVATION_MISH},
      {&winogradInputTransform5x5_bnact_mish_scale8, ACTIVATION_MISH_SCALE8},
      {&winogradInputTransform5x5_bnact_silu, ACTIVATION_SILU},
    };
    const PipelineActivation winogradBnActPipelinesNHWC[] = {
      {&winogradInputTransform3x3_bnact_identityNHWC, ACTIVATION_IDENTITY},
      {&winogradInputTransform3x3_bnact_reluNHWC, ACTIVATION_RELU},
      {&winogradInputTransform3x3_bnact_mishNHWC, ACTIVATION_MISH},
      {&winogradInputTransform3x3_bnact_mish_scale8NHWC, ACTIVATION_MISH_SCALE8},
      {&winogradInputTransform3x3_bnact_siluNHWC, ACTIVATION_SILU},
      {&winogradInputTransform5x5_bnact_identityNHWC, ACTIVATION_IDENTITY},
      {&winogradInputTransform5x5_bnact_reluNHWC, ACTIVATION_RELU},
      {&winogradInputTransform5x5_bnact_mishNHWC, ACTIVATION_MISH},
      {&winogradInputTransform5x5_bnact_mish_scale8NHWC, ACTIVATION_MISH_SCALE8},
      {&winogradInputTransform5x5_bnact_siluNHWC, ACTIVATION_SILU},
    };
    for(int i = 0; i < 10; i++) {
      const int convSize = i < 5 ? 3 : 5;
      const ConvTuneParams& convParams = convSize == 3 ? tuneParams.conv3x3 : tuneParams.conv5x5;
      if((result = createWinogradInputTransformBnAct(*winogradBnActPipelines[i].pipeline, convParams, convSize, winogradBnActPipelines[i].activation, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
      if(useConvWinogradNHWC && (result = createWinogradInputTransformBnAct(*winogradBnActPipelinesNHWC[i].pipeline, convParams, convSize, winogradBnActPipelinesNHWC[i].activation, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    }
    if((result = createWinogradOutputTransform(winogradOutputTransform3x3, tuneParams.conv3x3, 3, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createWinogradOutputTransform(winogradOutputTransform5x5, tuneParams.conv5x5, 5, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(useConvWinogradNHWC) {
      if((result = createWinogradOutputTransform(winogradOutputTransform3x3NHWC, tuneParams.conv3x3, 3, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createWinogradOutputTransform(winogradOutputTransform5x5NHWC, tuneParams.conv5x5, 5, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    }
    if((result = createAddPointWise(addPointWise, tuneParams.pointwise, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createXgemmDirectBatchedTT(xgemmDirectBatchedTT, tuneParams.xgemmDirect, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if(!tuneParams.vulkan.shouldUseNHWC && tuneParams.vulkan.shouldUseCooperativeMatrix &&
       tuneParams.vulkan.canUseCooperativeMatrix && tuneParams.vulkan.shouldUseFP16Storage &&
       tuneParams.hgemmCooperativeMatrix.isValid()) {
      if((result = createHgemmCooperativeMatrix(
           hgemmCooperativeMatrix, tuneParams.hgemmCooperativeMatrix
         )) != VK_SUCCESS)
        return result;
    }
    if((result = createXgemmBatched(xgemmBatchedFp32, tuneParams.xgemm, tuneParams.xgemm16, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createXgemmStridedBatched(xgemmStridedBatchedFp32, tuneParams.xgemmDirect, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createTransformerXgemm(transformerXgemm, tuneParams.transformerXgemm, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if(!tuneParams.vulkan.shouldUseNHWC) {
      for(const auto& entry: tuneParams.transformerXgemmRoleParams) {
        if(tuneParams.getTransformerXgemmState(entry.first) != TuningState::Complete)
          continue;
        auto& pipeline = transformerXgemmRolePipelines[entry.first];
        if((result = createTransformerXgemm(pipeline, entry.second, tuneParams.vulkan)) != VK_SUCCESS) return result;
      }
    }
    const bool buildNHWCPipelines = supportsNHWC;
    if((result = createBatchNormMaskIdentity(batchNormMaskIdentity, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createBatchNormMaskRelu(batchNormMaskRelu, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createBatchNormMaskMish(batchNormMaskMish, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createBatchNormMaskMishScale8(batchNormMaskMishScale8, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if((result = createBatchNormMaskSilu(batchNormMaskSilu, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines) {
      if((result = createBatchNormMaskIdentity(batchNormMaskIdentityNHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createBatchNormMaskRelu(batchNormMaskReluNHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createBatchNormMaskMish(batchNormMaskMishNHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createBatchNormMaskMishScale8(batchNormMaskMishScale8NHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createBatchNormMaskSilu(batchNormMaskSiluNHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    }
    if((result = createGlobalPoolingChannelsFp32(globalPoolingChannelsFp32, tuneParams.gPool, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines && (result = createGlobalPoolingChannelsFp32(globalPoolingChannelsFp32NHWC, tuneParams.gPool, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    for(uint32_t localSizeY = 1; localSizeY <= static_cast<uint32_t>(tuneParams.gPool.CHANNELSTRIDE); localSizeY *= 2) {
      for(uint32_t localSizeZ = 1; localSizeZ <= static_cast<uint32_t>(tuneParams.gPool.BATCHSTRIDE); localSizeZ *= 2) {
        LocalDim dim = {tuneParams.gPool.XYSTRIDE, static_cast<int>(localSizeY), static_cast<int>(localSizeZ)};
        Pipeline pipeline;
        if((result = createValueHeadPoolingChannels(pipeline, tuneParams.gPool, localSizeY, localSizeZ, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
        valueHeadPoolingChannels.emplace(dim, pipeline);
        if(buildNHWCPipelines) {
          Pipeline nhwcPipeline;
          if((result = createValueHeadPoolingChannels(nhwcPipeline, tuneParams.gPool, localSizeY, localSizeZ, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
          valueHeadPoolingChannelsNHWC.emplace(dim, nhwcPipeline);
        }
      }
    }
    for(uint32_t localSizeZ = 1; localSizeZ <= static_cast<uint32_t>(tuneParams.gPool.BATCHSTRIDE); localSizeZ *= 2) {
      LocalDim dim = {tuneParams.gPool.XYSTRIDE, 1, static_cast<int>(localSizeZ)};
      Pipeline pipeline;
      if((result = createSumChannels(pipeline, tuneParams.gPool, localSizeZ, tuneParams.vulkan)) != VK_SUCCESS) return result;
      sumChannels.emplace(dim, pipeline);
    }
    if((result = createAddChannelBias(addChannelBias, tuneParams.addChannelBiases, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines && (result = createAddChannelBias(addChannelBiasNHWC, tuneParams.addChannelBiases, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    if((result = createAddChannelBiasNCIdentity(addChannelBiasNCIdentity, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createAddChannelBiasNCRelu(addChannelBiasNCRelu, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createAddChannelBiasNCMish(addChannelBiasNCMish, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createAddChannelBiasNCMishScale8(addChannelBiasNCMishScale8, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createAddChannelBiasNCSilu(addChannelBiasNCSilu, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createExtractChannel0Fp32(
      extractChannel0Fp32,
      tuneParams.vulkan,
      false
    )) != VK_SUCCESS) return result;
    if(buildNHWCPipelines && (result = createExtractChannel0Fp32(
      extractChannel0Fp32NHWC,
      tuneParams.vulkan,
      true
    )) != VK_SUCCESS) return result;
    if((result = createTransformerRMSNorm(transformerRmsNorm, tuneParams.rmsNorm, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines) {
      if((result = createTransformerRMSNorm(transformerRmsNormNHWC, tuneParams.rmsNorm, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if((result = createTransformerRMSNorm(transformerPreNormNHWC, tuneParams.transformerPreNorm, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      if(tuneParams.residualPreNormChoice != ResidualPreNormChoice::Disabled &&
         tuneParams.vulkan.shouldUseFP16Storage && tuneParams.vulkan.shouldUseFP16Compute &&
         (result = createTransformerRMSNorm(transformerResidualRmsNormNHWC, tuneParams.residualPreNormParams(), tuneParams.vulkan, true, true)) != VK_SUCCESS) return result;
    }
    if((result = createTransformerApplyRoPE(transformerApplyRoPE, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines) {
      if((result = createTransformerApplyRoPE(transformerApplyRoPENHWC, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    }
    if((result = createTransformerSwiGLU(transformerSwiGLU, tuneParams.pointwise, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createTransformerSpatialRMSNormApply(transformerSpatialRMSNormApply, tuneParams.spatialRMSNorm, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines && (result = createTransformerSpatialRMSNormApply(transformerSpatialRMSNormApplyNHWC, tuneParams.spatialRMSNorm, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
    if((result = createTransformerSpatialRMSNormReduce(transformerSpatialRMSNormReduce, tuneParams.spatialRMSNorm, tuneParams.vulkan)) != VK_SUCCESS) return result;
    if((result = createTransformerSpatialRMSNormSumSq(transformerSpatialRMSNormSumSq, tuneParams.spatialRMSNorm, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
    if(buildNHWCPipelines && (result = createTransformerSpatialRMSNormSumSq(transformerSpatialRMSNormSumSqNHWC, tuneParams.spatialRMSNorm, tuneParams.vulkan, true)) != VK_SUCCESS) return result;

    if ( qHeadDim > 0 && vHeadDim > 0 ) {
      result = tuneParams.transformer.USE_TILED_ATTN
        ? createTransformerScaleDotProduct(transformerScaleDotProduct, tuneParams.transformer, qHeadDim, vHeadDim, tuneParams.vulkan)
        : createTransformerScaleDotProductNaive(transformerScaleDotProductNaive, qHeadDim, vHeadDim, tuneParams.vulkan);
      if(result != VK_SUCCESS)
        return result;
      if(tuneParams.vulkan.shouldUseTransformerCooperativeMatrixNCHW &&
         tuneParams.transformerCooperativeMatrixNCHW.isValid()) {
        if((result = createTransformerScaleDotProductCooperative(transformerScaleDotProductCooperative, tuneParams.transformerCooperativeMatrixNCHW, qHeadDim, vHeadDim, tuneParams.vulkan, false)) != VK_SUCCESS) return result;
      }
      if(buildTransformerAttentionNHWC && tuneParams.vulkan.shouldUseTransformerCooperativeMatrixNHWC) {
        if((result = createTransformerScaleDotProductCooperative(transformerScaleDotProductCooperativeNHWC, tuneParams.transformerCooperativeMatrixNHWC, qHeadDim, vHeadDim, tuneParams.vulkan, true)) != VK_SUCCESS) return result;
      }
    }
    return VK_SUCCESS;
  }

  void ComputePipelines::destroyPipelines() {
    destroyPipeline(conv2dFp32);
    destroyPipeline(hgemmCooperativeMatrix);
    destroyPipeline(hgemmCooperativeMatrixNCHW);
    destroyPipeline(hgemmCooperativeMatrixNHWC);
    destroyPipeline(transformerHgemmNHWC);
    destroyPipeline(nhwcMatrixToNchw);
    destroyPipeline(nchwToNhwc);
    destroyPipeline(nhwcToNchw);
    destroyPipeline(addPointWise);
    destroyPipeline(winogradInputTransform3x3);
    destroyPipeline(winogradInputTransform5x5);
    destroyPipeline(winogradInputTransform3x3NHWC);
    destroyPipeline(winogradInputTransform5x5NHWC);
    destroyPipeline(winogradInputTransform3x3_bnact_identity);
    destroyPipeline(winogradInputTransform3x3_bnact_relu);
    destroyPipeline(winogradInputTransform3x3_bnact_mish);
    destroyPipeline(winogradInputTransform3x3_bnact_mish_scale8);
    destroyPipeline(winogradInputTransform3x3_bnact_silu);
    destroyPipeline(winogradInputTransform5x5_bnact_identity);
    destroyPipeline(winogradInputTransform5x5_bnact_relu);
    destroyPipeline(winogradInputTransform5x5_bnact_mish);
    destroyPipeline(winogradInputTransform5x5_bnact_mish_scale8);
    destroyPipeline(winogradInputTransform5x5_bnact_silu);
    destroyPipeline(winogradInputTransform3x3_bnact_identityNHWC);
    destroyPipeline(winogradInputTransform3x3_bnact_reluNHWC);
    destroyPipeline(winogradInputTransform3x3_bnact_mishNHWC);
    destroyPipeline(winogradInputTransform3x3_bnact_mish_scale8NHWC);
    destroyPipeline(winogradInputTransform3x3_bnact_siluNHWC);
    destroyPipeline(winogradInputTransform5x5_bnact_identityNHWC);
    destroyPipeline(winogradInputTransform5x5_bnact_reluNHWC);
    destroyPipeline(winogradInputTransform5x5_bnact_mishNHWC);
    destroyPipeline(winogradInputTransform5x5_bnact_mish_scale8NHWC);
    destroyPipeline(winogradInputTransform5x5_bnact_siluNHWC);
    destroyPipeline(winogradOutputTransform3x3);
    destroyPipeline(winogradOutputTransform5x5);
    destroyPipeline(winogradOutputTransform3x3NHWC);
    destroyPipeline(winogradOutputTransform5x5NHWC);
    destroyPipeline(xgemmDirectBatchedTT);
    destroyPipeline(xgemmStridedBatchedFp32);
    destroyPipeline(transformerXgemm);
    for(auto& entry: transformerXgemmRolePipelines)
      destroyPipeline(entry.second);
    destroyPipeline(xgemmBatchedFp32);
    destroyPipeline(batchNormMaskIdentity);
    destroyPipeline(batchNormMaskIdentityNHWC);
    destroyPipeline(batchNormMaskRelu);
    destroyPipeline(batchNormMaskReluNHWC);
    destroyPipeline(batchNormMaskMish);
    destroyPipeline(batchNormMaskMishNHWC);
    destroyPipeline(batchNormMaskMishScale8);
    destroyPipeline(batchNormMaskMishScale8NHWC);
    destroyPipeline(batchNormMaskSilu);
    destroyPipeline(batchNormMaskSiluNHWC);
    destroyPipeline(batchNormMaskSiluNCHW);
    destroyPipeline(globalPoolingChannelsFp32);
    destroyPipeline(globalPoolingChannelsFp32NHWC);

    for ( auto it : valueHeadPoolingChannels ) {
      destroyPipeline(it.second);
    }
    valueHeadPoolingChannels.clear();
    for ( auto it : valueHeadPoolingChannelsNHWC ) {
      destroyPipeline(it.second);
    }
    valueHeadPoolingChannelsNHWC.clear();
    for ( auto it : sumChannels ) {
      destroyPipeline(it.second);
    }
    sumChannels.clear();
    destroyPipeline(addChannelBias);
    destroyPipeline(addChannelBiasNHWC);
    destroyPipeline(addChannelBiasNCIdentity);
    destroyPipeline(addChannelBiasNCRelu);
    destroyPipeline(addChannelBiasNCMish);
    destroyPipeline(addChannelBiasNCMishScale8);
    destroyPipeline(addChannelBiasNCSilu);
    destroyPipeline(extractChannel0Fp32);
    destroyPipeline(extractChannel0Fp32NHWC);

    destroyPipeline(transformerRmsNorm);
    destroyPipeline(transformerRmsNormNHWC);
    destroyPipeline(transformerPreNormNHWC);
    destroyPipeline(transformerResidualRmsNormNHWC);
    destroyPipeline(transformerApplyRoPE);
    destroyPipeline(transformerApplyRoPENHWC);
    destroyPipeline(transformerScaleDotProduct);
    destroyPipeline(transformerScaleDotProductCooperative);
    destroyPipeline(transformerScaleDotProductCooperativeNHWC);
    destroyPipeline(transformerScaleDotProductNaive);
    destroyPipeline(transformerSwiGLU);
    destroyPipeline(transformerDualGemmSwiGLU);
    destroyPipeline(transformerSpatialRMSNormApply);
    destroyPipeline(transformerSpatialRMSNormApplyNHWC);
    destroyPipeline(transformerSpatialRMSNormReduce);
    destroyPipeline(transformerSpatialRMSNormSumSq);
    destroyPipeline(transformerSpatialRMSNormSumSqNHWC);
  }

  /**
   * @brief cleanup pipeline resources
   */
  void ComputePipelines::destroyPipeline(Pipeline& pipeline) {
    if( pipeline.pipeline != VK_NULL_HANDLE ) {
      vkDestroyPipeline(device, pipeline.pipeline, nullptr);
      pipeline.pipeline = VK_NULL_HANDLE;
    }

    if ( pipeline.layout != VK_NULL_HANDLE ) {
      vkDestroyPipelineLayout(device, pipeline.layout, nullptr);
      pipeline.layout = VK_NULL_HANDLE;
    }

    if ( pipeline.descriptorSetLayout != VK_NULL_HANDLE ) {
      vkDestroyDescriptorSetLayout(device, pipeline.descriptorSetLayout, nullptr);
      pipeline.descriptorSetLayout = VK_NULL_HANDLE;
    }
    pipeline.name.clear();
  }

  VkResult ComputePipelines::createPipeline(
    std::string pipelineName,
    VkShaderModule shaderModule,
    size_t bindingSize,
    uint32_t pushConstantSize,
    Pipeline &outPipeline,
    VkSpecializationInfo* specializationInfo,
    uint32_t localSizeX,
    uint32_t localSizeY,
    uint32_t localSizeZ,
    VkPipelineShaderStageCreateFlags stageFlags
  ) {
    const auto& limits = deviceInfo.properties.limits;
    if(localSizeX == 0 || localSizeY == 0 || localSizeZ == 0 ||
       localSizeX > limits.maxComputeWorkGroupSize[0] || localSizeY > limits.maxComputeWorkGroupSize[1] ||
       localSizeZ > limits.maxComputeWorkGroupSize[2] ||
       static_cast<uint64_t>(localSizeX) * localSizeY * localSizeZ > limits.maxComputeWorkGroupInvocations)
      return VK_ERROR_INITIALIZATION_FAILED;
    VkResult res = VK_ERROR_UNKNOWN;
    if(shaderModule == VK_NULL_HANDLE)
      return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    const auto fail = [&](VkResult result) {
      if(pipeline != VK_NULL_HANDLE)
        vkDestroyPipeline(device,pipeline,nullptr);
      if(layout != VK_NULL_HANDLE)
        vkDestroyPipelineLayout(device,layout,nullptr);
      if(descriptorSetLayout != VK_NULL_HANDLE)
        vkDestroyDescriptorSetLayout(device,descriptorSetLayout,nullptr);
      return result;
    };
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    for ( size_t i = 0 ; i < bindingSize ; i++ ) {
      bindings.push_back(
        vk_helper::descriptorSetLayoutBinding(
          static_cast<uint32_t>(i),
          VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
        )
      );
    }

    descriptorSetLayout = vk_helper::createDescriptorSetLayout(device,bindings,&res);
    if(res != VK_SUCCESS)
      return fail(res);

    std::vector<VkPushConstantRange> pushConstants;
    VkPushConstantRange pushConstant = {};

    if ( pushConstantSize > 0 ) {
      pushConstant.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      pushConstant.offset = 0;
      pushConstant.size = static_cast<uint32_t>(pushConstantSize);
      pushConstants.push_back(pushConstant);
    }
    layout = vk_helper::createPipelineLayout(device,{ descriptorSetLayout }, pushConstants, &res);
    if(res != VK_SUCCESS)
      return fail(res);

    pipeline = vk_helper::createComputePipeline(
      device, layout, cache, shaderModule, &res, specializationInfo, "main", stageFlags
    );

    if(res != VK_SUCCESS)
      return fail(res);
    outPipeline.descriptorSetLayout = descriptorSetLayout;
    outPipeline.layout = layout;
    outPipeline.pipeline = pipeline;
    outPipeline.name = pipelineName;
    outPipeline.localSizeX = localSizeX;
    outPipeline.localSizeY = localSizeY;
    outPipeline.localSizeZ = localSizeZ;
    outPipeline.bindingCount = static_cast<uint32_t>(bindingSize);
    outPipeline.pushConstantSize = pushConstantSize;
    if(printPipelineCreation) {
      const std::string message = "Built Vulkan compute pipeline with shader: " + pipelineName;
      if(logger != nullptr)
        logger->write(message);
      if(logger == nullptr || (!logger->isLoggingToStdout() && !logger->isLoggingToStderr()))
        std::cerr << message << std::endl;
    }
    return VK_SUCCESS;
  }

  /**
   * @brief Create a Conv2d Fp32 object
  */
  // void ComputePipelines::createConv2dFp32() {
    // auto spec = Conv2DSpec();
    // SpecializationData specData(spec);
    // createPipeline("Conv2dFp32", shaderModule_conv2d_fp32, 3, sizeof(Conv2DPushConstantParams), conv2dFp32, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  // }

  VkResult ComputePipelines::createWinogradInputTransform(Pipeline& pipeline, const ConvTuneParams& tuneParams, int convSize, const VulkanParams& vulkanParams, bool useNHWC) {
    WinogradInputTransformSpec spec;
    spec.localSizeX = useNHWC ? tuneParams.inputTransformNHWCLocalXSize : tuneParams.inputTransformLocalXSize;
    spec.localSizeY = useNHWC ? tuneParams.inputTransformNHWCLocalYSize : tuneParams.inputTransformLocalYSize;
    spec.localSizeZ = 1;
    spec.inTileYSize = static_cast<int>(tuneParams.inTileYSize);
    spec.inTileXSize = static_cast<int>(tuneParams.inTileXSize);
    spec.outTileYSize = static_cast<int>(tuneParams.outTileYSize);
    spec.outTileXSize = static_cast<int>(tuneParams.outTileXSize);
    spec.inTileYOffset = -convSize / 2;
    spec.inTileXOffset = -convSize / 2;
    spec.convY = convSize;
    spec.convX = convSize;
    spec.useNHWC = useNHWC ? 1u : 0u;
    std::vector<int32_t> specData = vk_helper::createSpecData(&spec, sizeof(spec));
    std::vector<VkSpecializationMapEntry> specEntry = vk_helper::createSpecMapEntries(specData.size());
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, specEntry);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("winograd_input_transform_p16s16", shaderModule_winograd_input_transform_p16s16, 2, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("winograd_input_transform_p32s16", shaderModule_winograd_input_transform_p32s16, 2, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("winograd_input_transform_fp32", shaderModule_winograd_input_transform_fp32, 2, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createNchwToNhwc(Pipeline& pipeline) {
    return createPipeline(
      "nchw_to_nhwc_p16s16",
      shaderModule_nchw_to_nhwc_p16s16,
      2,
      sizeof(NCHWNHWCParams),
      pipeline,
      nullptr,
      128,
      1,
      1
    );
  }

  VkResult ComputePipelines::createNhwcToNchw(Pipeline& pipeline) {
    return createPipeline(
      "nhwc_to_nchw_p16s16",
      shaderModule_nhwc_to_nchw_p16s16,
      2,
      sizeof(NCHWNHWCParams),
      pipeline,
      nullptr,
      128,
      1,
      1
    );
  }

  VkResult ComputePipelines::createNHWCMatrixToNCHW(Pipeline& pipeline) {
    return createPipeline(
      "nhwc_matrix_to_nchw_p16s16",
      shaderModule_nhwc_matrix_to_nchw_p16s16,
      2,
      sizeof(NHWCMatrixToNCHWParams),
      pipeline,
      nullptr,
      128,
      1,
      1
    );
  }

  VkResult ComputePipelines::createHgemmCooperativeMatrixNHWC(
    Pipeline& pipeline,
    const HGemmCooperativeMatrixNHWCTuneParams& tuneParams
  ) {
    // Direct cooperative-matrix loads from storage buffers produced input-dependent
    // corruption on NVIDIA even though dense synthetic tuning inputs passed. Stage
    // both operands through workgroup memory for every generic NHWC GEMM pipeline.
    HGemmCooperativeMatrixNHWCTuneParams pipelineParams = tuneParams;
    pipelineParams.SA = 1;
    pipelineParams.SB = 1;
    if(!isValidCooperativeMatrixConfig(deviceInfo, pipelineParams))
      return VK_ERROR_INITIALIZATION_FAILED;
    HGemmCooperativeMatrixSpec spec;
    spec.localSizeX = static_cast<uint32_t>(pipelineParams.MWAVE / pipelineParams.MWARP) * pipelineParams.subgroupSize;
    spec.localSizeY = static_cast<uint32_t>(pipelineParams.NWAVE / pipelineParams.NWARP);
    spec.localSizeZ = 1;
    spec.MSize = pipelineParams.MWARP;
    spec.NSize = pipelineParams.NWARP;
    spec.KSize = pipelineParams.KDIM;
    spec.MWG = pipelineParams.MWG;
    spec.NWG = pipelineParams.NWG;
    spec.KWG = pipelineParams.KWG;
    spec.MWAVE = pipelineParams.MWAVE;
    spec.NWAVE = pipelineParams.NWAVE;
    SpecializationData specData(spec);
    VkShaderModule* shaderModules = nullptr;
    const char* shaderSuffix = nullptr;
    const char* shaderStem = pipelineParams.accType == 32
      ? "hgemm_cooperative_matrix_nhwc_acc_fp32"
      : "hgemm_cooperative_matrix_nhwc_acc_fp16";
    switch((pipelineParams.SA << 1) | pipelineParams.SB) {
      case 0:
        shaderSuffix = "_sa0_sb0";
        shaderModules = pipelineParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32_sa0_sb0_variants
          : shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16_sa0_sb0_variants;
        break;
      case 1:
        shaderSuffix = "_sa0_sb1";
        shaderModules = pipelineParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32_sa0_sb1_variants
          : shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16_sa0_sb1_variants;
        break;
      case 2:
        shaderSuffix = "_sa1_sb0";
        shaderModules = pipelineParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32_sa1_sb0_variants
          : shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16_sa1_sb0_variants;
        break;
      case 3:
        shaderSuffix = "_sa1_sb1";
        shaderModules = pipelineParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32_sa1_sb1_variants
          : shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16_sa1_sb1_variants;
        break;
      default:
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const int variant = hgemmVariantIndex(pipelineParams.VWK, pipelineParams.VWN);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    const std::string name = hgemmNHWCVariantName(
      shaderStem, shaderSuffix, pipelineParams.VWK, pipelineParams.VWN
    );
    return createPipeline(
      name, shaderModules[variant],
      3,
      sizeof(HGemmCooperativeMatrixNHWCParams),
      pipeline,
      &specData.info,
      spec.localSizeX,
      spec.localSizeY,
      spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createHgemmCooperativeMatrixNHWC(
    Pipeline& pipeline,
    const HGemmCooperativeMatrixNCHWTuneParams& tuneParams
  ) {
    if(!isValidCooperativeMatrixConfig(deviceInfo, tuneParams))
      return VK_ERROR_INITIALIZATION_FAILED;
    HGemmCooperativeMatrixNCHWSpec spec;
    spec.localSizeX = static_cast<uint32_t>(tuneParams.MWAVE / tuneParams.MWARP) * tuneParams.subgroupSize;
    spec.localSizeY = static_cast<uint32_t>(tuneParams.NWAVE / tuneParams.NWARP);
    spec.localSizeZ = 1;
    spec.MSize = tuneParams.MWARP;
    spec.NSize = tuneParams.NWARP;
    spec.KSize = tuneParams.KDIM;
    spec.MWG = tuneParams.MWG;
    spec.NWG = tuneParams.NWG;
    spec.KWG = tuneParams.KWG;
    spec.MWAVE = tuneParams.MWAVE;
    spec.NWAVE = tuneParams.NWAVE;
    SpecializationData specData(spec);
    return createPipeline(
      tuneParams.accType == 32
        ? "hgemm_cooperative_matrix_nhwc_1x1_acc_fp32"
        : "hgemm_cooperative_matrix_nhwc_1x1_acc_fp16",
      tuneParams.accType == 32
        ? shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp32
        : shaderModule_hgemm_cooperative_matrix_nhwc_acc_fp16,
      3,
      sizeof(HGemmCooperativeMatrixNHWCParams),
      pipeline,
      &specData.info,
      spec.localSizeX,
      spec.localSizeY,
      spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createWinogradInputTransformBnAct(Pipeline& pipeline, const ConvTuneParams& tuneParams, int convSize, int activation, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = WinogradInputTransformBnActSpec();
    spec.localSizeX = useNHWC ? tuneParams.inputTransformNHWCLocalXSize : tuneParams.inputTransformLocalXSize;
    spec.localSizeY = useNHWC ? tuneParams.inputTransformNHWCLocalYSize : tuneParams.inputTransformLocalYSize;
    spec.localSizeZ = 1;
    spec.inTileYSize = static_cast<int>(tuneParams.inTileYSize);
    spec.inTileXSize = static_cast<int>(tuneParams.inTileXSize);
    spec.outTileYSize = static_cast<int>(tuneParams.outTileYSize);
    spec.outTileXSize = static_cast<int>(tuneParams.outTileXSize);
    spec.inTileYOffset = -convSize / 2;
    spec.inTileXOffset = -convSize / 2;
    spec.convY = convSize;
    spec.convX = convSize;
    spec.activation = activation;
    spec.useNHWC = useNHWC ? 1u : 0u;
    std::vector<int32_t> specData = vk_helper::createSpecData(&spec, sizeof(spec));
    std::vector<VkSpecializationMapEntry> specEntry = vk_helper::createSpecMapEntries(specData.size());
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, specEntry);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("winograd_input_transform_bnact_p16s16", shaderModule_winograd_input_transform_bnact_p16s16, 5, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("winograd_input_transform_bnact_p32s16", shaderModule_winograd_input_transform_bnact_p32s16, 5, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("winograd_input_transform_bnact_fp32", shaderModule_winograd_input_transform_bnact_fp32, 5, sizeof(WinogradInputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createWinogradOutputTransform(Pipeline& pipeline, const ConvTuneParams& tuneParams, int convSize, const VulkanParams& vulkanParams, bool useNHWC) {
    WinogradOutputTransformSpec spec;
    spec.localSizeX = useNHWC ? tuneParams.outputTransformNHWCLocalXSize : tuneParams.outputTransformLocalXSize;
    spec.localSizeY = useNHWC ? tuneParams.outputTransformNHWCLocalYSize : tuneParams.outputTransformLocalYSize;
    spec.localSizeZ = useNHWC ? 1u : tuneParams.outputTransformLocalZSize;
    spec.outTileXSize = tuneParams.outTileXSize;
    spec.outTileYSize = tuneParams.outTileYSize;
    spec.inTileXSize = tuneParams.inTileXSize;
    spec.inTileYSize = tuneParams.inTileYSize;
    spec.convY = convSize;
    spec.useNHWC = useNHWC ? 1u : 0u;
    std::vector<int32_t> specData = vk_helper::createSpecData(&spec, sizeof(spec));
    std::vector<VkSpecializationMapEntry> specEntry = vk_helper::createSpecMapEntries(specData.size());
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, specEntry);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("winograd_output_transform_p16s16", shaderModule_winograd_output_transform_p16s16, 2, sizeof(WinogradOutputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("winograd_output_transform_p32s16", shaderModule_winograd_output_transform_p32s16, 2, sizeof(WinogradOutputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("winograd_output_transform_fp32", shaderModule_winograd_output_transform_fp32, 2, sizeof(WinogradOutputTransformParams), pipeline, &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  /**
   * @brief Create a Conv2d3x3 Bn + Identity Activation fused Fp32 objects.
   */
  // void ComputePipelines::createConv2d3x3BnFp32() {
  //   createPipeline("Conv2d3x3BnFp32", shaderModule_conv2d_3x3_bn_fp32, 3, sizeof(Conv2DPushConstantParams), conv2d3x3BnFp32);
  // }

  /**
   * @brief Create a Conv2d3x3 Bn + ReLU Activation fused Fp32 objects.
   */
  // void ComputePipelines::createConv2d3x3BnReluFp32() {
  //   createPipeline("Conv2d3x3BnReluFp32", shaderModule_conv2d_3x3_bn_relu_fp32,   3, sizeof(Conv2DPushConstantParams), conv2d3x3BnReluFp32);
  // }
  /**
   * @brief Create a Conv2d3x3 Bn Mish Fp32 object
   */
  // void ComputePipelines::createConv2d3x3BnMishFp32() {
  //   createPipeline("Conv2d3x3BnMishFp32", vk_shader::spirv_conv2d_3x3_bn_mish_fp32,vk_shader::spirv_conv2d_3x3_bn_mish_fp32_size, 3, sizeof(Conv2DPushConstantParams), conv2d3x3BnMishFp32);
  // }

  /**
   * @brief Create a Conv2d5x5 Bn + Identity Activation fused Fp32 objects.
   */
  // void ComputePipelines::createConv2d5x5BnFp32() {
  //   createPipeline("Conv2d5x5BnFp32", shaderModule_conv2d_5x5_bn_fp32, 3, sizeof(Conv2DPushConstantParams), conv2d5x5BnFp32);
  // }

  /**
   * @brief Create a Conv2d5x5 Bn + ReLU Activation fused Fp32 objects.
   */
  // void ComputePipelines::createConv2d5x5BnReluFp32() {
  //   createPipeline("Conv2d5x5BnReluFp32",shaderModule_conv2d_5x5_bn_relu_fp32, 3, sizeof(Conv2DPushConstantParams), conv2d5x5BnReluFp32);
  // }

  /**
   * @brief Create a Conv2d5x5 Bn Mish Fp32 object
   */
  // void ComputePipelines::createConv2d5x5BnMishFp32() {
  //   createPipeline("Conv2d5x5BnMishFp32",shaderModule_conv2d_5x5_bn_mish_fp32, 3, sizeof(Conv2DPushConstantParams), conv2d5x5BnMishFp32);
  // }

  /**
   * @brief Create a Add Point Wise object
   */
  VkResult ComputePipelines::createAddPointWise(Pipeline& pipeline, const AddPointWiseTuneParams& tuneParams, const VulkanParams& vulkanParams) {
    auto spec = AddPointWiseSpec();
    spec.ELTS_PER_THREAD = tuneParams.ELTS_PER_THREAD;
    spec.localSizeX = tuneParams.LOCAL_SIZE;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("add_pointwise_p16s16", shaderModule_add_pointwise_p16s16, 2, sizeof(AddPointWiseParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("add_pointwise_p32s16", shaderModule_add_pointwise_p32s16, 2, sizeof(AddPointWiseParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("add_pointwise_fp32", shaderModule_add_pointwise_fp32, 2, sizeof(AddPointWiseParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createHgemmCooperativeMatrix(Pipeline& pipeline, const HGemmCooperativeMatrixTuneParams& tuneParams) {
    if(!isValidCooperativeMatrixConfig(deviceInfo, tuneParams))
      return VK_ERROR_INITIALIZATION_FAILED;

    HGemmCooperativeMatrixSpec spec;
    spec.localSizeX = static_cast<uint32_t>(tuneParams.MWAVE / tuneParams.MWARP) * tuneParams.subgroupSize;
    spec.localSizeY = static_cast<uint32_t>(tuneParams.NWAVE / tuneParams.NWARP);
    spec.localSizeZ = 1;
    spec.MSize = tuneParams.MWARP;
    spec.NSize = tuneParams.NWARP;
    spec.KSize = tuneParams.KDIM;
    spec.MWG = tuneParams.MWG;
    spec.NWG = tuneParams.NWG;
    spec.KWG = tuneParams.KWG;
    spec.MWAVE = tuneParams.MWAVE;
    spec.NWAVE = tuneParams.NWAVE;
    SpecializationData specData(spec);

    VkShaderModule* shaderModules = nullptr;
    const char* shaderSuffix = nullptr;
    const char* shaderStem = tuneParams.accType == 32
      ? "hgemm_cooperative_matrix_acc_fp32"
      : "hgemm_cooperative_matrix_acc_fp16";
    // SA/SB are compile-time choices, so select the matching SPIR-V module.
    // Do not silently map an invalid combination to the SA1/SB1 binary.
    switch((tuneParams.SA << 1) | tuneParams.SB) {
      case 0:
        shaderSuffix = "_sa0_sb0";
        shaderModules = tuneParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_acc_fp32_sa0_sb0_variants
          : shaderModule_hgemm_cooperative_matrix_acc_fp16_sa0_sb0_variants;
        break;
      case 1:
        shaderSuffix = "_sa0_sb1";
        shaderModules = tuneParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_acc_fp32_sa0_sb1_variants
          : shaderModule_hgemm_cooperative_matrix_acc_fp16_sa0_sb1_variants;
        break;
      case 2:
        shaderSuffix = "_sa1_sb0";
        shaderModules = tuneParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_acc_fp32_sa1_sb0_variants
          : shaderModule_hgemm_cooperative_matrix_acc_fp16_sa1_sb0_variants;
        break;
      case 3:
        shaderSuffix = "_sa1_sb1";
        shaderModules = tuneParams.accType == 32
          ? shaderModule_hgemm_cooperative_matrix_acc_fp32_sa1_sb1_variants
          : shaderModule_hgemm_cooperative_matrix_acc_fp16_sa1_sb1_variants;
        break;
      default:
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    const int variant = hgemmVariantIndex(tuneParams.VWM, tuneParams.VWN);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    const std::string name = hgemmVariantName(shaderStem, shaderSuffix, tuneParams.VWM, tuneParams.VWN);
    return createPipeline(
      name, shaderModules[variant], 3, sizeof(HGemmCooperativeMatrixParams), pipeline,
      &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createHgemmCooperativeMatrixNCHW(Pipeline& pipeline, const HGemmCooperativeMatrixNCHWTuneParams& tuneParams) {
    if(!isValidCooperativeMatrixConfig(deviceInfo, tuneParams))
      return VK_ERROR_INITIALIZATION_FAILED;

    HGemmCooperativeMatrixNCHWSpec spec;
    spec.localSizeX = static_cast<uint32_t>(tuneParams.MWAVE / tuneParams.MWARP) * tuneParams.subgroupSize;
    spec.localSizeY = static_cast<uint32_t>(tuneParams.NWAVE / tuneParams.NWARP);
    spec.localSizeZ = 1;
    spec.MSize = tuneParams.MWARP;
    spec.NSize = tuneParams.NWARP;
    spec.KSize = tuneParams.KDIM;
    spec.MWG = tuneParams.MWG;
    spec.NWG = tuneParams.NWG;
    spec.KWG = tuneParams.KWG;
    spec.MWAVE = tuneParams.MWAVE;
    spec.NWAVE = tuneParams.NWAVE;
    SpecializationData specData(spec);

    const int variant = hgemmVariantIndex(tuneParams.VWM, tuneParams.VWN);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    const char* shaderSuffix = nullptr;
    const char* shaderStem = tuneParams.accType == 32
      ? "hgemm_cooperative_matrix_nchw_acc_fp32"
      : "hgemm_cooperative_matrix_nchw_acc_fp16";
    VkShaderModule* shaderModules = nullptr;
    if(tuneParams.SB == 1) {
      shaderSuffix = "_sb1";
      shaderModules = tuneParams.accType == 32
        ? shaderModule_hgemm_cooperative_matrix_nchw_acc_fp32_sb1_variants
        : shaderModule_hgemm_cooperative_matrix_nchw_acc_fp16_sb1_variants;
    }
    else {
      shaderSuffix = "_sb0";
      shaderModules = tuneParams.accType == 32
        ? shaderModule_hgemm_cooperative_matrix_nchw_acc_fp32_sb0_variants
        : shaderModule_hgemm_cooperative_matrix_nchw_acc_fp16_sb0_variants;
    }
    const std::string name = hgemmVariantName(shaderStem, shaderSuffix, tuneParams.VWM, tuneParams.VWN);
    return createPipeline(
      name,
      shaderModules[variant],
      3,
      sizeof(HGemmCooperativeMatrixNCHWParams),
      pipeline,
      &specData.info,
      spec.localSizeX,
      spec.localSizeY,
      spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createTransformerDualGemmSwiGLU(
    Pipeline& pipeline,
    const TransformerDualGemmSwiGLUTuneParams& tuneParams
  ) {
    if(!isValidCooperativeMatrixConfig(deviceInfo, tuneParams) ||
       (tuneParams.accType != 16 && tuneParams.accType != 32) ||
       (tuneParams.SB != 0 && tuneParams.SB != 1) ||
       tuneParams.VWM != 1 || tuneParams.VWN != 1)
      return VK_ERROR_INITIALIZATION_FAILED;

    TransformerDualGemmSwiGLUSpec spec;
    spec.STAGES = tuneParams.STAGES;
    spec.localSizeX = static_cast<uint32_t>(tuneParams.MWAVE / tuneParams.MWARP) * tuneParams.subgroupSize;
    spec.localSizeY = static_cast<uint32_t>(tuneParams.NWAVE / tuneParams.NWARP);
    spec.localSizeZ = 1;
    spec.MSize = tuneParams.MWARP;
    spec.NSize = tuneParams.NWARP;
    spec.KSize = tuneParams.KDIM;
    spec.MWG = tuneParams.MWG;
    spec.NWG = tuneParams.NWG;
    spec.KWG = tuneParams.KWG;
    spec.MWAVE = tuneParams.MWAVE;
    spec.NWAVE = tuneParams.NWAVE;
    SpecializationData specData(spec);

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    const char* shaderName = nullptr;
    if(tuneParams.accType == 32) {
      if(tuneParams.SB == 1) {
        shaderName = "transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1";
        shaderModule = shaderModule_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb1;
      }
      else {
        shaderName = "transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0";
        shaderModule = shaderModule_transformer_dual_gemm_swiglu_acc_fp32_vwm1_vwn1_sb0;
      }
    }
    else if(tuneParams.SB == 1) {
      shaderName = "transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1";
      shaderModule = shaderModule_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb1;
    }
    else {
      shaderName = "transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0";
      shaderModule = shaderModule_transformer_dual_gemm_swiglu_acc_fp16_vwm1_vwn1_sb0;
    }

    return createPipeline(
      shaderName,
      shaderModule,
      3,
      sizeof(TransformerDualGemmSwiGLUPushParams),
      pipeline,
      &specData.info,
      spec.localSizeX,
      spec.localSizeY,
      spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createXgemmDirectBatchedTT(Pipeline& pipeline, const XgemmDirectTuneParams& tuneParams, const VulkanParams& vulkanParams [[maybe_unused]]) {
    if(directGemmSharedBytes(tuneParams, false) > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = XgemmDirectSpec();
    spec.localSizeX = tuneParams.MDIMCD;
    spec.localSizeY = tuneParams.NDIMCD;
    spec.localSizeZ = 1;
    spec.WGD = static_cast<int>(tuneParams.WGD);
    spec.MDIMCD = static_cast<int>(tuneParams.MDIMCD);
    spec.NDIMCD = static_cast<int>(tuneParams.NDIMCD);
    spec.MDIMAD = static_cast<int>(tuneParams.MDIMAD);
    spec.NDIMBD = static_cast<int>(tuneParams.NDIMBD);
    spec.KWID = static_cast<int>(tuneParams.KWID);
    spec.PADA = static_cast<int>(tuneParams.PADA);
    spec.PADB = static_cast<int>(tuneParams.PADB);
    std::vector<VkSpecializationMapEntry> mapEntries = vk_helper::createSpecMapEntries(sizeof(spec) / sizeof(int32_t));
    std::vector<int32_t> specData = vk_helper::createSpecData(&spec, sizeof(spec));
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, mapEntries);
    const int precision = 0;
    const int variant = xgemmVariantIndex(tuneParams.VWMD, tuneParams.VWND, precision);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    return createPipeline(
      xgemmVariantName("xgemm_direct_batched_tt", "vwmd", "vwnd", tuneParams.VWMD, tuneParams.VWND, precision),
      shaderModule_xgemm_direct_batched_tt_variants[variant], 3, sizeof(XgemmDirectBatchedTTParams), pipeline,
      &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ
    );
  }

  VkResult ComputePipelines::createXgemmBatched(
    Pipeline& pipeline,
    const XgemmTuneParams& tuneParams,
    const XgemmTuneParams& tuneParams16,
    const VulkanParams& vulkanParams
  ) {

    const bool useFP16Storage =
      vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage;
    const bool useFP16Compute = useFP16Storage && vulkanParams.shouldUseFP16Compute;
    const XgemmTuneParams& selectedTuneParams = useFP16Compute ? tuneParams16 : tuneParams;
    if(selectedTuneParams.SA > 1 || selectedTuneParams.SB > 1 ||
       selectedTuneParams.sharedMemoryBytes(useFP16Storage) > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;

    auto spec = XGEMMBatchedSpec();
    spec.localSizeX = selectedTuneParams.MDIMC;
    spec.localSizeY = selectedTuneParams.NDIMC;
    spec.localSizeZ = 1;
    spec.MWG = selectedTuneParams.MWG;
    spec.NWG = selectedTuneParams.NWG;
    spec.KWG = selectedTuneParams.KWG;
    spec.KWI = selectedTuneParams.KWI;
    spec.MDIMC = selectedTuneParams.MDIMC;
    spec.NDIMC = selectedTuneParams.NDIMC;
    spec.MDIMA = selectedTuneParams.MDIMA;
    spec.NDIMB = selectedTuneParams.NDIMB;
    std::vector<VkSpecializationMapEntry> mapEntries = vk_helper::createSpecMapEntries(sizeof(spec) / sizeof(int32_t));
    std::vector<int32_t> specData = vk_helper::createSpecData(&spec, sizeof(spec));
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, mapEntries);
    const int precision = useFP16Storage ? (useFP16Compute ? 2 : 1) : 0;
    const int variant = xgemmVariantIndex(selectedTuneParams.VWM, selectedTuneParams.VWN, precision);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    const char* const variantPrefixes[] = {
      "xgemm_batched_sa0_sb0", "xgemm_batched_sa0_sb1", "xgemm_batched_sa1_sb0", "xgemm_batched"
    };
    const uint32_t staging = (selectedTuneParams.SA << 1) | selectedTuneParams.SB;
    return createPipeline(
      xgemmVariantName(variantPrefixes[staging], "vwm", "vwn", selectedTuneParams.VWM, selectedTuneParams.VWN, precision),
      shaderModule_xgemm_batched_variants[staging][variant], 3, sizeof(XGEMMBatchedParams), pipeline,
      &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ
    );
  }

  VkResult ComputePipelines::createXgemmStridedBatched(Pipeline& pipeline, const XgemmDirectTuneParams& tuneParams, const VulkanParams& vulkanParams) {
    const bool useFP16Storage = vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute &&
      vulkanParams.shouldUseFP16Storage;
    const bool useFP16Compute = useFP16Storage && vulkanParams.shouldUseFP16Compute;
    if(directGemmSharedBytes(tuneParams, useFP16Compute) > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = XgemmDirectSpec();
    spec.localSizeX = tuneParams.MDIMCD;
    spec.localSizeY = tuneParams.NDIMCD;
    spec.localSizeZ = 1;
    spec.WGD = static_cast<int>(tuneParams.WGD);
    spec.MDIMCD = static_cast<int>(tuneParams.MDIMCD);
    spec.NDIMCD = static_cast<int>(tuneParams.NDIMCD);
    spec.MDIMAD = static_cast<int>(tuneParams.MDIMAD);
    spec.NDIMBD = static_cast<int>(tuneParams.NDIMBD);
    spec.KWID = static_cast<int>(tuneParams.KWID);
    spec.PADA = static_cast<int>(tuneParams.PADA);
    spec.PADB = static_cast<int>(tuneParams.PADB);
    auto specData = vk_helper::createSpecData(&spec, sizeof(spec));
    auto mapEntries = vk_helper::createSpecMapEntries(sizeof(spec) / sizeof(int32_t));
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, mapEntries);
    const int precision = useFP16Storage ? (useFP16Compute ? 2 : 1) : 0;
    const int variant = xgemmVariantIndex(tuneParams.VWMD, tuneParams.VWND, precision);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    return createPipeline(
      xgemmVariantName("xgemm_strided_batched_nn", "vwmd", "vwnd", tuneParams.VWMD, tuneParams.VWND, precision),
      shaderModule_xgemm_strided_batched_nn_variants[variant], 3, sizeof(XgemmStridedBatchedFp32Params), pipeline,
      &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ
    );
  }

  VkResult ComputePipelines::createTransformerXgemm(Pipeline& pipeline, const XgemmDirectTuneParams& tuneParams, const VulkanParams& vulkanParams) {
    static_assert(sizeof(XgemmDirectSpec) == 44 &&
      offsetof(XgemmDirectSpec, localSizeX) == 0 && offsetof(XgemmDirectSpec, localSizeY) == 4 &&
      offsetof(XgemmDirectSpec, localSizeZ) == 8 && offsetof(XgemmDirectSpec, WGD) == 12 &&
      offsetof(XgemmDirectSpec, MDIMCD) == 16 && offsetof(XgemmDirectSpec, NDIMCD) == 20 &&
      offsetof(XgemmDirectSpec, MDIMAD) == 24 && offsetof(XgemmDirectSpec, NDIMBD) == 28 &&
      offsetof(XgemmDirectSpec, KWID) == 32 && offsetof(XgemmDirectSpec, PADA) == 36 &&
      offsetof(XgemmDirectSpec, PADB) == 40, "Transformer XGEMM specialization ABI");
    static_assert(sizeof(XgemmStridedBatchedFp32Params) == 40 &&
      offsetof(XgemmStridedBatchedFp32Params, kSizeM) == 0 && offsetof(XgemmStridedBatchedFp32Params, kSizeN) == 4 &&
      offsetof(XgemmStridedBatchedFp32Params, kSizeK) == 8 && offsetof(XgemmStridedBatchedFp32Params, aLead) == 12 &&
      offsetof(XgemmStridedBatchedFp32Params, aStride) == 16 && offsetof(XgemmStridedBatchedFp32Params, bLead) == 20 &&
      offsetof(XgemmStridedBatchedFp32Params, bStride) == 24 && offsetof(XgemmStridedBatchedFp32Params, cLead) == 28 &&
      offsetof(XgemmStridedBatchedFp32Params, cStride) == 32 && offsetof(XgemmStridedBatchedFp32Params, cTranspose) == 36,
      "Transformer XGEMM push-constant ABI");
    const bool useFP16Compute = vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute &&
      vulkanParams.shouldUseFP16Storage && vulkanParams.shouldUseFP16Compute;
    const uint64_t sharedBytes = directGemmSharedBytes(tuneParams, useFP16Compute);
    const auto& limits = deviceInfo.properties.limits;
    if(!tuneParams.isValid() || tuneParams.MDIMCD > limits.maxComputeWorkGroupSize[0] ||
       tuneParams.NDIMCD > limits.maxComputeWorkGroupSize[1] ||
       static_cast<uint64_t>(tuneParams.MDIMCD) * tuneParams.NDIMCD > limits.maxComputeWorkGroupInvocations ||
       sharedBytes > limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = XgemmDirectSpec();
    spec.localSizeX = tuneParams.MDIMCD;
    spec.localSizeY = tuneParams.NDIMCD;
    spec.localSizeZ = 1;
    spec.WGD = static_cast<int>(tuneParams.WGD);
    spec.MDIMCD = static_cast<int>(tuneParams.MDIMCD);
    spec.NDIMCD = static_cast<int>(tuneParams.NDIMCD);
    spec.MDIMAD = static_cast<int>(tuneParams.MDIMAD);
    spec.NDIMBD = static_cast<int>(tuneParams.NDIMBD);
    spec.KWID = static_cast<int>(tuneParams.KWID);
    spec.PADA = static_cast<int>(tuneParams.PADA);
    spec.PADB = static_cast<int>(tuneParams.PADB);
    auto specData = vk_helper::createSpecData(&spec, sizeof(spec));
    auto mapEntries = vk_helper::createSpecMapEntries(sizeof(spec) / sizeof(int32_t));
    VkSpecializationInfo specializationInfo = vk_helper::createSpecializationInfo(specData, mapEntries);
    const int precision = vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage
      ? (vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Compute ? 2 : 1) : 0;
    const int variant = xgemmVariantIndex(tuneParams.VWMD, tuneParams.VWND, precision);
    if(variant < 0)
      return VK_ERROR_INITIALIZATION_FAILED;
    return createPipeline(
      xgemmVariantName("transformer_xgemm", "vwmd", "vwnd", tuneParams.VWMD, tuneParams.VWND, precision),
      shaderModule_transformer_xgemm_variants[variant], 3, sizeof(XgemmStridedBatchedFp32Params), pipeline,
      &specializationInfo, spec.localSizeX, spec.localSizeY, spec.localSizeZ
    );
  }

  VkResult ComputePipelines::createBatchNormMaskIdentity(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = BatchNormMaskSpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("bn_mask_identity_p16s16", shaderModule_bn_mask_identity_p16s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("bn_mask_identity_p32s16", shaderModule_bn_mask_identity_p32s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("bn_mask_identity_fp32", shaderModule_bn_mask_identity_fp32, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createBatchNormMaskRelu(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = BatchNormMaskSpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("bn_mask_relu_p16s16", shaderModule_bn_mask_relu_p16s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("bn_mask_relu_p32s16", shaderModule_bn_mask_relu_p32s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("bn_mask_relu_fp32", shaderModule_bn_mask_relu_fp32, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createBatchNormMaskMish(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = BatchNormMaskSpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("bn_mask_mish_p16s16", shaderModule_bn_mask_mish_p16s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("bn_mask_mish_p32s16", shaderModule_bn_mask_mish_p32s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("bn_mask_mish_fp32", shaderModule_bn_mask_mish_fp32, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createBatchNormMaskMishScale8(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = BatchNormMaskSpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("bn_mask_mish_scale8_p16s16", shaderModule_bn_mask_mish_scale8_p16s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("bn_mask_mish_scale8_p32s16", shaderModule_bn_mask_mish_scale8_p32s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("bn_mask_mish_scale8_fp32", shaderModule_bn_mask_mish_scale8_fp32, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createBatchNormMaskSilu(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = BatchNormMaskSpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("bn_mask_silu_p16s16", shaderModule_bn_mask_silu_p16s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("bn_mask_silu_p32s16", shaderModule_bn_mask_silu_p32s16, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("bn_mask_silu_fp32", shaderModule_bn_mask_silu_fp32, 5, sizeof(BatchNormMaskParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createGlobalPoolingChannelsFp32(Pipeline& pipeline, const GPoolTuneParams& tuneParams, const VulkanParams& vulkanParams, bool useNHWC) {
    // TODO: create multiple local sizes pipelines to optimize performance.
    auto spec = GlobalPoolingChannelsSpec();
    spec.localSizeX = tuneParams.XYSTRIDE;
    spec.localSizeY = tuneParams.CHANNELSTRIDE;
    spec.localSizeZ = tuneParams.BATCHSTRIDE;
    spec.XYSTRIDE = tuneParams.XYSTRIDE;
    spec.CHANNELSTRIDE = tuneParams.CHANNELSTRIDE;
    spec.LOCALSIZE_TOTAL = spec.XYSTRIDE * spec.CHANNELSTRIDE * tuneParams.BATCHSTRIDE;
    if(2 * sizeof(float) * spec.LOCALSIZE_TOTAL > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage)
      return createPipeline("global_pooling_channels_p32s16", shaderModule_global_pooling_channels_p32s16, 4, sizeof(GlobalPoolingChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    return createPipeline("global_pooling_channels_fp32", shaderModule_global_pooling_channels_fp32, 4, sizeof(GlobalPoolingChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createValueHeadPoolingChannels(Pipeline& pipeline, const GPoolTuneParams& tuneParams, uint32_t localSizeY, uint32_t localSizeZ, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = ValueHeadPoolingChannelsSpec();
    spec.localSizeX = tuneParams.XYSTRIDE;
    spec.localSizeY = localSizeY;
    spec.localSizeZ = localSizeZ;
    spec.XYSTRIDE = tuneParams.XYSTRIDE;
    spec.CHANNELSTRIDE = tuneParams.CHANNELSTRIDE;
    spec.LOCALSIZE_TOTAL = tuneParams.XYSTRIDE * tuneParams.CHANNELSTRIDE * tuneParams.BATCHSTRIDE;
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage)
      return createPipeline("value_head_pool_channels_p32s16", shaderModule_value_head_pool_channels_p32s16, 3, sizeof(ValueHeadPoolingChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    return createPipeline("value_head_pool_channels_fp32", shaderModule_value_head_pool_channels_fp32, 3, sizeof(ValueHeadPoolingChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createSumChannels(Pipeline& pipeline, const GPoolTuneParams& tuneParams, uint32_t localSizeZ, const VulkanParams& vulkanParams) {
    auto spec = SumChannelsSpec();
    spec.CHANNELSTRIDE = 1;
    spec.XYSTRIDE = tuneParams.XYSTRIDE;
    spec.LOCALSIZE_TOTAL = tuneParams.BATCHSTRIDE * tuneParams.CHANNELSTRIDE * tuneParams.XYSTRIDE;
    spec.localSizeX = spec.XYSTRIDE;
    spec.localSizeY = 1;
    spec.localSizeZ = localSizeZ;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage)
      return createPipeline("sum_channels_p32s16", shaderModule_sum_channels_p32s16, 2, sizeof(SumChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    return createPipeline("sum_channels_fp32", shaderModule_sum_channels_fp32, 2, sizeof(SumChannelsParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBias(Pipeline& pipeline, const AddChannelBiasesNCHWTuneParams& tuneParams, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = AddChannelBiasNCHWSpec();
    spec.XY_ELTS_PER_THREAD = tuneParams.XY_ELTS_PER_THREAD;
    spec.NC_ELTS_PER_THREAD = tuneParams.NC_ELTS_PER_THREAD;
    spec.localSizeX=32;
    spec.localSizeY=1;
    spec.useNHWC = (
      vulkanParams.canUseCooperativeMatrix &&
      vulkanParams.canUseFP16Storage &&
      vulkanParams.canUseFP16Compute &&
      vulkanParams.shouldUseFP16Storage &&
      vulkanParams.shouldUseFP16Compute &&
      useNHWC
    ) ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("add_channel_bias_p16s16", shaderModule_add_channel_bias_p16s16, 2, sizeof(AddChannelBiasNCHWParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("add_channel_bias_p32s16", shaderModule_add_channel_bias_p32s16, 2, sizeof(AddChannelBiasNCHWParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("add_channel_bias_fp32", shaderModule_add_channel_bias_fp32, 2, sizeof(AddChannelBiasNCHWParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBiasNCIdentity(Pipeline& pipeline, const VulkanParams& vulkanParams [[maybe_unused]]) {
    auto spec = AddChannelBiasNCSpec();
    SpecializationData specData(spec);
    return createPipeline("add_channel_bias_nc_identity_fp32", shaderModule_add_channel_bias_nc_identity_fp32, 2, sizeof(AddChannelBiasNCParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBiasNCRelu(Pipeline& pipeline, const VulkanParams& vulkanParams [[maybe_unused]]) {
    auto spec = AddChannelBiasNCSpec();
    SpecializationData specData(spec);
    return createPipeline("add_channel_bias_nc_relu_fp32", shaderModule_add_channel_bias_nc_relu_fp32, 2, sizeof(AddChannelBiasNCParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBiasNCMish(Pipeline& pipeline, const VulkanParams& vulkanParams [[maybe_unused]]) {
    auto spec = AddChannelBiasNCSpec();
    SpecializationData specData(spec);
    return createPipeline("add_channel_bias_nc_mish_fp32", shaderModule_add_channel_bias_nc_mish_fp32, 2, sizeof(AddChannelBiasNCParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBiasNCMishScale8(Pipeline& pipeline, const VulkanParams& vulkanParams [[maybe_unused]]) {
    auto spec = AddChannelBiasNCSpec();
    SpecializationData specData(spec);
    return createPipeline("add_channel_bias_nc_mish_scale8_fp32", shaderModule_add_channel_bias_nc_mish_scale8_fp32, 2, sizeof(AddChannelBiasNCParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createAddChannelBiasNCSilu(Pipeline& pipeline, const VulkanParams& vulkanParams [[maybe_unused]]) {
    auto spec = AddChannelBiasNCSpec();
    SpecializationData specData(spec);
    return createPipeline("add_channel_bias_nc_silu_fp32", shaderModule_add_channel_bias_nc_silu_fp32, 2, sizeof(AddChannelBiasNCParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createExtractChannel0Fp32(
    Pipeline& pipeline,
    const VulkanParams& vulkanParams,
    bool useNHWC
  ) {
    auto spec = ExtractChannel0Spec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("extract_channel0_p16s16", shaderModule_extract_channel0_p16s16, 2, sizeof(ExtractChannel0Params), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("extract_channel0_p32s16", shaderModule_extract_channel0_p32s16, 2, sizeof(ExtractChannel0Params), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("extract_channel0_fp32", shaderModule_extract_channel0_fp32, 2, sizeof(ExtractChannel0Params), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerRMSNorm(Pipeline& pipeline, const TransformerRMSNormTuneParms& tuneParams, const VulkanParams& vulkanParams, bool useNHWC, bool residualAdd) {
    auto spec = TransformerRMSNormSpec();
    const bool subgroup = useNHWC && tuneParams.MODE == 2 &&
      vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute &&
      vulkanParams.shouldUseFP16Storage && vulkanParams.shouldUseFP16Compute &&
      canUseTransformerRMSNormSubgroup(deviceInfo, tuneParams);
    spec.MODE = useNHWC && tuneParams.MODE == 1 ? 1 : subgroup ? 2 : 0;
    spec.localSizeX = tuneParams.WG_C_SIZE * tuneParams.WG_XY_SIZE;
    spec.localSizeY = 1;
    spec.localSizeZ = 1;
    if(!subgroup && sizeof(float) * spec.localSizeX > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    spec.C_PER_THREAD = tuneParams.C_PER_THREAD;
    spec.WG_C_SIZE = tuneParams.WG_C_SIZE;
    spec.WG_XY_SIZE = tuneParams.WG_XY_SIZE;
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    const std::string suffix = useNHWC ? "_nhwc" : "";
    if(subgroup)
      return createPipeline(residualAdd ? "transformer_residual_rms_norm_subgroup_p16s16_nhwc" : "transformer_rms_norm_subgroup_p16s16_nhwc",
        residualAdd ? shaderModule_transformer_residual_rms_norm_subgroup_p16s16 : shaderModule_transformer_rms_norm_subgroup_p16s16,
        5, sizeof(TransformerRMSNormPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ,
        fullSubgroupStageFlags);
    if(residualAdd) {
      if(!useNHWC || !vulkanParams.canUseFP16Storage || !vulkanParams.canUseFP16Compute ||
         !vulkanParams.shouldUseFP16Storage || !vulkanParams.shouldUseFP16Compute)
        return VK_ERROR_FEATURE_NOT_PRESENT;
      return createPipeline("transformer_residual_rms_norm_p16s16_nhwc", shaderModule_transformer_residual_rms_norm_p16s16, 5, sizeof(TransformerRMSNormPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_rms_norm_p16s16" + suffix, shaderModule_transformer_rms_norm_p16s16, 5, sizeof(TransformerRMSNormPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_rms_norm_p32s16" + suffix, shaderModule_transformer_rms_norm_p32s16, 5, sizeof(TransformerRMSNormPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_rms_norm_fp32" + suffix, shaderModule_transformer_rms_norm_fp32, 5, sizeof(TransformerRMSNormPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerApplyRoPE(Pipeline& pipeline, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = TransformerApplyRoPESpec();
    spec.useNHWC = useNHWC ? 1u : 0u;
    SpecializationData specData(spec);
    const std::string suffix = useNHWC ? "_nhwc" : "";
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_apply_rope_p16s16" + suffix, shaderModule_transformer_apply_rope_p16s16, 3, sizeof(TransformerApplyRoPEPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_apply_rope_p32s16" + suffix, shaderModule_transformer_apply_rope_p32s16, 3, sizeof(TransformerApplyRoPEPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_apply_rope_fp32" + suffix, shaderModule_transformer_apply_rope_fp32, 3, sizeof(TransformerApplyRoPEPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerScaleDotProduct(Pipeline& pipeline, const TransformerTuneParams& tuneParams, int qHeadDim, int vHeadDim, const VulkanParams& vulkanParams) {
    if(!tuneParams.isSupported(deviceInfo.properties.limits, qHeadDim, vHeadDim))
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = ScaleDotProductSpec();
    spec.ATTN_BLOCK_KV = tuneParams.ATTN_BLOCK_KV;
    spec.ATTN_BLOCK_Q = tuneParams.ATTN_BLOCK_Q;
    spec.ATTN_HEAD_DIM = qHeadDim;
    spec.ATTN_V_HEAD_DIM = vHeadDim;
    spec.Q_PER_THREAD = tuneParams.Q_PER_THREAD;
    spec.localSizeX = spec.ATTN_BLOCK_Q;
    spec.localSizeY = 1;
    spec.localSizeZ = 1;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_scale_dot_product_p16s16", shaderModule_transformer_scale_dot_product_p16s16, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_scale_dot_product_p32s16", shaderModule_transformer_scale_dot_product_p32s16, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_scale_dot_product_fp32", shaderModule_transformer_scale_dot_product_fp32, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerScaleDotProductCooperative(
    Pipeline& pipeline,
    const TransformerCooperativeMatrixTuneParams& tuneParams,
    int qHeadDim,
    int vHeadDim,
    const VulkanParams& vulkanParams,
    bool useNHWC
  ) {
    if(!vulkanParams.canUseCooperativeMatrix ||
       !vulkanParams.canUseFP16Storage ||
       !vulkanParams.canUseFP16Compute ||
       !vulkanParams.shouldUseFP16Storage ||
       !isValidCooperativeMatrixConfig(deviceInfo, tuneParams, qHeadDim, vHeadDim, useNHWC) ||
       (!useNHWC && tuneParams.ATTN_BLOCK_KV != tuneParams.COOP_N_SIZE))
      return VK_ERROR_FEATURE_NOT_PRESENT;

    ScaleDotProductCooperativeSpec spec;
    spec.localSizeX = tuneParams.getLocalSizeX();
    spec.localSizeY = 1;
    spec.localSizeZ = 1;
    spec.COOP_M_SIZE = tuneParams.COOP_M_SIZE;
    spec.COOP_N_SIZE = tuneParams.COOP_N_SIZE;
    spec.COOP_K_SIZE = tuneParams.COOP_K_SIZE;
    spec.ATTN_HEAD_DIM = qHeadDim;
    spec.ATTN_V_HEAD_DIM = vHeadDim;
    spec.COOP_Q_TILES_PER_WORKGROUP = tuneParams.COOP_Q_TILES_PER_WORKGROUP;
    spec.COOP_PV_N_SIZE = tuneParams.COOP_PV_N_SIZE;
    spec.USE_NHWC = useNHWC ? 1u : 0u;
    spec.COOP_KV_STAGES = useNHWC ? tuneParams.ATTN_BLOCK_KV / tuneParams.COOP_N_SIZE : 1;
    SpecializationData specData(spec);
    const std::string suffix = useNHWC ? "_nhwc" : "";

    // Eligibility was checked above; this is a compiled shader choice, not a SPIR-V runtime branch.
    if(tuneParams.COOP_USE_NV2 == 1) {
      return createPipeline(
        "transformer_scale_dot_product_cooperative_nhwc_register_p32s16",
        shaderModule_transformer_scale_dot_product_cooperative_nhwc_register_p32s16,
        7, sizeof(ScaleDotProductCooperativePushParam), pipeline, &specData.info,
        spec.localSizeX, spec.localSizeY, spec.localSizeZ,
        fullSubgroupStageFlags
      );
    }

    if(tuneParams.COOP_ACC_TYPE == 16) {
      return createPipeline(
        "transformer_scale_dot_product_cooperative_p16s16" + suffix,
        shaderModule_transformer_scale_dot_product_cooperative_p16s16,
        7, sizeof(ScaleDotProductCooperativePushParam), pipeline, &specData.info,
        spec.localSizeX, spec.localSizeY, spec.localSizeZ,
        fullSubgroupStageFlags
      );
    }
    if(useNHWC && spec.COOP_KV_STAGES > 1) {
      const uint64_t qBlock = tuneParams.ATTN_BLOCK_Q;
      const uint64_t kvBlock = tuneParams.ATTN_BLOCK_KV;
      const uint64_t headPad = vk_helper::roundUpToMultipleInt(qHeadDim, tuneParams.COOP_K_SIZE);
      const uint64_t kvPad = vk_helper::roundUpToMultipleInt(tuneParams.COOP_N_SIZE, tuneParams.COOP_K_SIZE);
      const uint64_t vPad = vk_helper::roundUpToMultipleInt(vHeadDim, tuneParams.COOP_PV_N_SIZE);
      // The block-wide score/probability tiles reuse one PV output fragment.
      const uint64_t sharedBytes = 6 * 16ull +
        2 * (headPad * qBlock + headPad * kvBlock + kvPad * spec.COOP_KV_STAGES * vPad) +
        6 * qBlock * kvBlock + 4 * qBlock * tuneParams.COOP_PV_N_SIZE + 4 * kvBlock;
      if(sharedBytes <= deviceInfo.properties.limits.maxComputeSharedMemorySize) {
        return createPipeline(
          "transformer_scale_dot_product_cooperative_nhwc_block_p32s16",
          shaderModule_transformer_scale_dot_product_cooperative_nhwc_block_p32s16,
          7, sizeof(ScaleDotProductCooperativePushParam), pipeline, &specData.info,
          spec.localSizeX, spec.localSizeY, spec.localSizeZ,
          fullSubgroupStageFlags
        );
      }
    }
    if(useNHWC && tuneParams.COOP_SUBGROUP_SIZE == 2u * tuneParams.COOP_M_SIZE &&
       tuneParams.COOP_PV_N_SIZE % 2 == 0 &&
       shaderModule_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16 != VK_NULL_HANDLE) {
      return createPipeline(
        "transformer_scale_dot_product_cooperative_nhwc_pair_p32s16",
        shaderModule_transformer_scale_dot_product_cooperative_nhwc_pair_p32s16,
        7, sizeof(ScaleDotProductCooperativePushParam), pipeline, &specData.info,
        spec.localSizeX, spec.localSizeY, spec.localSizeZ,
        fullSubgroupStageFlags
      );
    }
    return createPipeline(
      "transformer_scale_dot_product_cooperative_p32s16" + suffix,
      shaderModule_transformer_scale_dot_product_cooperative_p32s16,
      7, sizeof(ScaleDotProductCooperativePushParam), pipeline, &specData.info,
      spec.localSizeX, spec.localSizeY, spec.localSizeZ,
      fullSubgroupStageFlags
    );
  }

  VkResult ComputePipelines::createTransformerScaleDotProductNaive(Pipeline& pipeline, int qHeadDim, int vHeadDim, const VulkanParams& vulkanParams) {
    auto spec = ScaleDotProductNaiveSpec();
    spec.ATTN_HEAD_DIM = qHeadDim;
    spec.ATTN_V_HEAD_DIM = vHeadDim;
    spec.localSizeX = TransformerTuneParams::NAIVE_LOCAL_SIZE;
    spec.localSizeY = 1;
    spec.localSizeZ = 1;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_scale_dot_product_naive_p16s16", shaderModule_transformer_scale_dot_product_naive_p16s16, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_scale_dot_product_naive_p32s16", shaderModule_transformer_scale_dot_product_naive_p32s16, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_scale_dot_product_naive_fp32", shaderModule_transformer_scale_dot_product_naive_fp32, 7, sizeof(ScaleDotProductPushParam), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerSwiGLU(Pipeline& pipeline, const AddPointWiseTuneParams& tuneParams, const VulkanParams& vulkanParams) {
    auto spec = TransformerSwiGLUSpec();
    spec.ELTS_PER_THREAD = tuneParams.ELTS_PER_THREAD;
    spec.localSizeX = tuneParams.LOCAL_SIZE;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_swiglu_p16s16", shaderModule_transformer_swiglu_p16s16, 3, sizeof(TransformerSwiGLUPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_swiglu_p32s16", shaderModule_transformer_swiglu_p32s16, 3, sizeof(TransformerSwiGLUPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_swiglu_fp32", shaderModule_transformer_swiglu_fp32, 3, sizeof(TransformerSwiGLUPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerSpatialRMSNormApply(Pipeline& pipeline, const TransformerSpatialRmsNormTuneParams& tuneParams, const VulkanParams& vulkanParams, bool useNHWC) {
    auto spec = TransformerSpatialRMSNormApplySpec();
    spec.APPLY_ELTS_PER_THREAD = tuneParams.APPLY_ELTS_PER_THREAD;
    spec.useNHWC = useNHWC ? 1 : 0;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_spatial_rms_norm_apply_p16s16", shaderModule_transformer_spatial_rms_norm_apply_p16s16, 7, sizeof(TransformerSpatialRMSNormApplyPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_spatial_rms_norm_apply_p32s16", shaderModule_transformer_spatial_rms_norm_apply_p32s16, 7, sizeof(TransformerSpatialRMSNormApplyPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_spatial_rms_norm_apply_fp32", shaderModule_transformer_spatial_rms_norm_apply_fp32, 7, sizeof(TransformerSpatialRMSNormApplyPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerSpatialRMSNormReduce(Pipeline& pipeline, const TransformerSpatialRmsNormTuneParams& tuneParams, const VulkanParams& vulkanParams) {
    if(sizeof(float) * tuneParams.TILE_SIZE > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = TransformerSpatialRMSNormReduceSpec();
    spec.TILE_SIZE = tuneParams.TILE_SIZE;
    spec.localSizeX = spec.TILE_SIZE;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_spatial_rms_norm_reduce_p16s16", shaderModule_transformer_spatial_rms_norm_reduce_p16s16, 2, sizeof(TransformerSpatialRMSNormReducePushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_spatial_rms_norm_reduce_p32s16", shaderModule_transformer_spatial_rms_norm_reduce_p32s16, 2, sizeof(TransformerSpatialRMSNormReducePushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_spatial_rms_norm_reduce_fp32", shaderModule_transformer_spatial_rms_norm_reduce_fp32, 2, sizeof(TransformerSpatialRMSNormReducePushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }

  VkResult ComputePipelines::createTransformerSpatialRMSNormSumSq(Pipeline& pipeline, const TransformerSpatialRmsNormTuneParams& tuneParams, const VulkanParams& vulkanParams, bool useNHWC) {
    if(sizeof(float) * tuneParams.TILE_SIZE > deviceInfo.properties.limits.maxComputeSharedMemorySize)
      return VK_ERROR_INITIALIZATION_FAILED;
    auto spec = TransformerSpatialRMSNormSumSqSpec();
    spec.TILE_SIZE = tuneParams.TILE_SIZE;
    spec.useNHWC = useNHWC ? 1 : 0;
    spec.localSizeX = spec.TILE_SIZE;
    SpecializationData specData(spec);
    if(vulkanParams.canUseFP16Storage && vulkanParams.canUseFP16Compute && vulkanParams.shouldUseFP16Storage) {
      if(vulkanParams.shouldUseFP16Compute)
        return createPipeline("transformer_spatial_rms_norm_sum_sq_p16s16", shaderModule_transformer_spatial_rms_norm_sum_sq_p16s16, 3, sizeof(TransformerSpatialRMSNormSumSqPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
      return createPipeline("transformer_spatial_rms_norm_sum_sq_p32s16", shaderModule_transformer_spatial_rms_norm_sum_sq_p32s16, 3, sizeof(TransformerSpatialRMSNormSumSqPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
    }
    return createPipeline("transformer_spatial_rms_norm_sum_sq_fp32", shaderModule_transformer_spatial_rms_norm_sum_sq_fp32, 3, sizeof(TransformerSpatialRMSNormSumSqPushParams), pipeline, &specData.info, spec.localSizeX, spec.localSizeY, spec.localSizeZ);
  }
}
#endif
