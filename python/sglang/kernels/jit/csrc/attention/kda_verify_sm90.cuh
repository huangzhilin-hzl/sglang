// Fused SM90 KDA chain spec-verify kernel:
//   causal conv1d (W=4) + Q/K L2 norm + gated delta-rule recurrence
//   + optional ReplaySSM ring / intermediate state snapshots
//   + optional in-register sigmoid-gated RMSNorm (+ block-128 FP8 E4M3 quant).
//
// One CTA per (batch, v_head) owns all 128 V columns in kVPasses passes of
// (kWarps * 8) rows (1 pass at 16 warps, 2 passes at 8 warps):
//   Phase 1: warps split (Q, K, V, gate/beta) and contiguous token slices with
//            zero duplicate Q/K convolution work, streaming conv windows and
//            ReplaySSM rings via st.global.cs.
//   Phase 2: serial T-step rank-1 delta-rule recurrence with permuted 8-row
//            in-register XOR butterfly reduce-scatter (9 shuffles per 8-row
//            K=128 dot product, 100% 128-byte coalesced state loads/stores).
//   Phase 3: optional warp-per-token in-register gated RMSNorm (and optional
//            block-128 FP8 E4M3 quantization) from a tiny s_out[kT][128]
//            shared-memory buffer, avoiding HBM round-trips.
//
// conv_state and ssm_states are strictly read-only during verify; the commit
// pass advances them from intermediate_conv_window and snapshots / rings.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <type_traits>

namespace sglang {

enum class KdaVerifyStateMode { NONE, SNAPSHOT, RING };
enum class KdaVerifyOutputMode { RAW_BF16, GATED_RMSNORM_BF16, GATED_RMSNORM_FP8 };

using enum KdaVerifyStateMode;
using enum KdaVerifyOutputMode;

namespace kda_verify_sm90_detail {

constexpr int kKdaK = 128;
constexpr int kKdaV = 128;
constexpr int kConvW = 4;
constexpr int kRowsPerWarp = 8;

namespace ptx {

SGL_DEVICE float4 ld_cg_f4(const float* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
  return v;
}

SGL_DEVICE void st_cs_f4(float* ptr, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

SGL_DEVICE void st_cs_f1(float* ptr, float v) {
  asm volatile("st.global.cs.f32 [%0], %1;" ::"l"(ptr), "f"(v));
}

SGL_DEVICE void st_cs_u2(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(ptr), "r"(v.x), "r"(v.y));
}

SGL_DEVICE float ex2_approx(float x) {
  float r;
  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

SGL_DEVICE float exp_triton(float x) {
  constexpr float kLog2E = 1.4426950408889634f;
  return ex2_approx(__fmul_rn(x, kLog2E));
}

SGL_DEVICE float sqrt_approx_ftz(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

SGL_DEVICE float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

SGL_DEVICE float sigmoid_triton(float x) {
  return div_full(1.0f, __fadd_rn(1.0f, exp_triton(-x)));
}

SGL_DEVICE uint16_t cvt_rn_satfinite_e4m3x2(float lo, float hi) {
  uint16_t out;
  // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b puts a in high byte and b in low byte.
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
  return out;
}

}  // namespace ptx

SGL_DEVICE float4 u2_bf16x4_to_f4(uint2 raw) {
  const bf16x2_t b0 = *reinterpret_cast<const bf16x2_t*>(&raw.x);
  const bf16x2_t b1 = *reinterpret_cast<const bf16x2_t*>(&raw.y);
  const float2 f0 = __bfloat1622float2(b0);
  const float2 f1 = __bfloat1622float2(b1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

SGL_DEVICE float4 load_bf16x4_to_f4(const bf16_t* ptr) {
  const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
  return u2_bf16x4_to_f4(raw);
}

SGL_DEVICE uint2 f4_to_bf16x4_u2(float4 v) {
  const bf16x2_t b0 = __floats2bfloat162_rn(v.x, v.y);
  const bf16x2_t b1 = __floats2bfloat162_rn(v.z, v.w);
  uint2 raw;
  raw.x = *reinterpret_cast<const uint32_t*>(&b0);
  raw.y = *reinterpret_cast<const uint32_t*>(&b1);
  return raw;
}

SGL_DEVICE float bf16_rt(float f) {
  return __bfloat162float(__float2bfloat16_rn(f));
}

SGL_DEVICE float4 add_pos_zero_f4(float4 v) {
  return make_float4(__fadd_rn(0.0f, v.x), __fadd_rn(0.0f, v.y), __fadd_rn(0.0f, v.z), __fadd_rn(0.0f, v.w));
}

template <typename ConvWType>
SGL_DEVICE float4 load_conv_w4(const ConvWType* ptr) {
  if constexpr (std::is_same_v<ConvWType, fp32_t>) {
    return *reinterpret_cast<const float4*>(ptr);
  } else {
    return load_bf16x4_to_f4(ptr);
  }
}

template <typename ConvWType>
SGL_DEVICE float4 load_conv_bias4(const ConvWType* ptr) {
  if (ptr == nullptr) {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if constexpr (std::is_same_v<ConvWType, fp32_t>) {
    return *reinterpret_cast<const float4*>(ptr);
  } else {
    return load_bf16x4_to_f4(ptr);
  }
}

template <typename ConvWType>
SGL_DEVICE float conv_silu_bf16_rt(float bias, float fs0, float fs1, float fs2, float fxt, float4 wv) {
  float acc;
  if constexpr (std::is_same_v<ConvWType, fp32_t>) {
    acc = __fmaf_rn(fs0, wv.x, bias);
    acc = __fmaf_rn(fs1, wv.y, acc);
    acc = __fmaf_rn(fs2, wv.z, acc);
    acc = __fmaf_rn(fxt, wv.w, acc);
  } else {
    // Match Triton causal_conv1d_update for BF16 weights: each product rounds
    // to BF16 before accumulating in FP32. (8-bit x 8-bit mantissa fits
    // exactly in FP32 before single rounding to BF16.)
    acc = __fadd_rn(bias, bf16_rt(__fmul_rn(fs0, wv.x)));
    acc = __fadd_rn(acc, bf16_rt(__fmul_rn(fs1, wv.y)));
    acc = __fadd_rn(acc, bf16_rt(__fmul_rn(fs2, wv.z)));
    acc = __fadd_rn(acc, bf16_rt(__fmul_rn(fxt, wv.w)));
  }
  const float neg_log2e = __uint_as_float(0xBFB8AA3Bu);
  const float e = ptx::ex2_approx(__fmul_rn(acc, neg_log2e));
  const float den = __fadd_rn(1.0f, e);
  return bf16_rt(ptx::div_full(acc, den));
}

SGL_DEVICE float local_dot4(float4 a, float4 b) {
  return __fadd_rn(fmaf(a.x, b.x, __fmul_rn(a.y, b.y)), fmaf(a.z, b.z, __fmul_rn(a.w, b.w)));
}

SGL_DEVICE float warp_dot_128_f4(float4 a, float4 b) {
  float v = local_dot4(a, b);
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 16));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
  v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
  return v;
}

// Permuted 8-row warp reduction over 32 lanes (4 lanes per row group g = lane_id >> 2).
// Lane l holds physical row (r ^ g) in d[r] for r = 0..7.
// XOR16 pairs (r, r+4), XOR8 pairs (r, r+2), XOR4 pairs (0, 1), then XOR2/XOR1 finish
// within the 4-lane group: 9 shuffles total (vs 40 naive), leaving physical row g on lane l.
SGL_DEVICE float reduce_permuted_rows8(const float d[8]) {
  float a0 = __fadd_rn(d[0], __shfl_xor_sync(0xffffffffu, d[4], 16));
  float a1 = __fadd_rn(d[1], __shfl_xor_sync(0xffffffffu, d[5], 16));
  float a2 = __fadd_rn(d[2], __shfl_xor_sync(0xffffffffu, d[6], 16));
  float a3 = __fadd_rn(d[3], __shfl_xor_sync(0xffffffffu, d[7], 16));
  float lo = __fadd_rn(a0, __shfl_xor_sync(0xffffffffu, a2, 8));
  float hi = __fadd_rn(a1, __shfl_xor_sync(0xffffffffu, a3, 8));
  float c = __fadd_rn(lo, __shfl_xor_sync(0xffffffffu, hi, 4));
  c = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 2));
  c = __fadd_rn(c, __shfl_xor_sync(0xffffffffu, c, 1));
  return c;
}

template <bool kUseLowerBound>
SGL_DEVICE float kda_gate_scalar(
    float a_val, float dt_bias, float exp_a_log, float lower_bound, float softplus_beta, float softplus_threshold) {
  const float gx = __fadd_rn(a_val, dt_bias);
  if constexpr (kUseLowerBound) {
    return __fmul_rn(lower_bound, ptx::sigmoid_triton(__fmul_rn(exp_a_log, gx)));
  } else {
    const float beta_x = __fmul_rn(softplus_beta, gx);
    const float sp =
        beta_x <= softplus_threshold
            ? __fmul_rn(ptx::div_full(1.0f, softplus_beta), __logf(__fadd_rn(1.0f, ptx::exp_triton(beta_x))))
            : gx;
    return __fmul_rn(-exp_a_log, sp);
  }
}

template <typename ConvWType>
struct KdaVerifySm90Params {
  const bf16_t* __restrict__ x;
  const ConvWType* __restrict__ conv_w;
  const ConvWType* __restrict__ conv_bias;
  const bf16_t* __restrict__ conv_state;
  const int32_t* __restrict__ conv_state_indices;
  bf16_t* __restrict__ inter_conv_window;
  const int32_t* __restrict__ inter_state_indices;
  const bf16_t* __restrict__ a;
  const bf16_t* __restrict__ b;
  const float* __restrict__ A_log;
  const float* __restrict__ dt_bias;
  const float* __restrict__ ssm_states;
  const int32_t* __restrict__ cache_indices;
  float* __restrict__ inter_states;
  bf16_t* __restrict__ replayssm_rawv;
  bf16_t* __restrict__ replayssm_rawk;
  float* __restrict__ replayssm_g;
  float* __restrict__ replayssm_beta;
  const int32_t* __restrict__ ring_indices;
  const bf16_t* __restrict__ norm_gate;
  const void* __restrict__ o_norm_w;
  bf16_t* __restrict__ o;
  fp8_e4m3_t* __restrict__ out_q;
  float* __restrict__ out_scale;
  int64_t stride_x_tok;
  int64_t stride_w_dim;
  int64_t stride_cs_line;
  int64_t stride_cs_tok;
  int64_t stride_iw_line;
  int64_t stride_iw_step;
  int64_t stride_iw_win;
  int64_t stride_a_tok;
  int64_t stride_b_tok;
  int64_t stride_state_slot;
  int64_t stride_snap_row;
  int64_t stride_snap_step;
  int64_t stride_rawv_slot;
  int64_t stride_rawk_slot;
  int64_t stride_g_slot;
  int64_t stride_beta_slot;
  int64_t stride_gate_tok;
  int64_t stride_gate_head;
  int64_t stride_s_tok;
  int64_t stride_s_head;
  float scale;
  float lower_bound;
  float softplus_beta;
  float softplus_threshold;
  float norm_eps;
  int32_t num_q_heads;
  int32_t num_v_heads;
  int32_t max_cache_len;
  bool o_norm_w_is_fp32;
};

template <
    int kT,
    int kWarps,
    typename ConvWType,
    bool kUseLowerBound,
    KdaVerifyStateMode kStateMode,
    KdaVerifyOutputMode kOutputMode,
    bool kUsePDL>
__global__ void __launch_bounds__(kWarps * 32)
    kda_verify_sm90_kernel(const __grid_constant__ KdaVerifySm90Params<ConvWType> p) {
  static_assert(kT >= 2 && kT <= 8, "kda_verify_sm90 supports 2 <= T <= 8");
  static_assert(kWarps == 8 || kWarps == 16, "kda_verify_sm90 supports kWarps in {8, 16}");
  constexpr int kChunkV = kWarps * kRowsPerWarp;
  constexpr int kVPasses = kKdaV / kChunkV;
  static_assert(kVPasses * kChunkV == kKdaV, "kWarps * 8 must divide V=128");
  constexpr int kPhase1GroupWarps = kWarps / 4;
  static_assert(kPhase1GroupWarps * 4 == kWarps);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane_id = tid & 31;
  const int k_base = lane_id << 2;
  const int lane_grp = (lane_id >> 2) & 7;
  const int load_xor = lane_grp & 6;
  const bool swap_pair = (lane_id & 4) != 0;

  const int hv = static_cast<int>(blockIdx.x) % p.num_v_heads;
  const int b = static_cast<int>(blockIdx.x) / p.num_v_heads;
  const int v_per_q = p.num_v_heads / p.num_q_heads;
  const int q_head = hv / v_per_q;
  const bool is_qk_owner = (hv % v_per_q) == 0;
  const int64_t bos = static_cast<int64_t>(b) * kT;

  device::PDLWaitPrimary<kUsePDL>();

  const int32_t cs_idx = p.conv_state_indices[b];
  if (cs_idx < 0) {
    // Padded CUDA-graph row: leave all state / window / ring buffers untouched
    // and zero outputs so downstream consumers never observe uninitialized data.
    for (int t = warp_id; t < kT; t += kWarps) {
      const int64_t tok = bos + t;
      if constexpr (kOutputMode == KdaVerifyOutputMode::GATED_RMSNORM_FP8) {
        const int64_t q_off = (tok * p.num_v_heads + hv) * kKdaV + k_base;
        *reinterpret_cast<uint32_t*>(p.out_q + q_off) = 0u;
        if (lane_id == 0) {
          p.out_scale[tok * p.stride_s_tok + hv * p.stride_s_head] = 1.0e-10f * (1.0f / 448.0f);
        }
      } else {
        const int64_t o_off = (tok * p.num_v_heads + hv) * kKdaV + k_base;
        *reinterpret_cast<uint2*>(p.o + o_off) = make_uint2(0u, 0u);
      }
    }
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  }

  const int32_t h0_idx = p.cache_indices[b];
  const int32_t inter_idx = (p.inter_state_indices != nullptr) ? p.inter_state_indices[b] : -1;
  int32_t ring_slot = -1;
  if constexpr (kStateMode == KdaVerifyStateMode::RING) {
    ring_slot = p.ring_indices[b];
  }

  __shared__ float4 s_q[kT][32];
  __shared__ float4 s_k[kT][32];
  __shared__ float4 s_eg[kT][32];
  __shared__ float s_v[kT][kKdaV];
  __shared__ float s_beta[kT];
  constexpr int kSOutSteps = (kOutputMode == KdaVerifyOutputMode::RAW_BF16) ? 1 : kT;
  __shared__ alignas(16) bf16_t s_out[kSOutSteps][kKdaV];

  // ---- Phase 1: state-independent conv1d + Q/K L2 norm + gate/beta ----
  // Four independent warp groups handle Q, K, V, and (gate, beta) concurrently.
  const int job = warp_id / kPhase1GroupWarps;
  const int worker = warp_id % kPhase1GroupWarps;
  const int base_cnt = kT / kPhase1GroupWarps;
  const int rem_cnt = kT % kPhase1GroupWarps;
  const int t_begin = worker * base_cnt + (worker < rem_cnt ? worker : rem_cnt);
  const int t_end = t_begin + base_cnt + (worker < rem_cnt ? 1 : 0);

  if (t_begin < t_end) {
    if (job < 3) {
      const int64_t qk_dim = static_cast<int64_t>(p.num_q_heads) * kKdaK;
      const int64_t ch = (job == 0) ? (static_cast<int64_t>(q_head) * kKdaK + k_base)
                                    : ((job == 1) ? (qk_dim + static_cast<int64_t>(q_head) * kKdaK + k_base)
                                                  : (2 * qk_dim + static_cast<int64_t>(hv) * kKdaV + k_base));

      const float4 w0 = load_conv_w4(p.conv_w + (ch + 0) * p.stride_w_dim);
      const float4 w1 = load_conv_w4(p.conv_w + (ch + 1) * p.stride_w_dim);
      const float4 w2 = load_conv_w4(p.conv_w + (ch + 2) * p.stride_w_dim);
      const float4 w3 = load_conv_w4(p.conv_w + (ch + 3) * p.stride_w_dim);
      const float4 bias_v = load_conv_bias4(p.conv_bias != nullptr ? (p.conv_bias + ch) : nullptr);

      const bf16_t* cs_base = p.conv_state + static_cast<int64_t>(cs_idx) * p.stride_cs_line + ch;
      auto fetch_seq = [&](int pos) -> uint2 {
        if (pos < 3) {
          return *reinterpret_cast<const uint2*>(cs_base + static_cast<int64_t>(pos) * p.stride_cs_tok);
        }
        return *reinterpret_cast<const uint2*>(p.x + (bos + (pos - 3)) * p.stride_x_tok + ch);
      };

      uint2 rs0 = fetch_seq(t_begin + 0);
      uint2 rs1 = fetch_seq(t_begin + 1);
      uint2 rs2 = fetch_seq(t_begin + 2);
      float4 fs0 = u2_bf16x4_to_f4(rs0);
      float4 fs1 = u2_bf16x4_to_f4(rs1);
      float4 fs2 = u2_bf16x4_to_f4(rs2);

      const bool write_iw = (p.inter_conv_window != nullptr && inter_idx >= 0) && (job == 2 || is_qk_owner);
      bf16_t* iw_slot =
          write_iw ? (p.inter_conv_window + static_cast<int64_t>(inter_idx) * p.stride_iw_line + ch) : nullptr;

      for (int t = t_begin; t < t_end; ++t) {
        const uint2 rxt = *reinterpret_cast<const uint2*>(p.x + (bos + t) * p.stride_x_tok + ch);
        const float4 fxt = u2_bf16x4_to_f4(rxt);

        float4 yv = make_float4(
            conv_silu_bf16_rt<ConvWType>(bias_v.x, fs0.x, fs1.x, fs2.x, fxt.x, w0),
            conv_silu_bf16_rt<ConvWType>(bias_v.y, fs0.y, fs1.y, fs2.y, fxt.y, w1),
            conv_silu_bf16_rt<ConvWType>(bias_v.z, fs0.z, fs1.z, fs2.z, fxt.z, w2),
            conv_silu_bf16_rt<ConvWType>(bias_v.w, fs0.w, fs1.w, fs2.w, fxt.w, w3));

        rs0 = rs1;
        rs1 = rs2;
        rs2 = rxt;
        fs0 = fs1;
        fs1 = fs2;
        fs2 = fxt;

        if (write_iw) {
          bf16_t* iw_t = iw_slot + static_cast<int64_t>(t) * p.stride_iw_step;
          ptx::st_cs_u2(iw_t + 0 * p.stride_iw_win, rs0);
          ptx::st_cs_u2(iw_t + 1 * p.stride_iw_win, rs1);
          ptx::st_cs_u2(iw_t + 2 * p.stride_iw_win, rs2);
        }

        if (job == 0) {
          const float q_ss = warp_dot_128_f4(yv, yv);
          const float q_rsqrt = ptx::div_full(1.0f, ptx::sqrt_approx_ftz(__fadd_rn(q_ss, 1.0e-6f)));
          yv.x = __fmul_rn(__fmul_rn(yv.x, q_rsqrt), p.scale);
          yv.y = __fmul_rn(__fmul_rn(yv.y, q_rsqrt), p.scale);
          yv.z = __fmul_rn(__fmul_rn(yv.z, q_rsqrt), p.scale);
          yv.w = __fmul_rn(__fmul_rn(yv.w, q_rsqrt), p.scale);
          s_q[t][lane_id] = yv;
        } else if (job == 1) {
          if constexpr (kStateMode == KdaVerifyStateMode::RING) {
            if (is_qk_owner && ring_slot >= 0 && t < p.max_cache_len) {
              const int64_t rk_off = static_cast<int64_t>(ring_slot) * p.stride_rawk_slot +
                                     (static_cast<int64_t>(q_head) * p.max_cache_len + t) * kKdaK + k_base;
              ptx::st_cs_u2(p.replayssm_rawk + rk_off, f4_to_bf16x4_u2(yv));
            }
          }
          const float k_ss = warp_dot_128_f4(yv, yv);
          const float k_rsqrt = ptx::div_full(1.0f, ptx::sqrt_approx_ftz(__fadd_rn(k_ss, 1.0e-6f)));
          yv.x = __fmul_rn(yv.x, k_rsqrt);
          yv.y = __fmul_rn(yv.y, k_rsqrt);
          yv.z = __fmul_rn(yv.z, k_rsqrt);
          yv.w = __fmul_rn(yv.w, k_rsqrt);
          s_k[t][lane_id] = yv;
        } else {
          s_v[t][k_base + 0] = yv.x;
          s_v[t][k_base + 1] = yv.y;
          s_v[t][k_base + 2] = yv.z;
          s_v[t][k_base + 3] = yv.w;
          if constexpr (kStateMode == KdaVerifyStateMode::RING) {
            if (ring_slot >= 0 && t < p.max_cache_len) {
              const int64_t rv_off = static_cast<int64_t>(ring_slot) * p.stride_rawv_slot +
                                     (static_cast<int64_t>(hv) * p.max_cache_len + t) * kKdaV + k_base;
              ptx::st_cs_u2(p.replayssm_rawv + rv_off, f4_to_bf16x4_u2(yv));
            }
          }
        }
      }
    } else {
      const float exp_a = ptx::exp_triton(p.A_log[hv]);
      const float4 dt_v = *reinterpret_cast<const float4*>(p.dt_bias + static_cast<int64_t>(hv) * kKdaK + k_base);
      for (int t = t_begin; t < t_end; ++t) {
        const int64_t tok = bos + t;
        const float4 av = load_bf16x4_to_f4(p.a + tok * p.stride_a_tok + static_cast<int64_t>(hv) * kKdaK + k_base);
        const float bv_s = __bfloat162float(p.b[tok * p.stride_b_tok + hv]);
        const float4 gv = make_float4(
            kda_gate_scalar<kUseLowerBound>(av.x, dt_v.x, exp_a, p.lower_bound, p.softplus_beta, p.softplus_threshold),
            kda_gate_scalar<kUseLowerBound>(av.y, dt_v.y, exp_a, p.lower_bound, p.softplus_beta, p.softplus_threshold),
            kda_gate_scalar<kUseLowerBound>(av.z, dt_v.z, exp_a, p.lower_bound, p.softplus_beta, p.softplus_threshold),
            kda_gate_scalar<kUseLowerBound>(av.w, dt_v.w, exp_a, p.lower_bound, p.softplus_beta, p.softplus_threshold));
        const float4 egv =
            make_float4(ptx::exp_triton(gv.x), ptx::exp_triton(gv.y), ptx::exp_triton(gv.z), ptx::exp_triton(gv.w));
        const float beta = ptx::sigmoid_triton(bv_s);
        s_eg[t][lane_id] = egv;
        if (lane_id == 0) {
          s_beta[t] = beta;
        }
        if constexpr (kStateMode == KdaVerifyStateMode::RING) {
          if (ring_slot >= 0 && t < p.max_cache_len) {
            const int64_t g_off = static_cast<int64_t>(ring_slot) * p.stride_g_slot +
                                  (static_cast<int64_t>(hv) * p.max_cache_len + t) * kKdaK + k_base;
            ptx::st_cs_f4(p.replayssm_g + g_off, gv);
            if (lane_id == 0) {
              const int64_t b_off =
                  static_cast<int64_t>(ring_slot) * p.stride_beta_slot + static_cast<int64_t>(hv) * p.max_cache_len + t;
              ptx::st_cs_f1(p.replayssm_beta + b_off, beta);
            }
          }
        }
      }
    }
  }

  // Overlap pass-0 SSM state loads with Phase 1 completion ahead of the CTA barrier.
  const float* init_head = (h0_idx >= 0) ? (p.ssm_states + static_cast<int64_t>(h0_idx) * p.stride_state_slot +
                                            static_cast<int64_t>(hv) * (kKdaV * kKdaK))
                                         : nullptr;
  float4 st[kRowsPerWarp];
  {
    const int v0_warp_base = warp_id * kRowsPerWarp;
    if (init_head != nullptr) {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        st[r] = ptx::ld_cg_f4(init_head + static_cast<int64_t>(v0_warp_base + (r ^ load_xor)) * kKdaK + k_base);
      }
    } else {
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
  }

  __syncthreads();

  // ---- Phase 2: serial T-step rank-1 delta-rule recurrence ----
  // Keep vp and t rolled so nvcc holds only one pass's st[8] live (~76 regs,
  // 0 spills -> 3 CTAs/SM at 8 warps across RAW_BF16, GATED_RMSNORM, and FP8).
#pragma unroll 1
  for (int vp = 0; vp < kVPasses; ++vp) {
    const int v_warp_base = vp * kChunkV + warp_id * kRowsPerWarp;
    if (vp == 0) {
      if (init_head != nullptr) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          st[r] = add_pos_zero_f4(st[r]);
        }
      }
    } else {
      if (init_head != nullptr) {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          st[r] = add_pos_zero_f4(
              ptx::ld_cg_f4(init_head + static_cast<int64_t>(v_warp_base + (r ^ load_xor)) * kKdaK + k_base));
        }
      } else {
#pragma unroll
        for (int r = 0; r < kRowsPerWarp; ++r) {
          st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }

    // Complete the 3-bit row permutation r -> r ^ lane_grp in registers so
    // the 128-byte aligned load layout turns into the 9-shuffle reduction layout.
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; r += 2) {
      const float4 v0 = st[r];
      const float4 v1 = st[r + 1];
      st[r] = swap_pair ? v1 : v0;
      st[r + 1] = swap_pair ? v0 : v1;
    }

#pragma unroll 1
    for (int t = 0; t < kT; ++t) {
      const float4 qv = s_q[t][lane_id];
      const float4 kv = s_k[t][lane_id];
      const float4 egv = s_eg[t][lane_id];
      const float beta = s_beta[t];

      float dk[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        st[r].x = __fmul_rn(st[r].x, egv.x);
        st[r].y = __fmul_rn(st[r].y, egv.y);
        st[r].z = __fmul_rn(st[r].z, egv.z);
        st[r].w = __fmul_rn(st[r].w, egv.w);
        dk[r] = local_dot4(st[r], kv);
      }

      const float my_dot_k = reduce_permuted_rows8(dk);
      const float my_dv = __fmul_rn(__fsub_rn(s_v[t][v_warp_base + lane_grp], my_dot_k), beta);

      float dv_v[kRowsPerWarp];
      dv_v[0] = my_dv;
#pragma unroll
      for (int r = 1; r < kRowsPerWarp; ++r) {
        dv_v[r] = __shfl_xor_sync(0xffffffffu, my_dv, r << 2);
      }

      float dq[kRowsPerWarp];
#pragma unroll
      for (int r = 0; r < kRowsPerWarp; ++r) {
        st[r].x = fmaf(kv.x, dv_v[r], st[r].x);
        st[r].y = fmaf(kv.y, dv_v[r], st[r].y);
        st[r].z = fmaf(kv.z, dv_v[r], st[r].z);
        st[r].w = fmaf(kv.w, dv_v[r], st[r].w);
        dq[r] = local_dot4(st[r], qv);
      }

      const float my_dot_q = reduce_permuted_rows8(dq);
      if ((lane_id & 3) == 0) {
        const bf16_t out_val = __float2bfloat16_rn(my_dot_q);
        if constexpr (kOutputMode == KdaVerifyOutputMode::RAW_BF16) {
          p.o[((bos + t) * p.num_v_heads + hv) * kKdaV + v_warp_base + lane_grp] = out_val;
        } else {
          s_out[t][v_warp_base + lane_grp] = out_val;
        }
      }

      if constexpr (kStateMode == KdaVerifyStateMode::SNAPSHOT) {
        if (inter_idx >= 0) {
          float* snap_base = p.inter_states + static_cast<int64_t>(inter_idx) * p.stride_snap_row +
                             static_cast<int64_t>(t) * p.stride_snap_step + static_cast<int64_t>(hv) * (kKdaV * kKdaK);
#pragma unroll
          for (int r = 0; r < kRowsPerWarp; r += 2) {
            const float4 s0 = swap_pair ? st[r + 1] : st[r];
            const float4 s1 = swap_pair ? st[r] : st[r + 1];
            ptx::st_cs_f4(snap_base + static_cast<int64_t>(v_warp_base + (r ^ load_xor)) * kKdaK + k_base, s0);
            ptx::st_cs_f4(snap_base + static_cast<int64_t>(v_warp_base + ((r + 1) ^ load_xor)) * kKdaK + k_base, s1);
          }
        }
      }
    }
  }

  // ---- Phase 3: optional warp-per-token in-register gated RMSNorm (+ FP8 quant) ----
  if constexpr (kOutputMode != KdaVerifyOutputMode::RAW_BF16) {
    __syncthreads();
    if (warp_id < kT) {
      const float4 wv = p.o_norm_w_is_fp32
                            ? *reinterpret_cast<const float4*>(static_cast<const float*>(p.o_norm_w) + k_base)
                            : load_bf16x4_to_f4(static_cast<const bf16_t*>(p.o_norm_w) + k_base);
      const int t = warp_id;
      const int64_t tok = bos + t;
      const float4 xv = load_bf16x4_to_f4(&s_out[t][k_base]);
      const float4 gv = load_bf16x4_to_f4(
          p.norm_gate + tok * p.stride_gate_tok + static_cast<int64_t>(hv) * p.stride_gate_head + k_base);

      // Match Triton FusedRMSNormGated reduction tree across 32 lanes (4 elems/lane).
      float ss = local_dot4(xv, xv);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 16));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 8));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 4));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));

      const float var_eps = __fadd_rn(__fmul_rn(ss, 1.0f / static_cast<float>(kKdaV)), p.norm_eps);
      const float rstd = ptx::div_full(1.0f, ptx::sqrt_approx_ftz(var_eps));

      float y0 = __fmul_rn(__fmul_rn(__fmul_rn(xv.x, rstd), wv.x), ptx::sigmoid_triton(gv.x));
      float y1 = __fmul_rn(__fmul_rn(__fmul_rn(xv.y, rstd), wv.y), ptx::sigmoid_triton(gv.y));
      float y2 = __fmul_rn(__fmul_rn(__fmul_rn(xv.z, rstd), wv.z), ptx::sigmoid_triton(gv.z));
      float y3 = __fmul_rn(__fmul_rn(__fmul_rn(xv.w, rstd), wv.w), ptx::sigmoid_triton(gv.w));

      if constexpr (kOutputMode == KdaVerifyOutputMode::GATED_RMSNORM_BF16) {
        const int64_t o_off = (tok * p.num_v_heads + hv) * kKdaV + k_base;
        *reinterpret_cast<uint2*>(p.o + o_off) = f4_to_bf16x4_u2(make_float4(y0, y1, y2, y3));
      } else {
        // Round through BF16 to match FusedRMSNormGated -> per_token_group_quant_fp8 boundary.
        y0 = bf16_rt(y0);
        y1 = bf16_rt(y1);
        y2 = bf16_rt(y2);
        y3 = bf16_rt(y3);

        constexpr float kFp8Max = 448.0f;
        constexpr float kFp8MaxInv = 1.0f / 448.0f;
        constexpr float kScaleEps = 1.0e-10f;

        float amax = kScaleEps;
        amax = fmaxf(amax, fabsf(y0));
        amax = fmaxf(amax, fabsf(y1));
        amax = fmaxf(amax, fabsf(y2));
        amax = fmaxf(amax, fabsf(y3));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        const float scale = __fmul_rn(amax, kFp8MaxInv);
        const float inv = ptx::div_full(kFp8Max, amax);
        const uint16_t lo2 = ptx::cvt_rn_satfinite_e4m3x2(__fmul_rn(y0, inv), __fmul_rn(y1, inv));
        const uint16_t hi2 = ptx::cvt_rn_satfinite_e4m3x2(__fmul_rn(y2, inv), __fmul_rn(y3, inv));
        const uint32_t packed4 = static_cast<uint32_t>(lo2) | (static_cast<uint32_t>(hi2) << 16);

        const int64_t q_off = (tok * p.num_v_heads + hv) * kKdaV + k_base;
        *reinterpret_cast<uint32_t*>(p.out_q + q_off) = packed4;
        if (lane_id == 0) {
          p.out_scale[tok * p.stride_s_tok + hv * p.stride_s_head] = scale;
        }
      }
    }
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace kda_verify_sm90_detail

template <
    int kT,
    int kWarps,
    typename ConvWType,
    bool kUseLowerBound,
    KdaVerifyStateMode kStateMode,
    KdaVerifyOutputMode kOutputMode,
    bool kUsePDL>
struct KdaVerifySm90Kernel {
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView conv_w,
      const tvm::ffi::Optional<tvm::ffi::TensorView> conv_bias,
      const tvm::ffi::TensorView conv_state,
      const tvm::ffi::TensorView conv_state_indices,
      const tvm::ffi::Optional<tvm::ffi::TensorView> inter_conv_window,
      const tvm::ffi::Optional<tvm::ffi::TensorView> inter_state_indices,
      const tvm::ffi::TensorView a,
      const tvm::ffi::TensorView b,
      const tvm::ffi::TensorView A_log,
      const tvm::ffi::TensorView dt_bias,
      const tvm::ffi::TensorView ssm_states,
      const tvm::ffi::TensorView cache_indices,
      const tvm::ffi::Optional<tvm::ffi::TensorView> inter_states,
      const tvm::ffi::Optional<tvm::ffi::TensorView> replayssm_rawv,
      const tvm::ffi::Optional<tvm::ffi::TensorView> replayssm_rawk,
      const tvm::ffi::Optional<tvm::ffi::TensorView> replayssm_g,
      const tvm::ffi::Optional<tvm::ffi::TensorView> replayssm_beta,
      const tvm::ffi::Optional<tvm::ffi::TensorView> ring_indices,
      const tvm::ffi::Optional<tvm::ffi::TensorView> norm_gate,
      const tvm::ffi::Optional<tvm::ffi::TensorView> o_norm_w,
      const tvm::ffi::Optional<tvm::ffi::TensorView> o,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_q,
      const tvm::ffi::Optional<tvm::ffi::TensorView> out_scale,
      const int64_t num_q_heads,
      const int64_t num_v_heads,
      const double scale,
      const double lower_bound,
      const double softplus_beta,
      const double softplus_threshold,
      const double norm_eps) {
    using namespace host;
    using namespace kda_verify_sm90_detail;

    SymbolicSize seq_len_sym{"seq_len"};
    SymbolicSize dim_sym{"dim"};
    SymbolicSize batch_sym{"batch"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();

    CHECK_HOST(num_q_heads > 0 && num_v_heads > 0 && (num_v_heads % num_q_heads == 0))
        << "kda_verify_sm90: invalid head counts H=" << num_q_heads << " HV=" << num_v_heads;
    const int64_t expected_dim = 2 * num_q_heads * kKdaK + num_v_heads * kKdaV;
    dim_sym.set_value(expected_dim);

    TensorMatcher({seq_len_sym, dim_sym})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(8)
        .verify(x);

    const int64_t seq_len = seq_len_sym.unwrap();
    CHECK_HOST(seq_len % kT == 0) << "kda_verify_sm90: seq_len=" << seq_len << " not divisible by T=" << kT;
    const int64_t batch = seq_len / kT;
    batch_sym.set_value(batch);

    TensorMatcher({dim_sym, kConvW})  //
        .with_strides({-1, 1})
        .with_device<kDLCUDA>(dev)
        .with_dtype<ConvWType>()
        .ensure_alignment(sizeof(ConvWType) * kConvW)
        .verify(conv_w);

    const ConvWType* conv_bias_ptr = nullptr;
    if (conv_bias.has_value()) {
      const tvm::ffi::TensorView bv = conv_bias.value();
      TensorMatcher({dim_sym})  //
          .with_device<kDLCUDA>(dev)
          .with_dtype<ConvWType>()
          .ensure_alignment(sizeof(ConvWType) * 4)
          .verify(bv);
      conv_bias_ptr = static_cast<const ConvWType*>(bv.data_ptr());
    }

    TensorMatcher({-1, dim_sym, kConvW - 1})  //
        .with_strides({-1, 1, -1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .verify(conv_state);
    CHECK_HOST(
        (reinterpret_cast<uintptr_t>(conv_state.data_ptr()) % 8 == 0) && (conv_state.stride(0) % 4 == 0) &&
        (conv_state.stride(2) % 4 == 0))
        << "kda_verify_sm90: conv_state must be 8-byte aligned on dim chunks";

    TensorMatcher({batch_sym})  //
        .with_dtype<int32_t>()
        .with_device<kDLCUDA>(dev)
        .verify(conv_state_indices)
        .verify(cache_indices);

    bf16_t* iw_ptr = nullptr;
    int64_t stride_iw_line = 0;
    int64_t stride_iw_step = 0;
    int64_t stride_iw_win = 0;
    if (inter_conv_window.has_value()) {
      const tvm::ffi::TensorView iw = inter_conv_window.value();
      TensorMatcher({-1, -1, dim_sym, kConvW - 1})  //
          .with_strides({-1, -1, 1, -1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(dev)
          .verify(iw);
      CHECK_HOST(iw.size(1) >= kT) << "kda_verify_sm90: inter_conv_window steps=" << iw.size(1) << " < T=" << kT;
      CHECK_HOST(
          (reinterpret_cast<uintptr_t>(iw.data_ptr()) % 8 == 0) && (iw.stride(0) % 4 == 0) && (iw.stride(1) % 4 == 0) &&
          (iw.stride(3) % 4 == 0))
          << "kda_verify_sm90: inter_conv_window must be 8-byte aligned on dim chunks";
      iw_ptr = static_cast<bf16_t*>(iw.data_ptr());
      stride_iw_line = iw.stride(0);
      stride_iw_step = iw.stride(1);
      stride_iw_win = iw.stride(3);
    }

    const int32_t* inter_idx_ptr = nullptr;
    if (inter_state_indices.has_value()) {
      const tvm::ffi::TensorView ii = inter_state_indices.value();
      TensorMatcher({batch_sym})  //
          .with_dtype<int32_t>()
          .with_device<kDLCUDA>(dev)
          .verify(ii);
      inter_idx_ptr = static_cast<const int32_t*>(ii.data_ptr());
    } else {
      CHECK_HOST(!inter_conv_window.has_value() && kStateMode != KdaVerifyStateMode::SNAPSHOT)
          << "kda_verify_sm90: inter_state_indices required when saving window or snapshots";
    }

    TensorMatcher({seq_len_sym, num_v_heads * kKdaK})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(8)
        .verify(a);

    TensorMatcher({seq_len_sym, num_v_heads})  //
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device<kDLCUDA>(dev)
        .verify(b);

    TensorMatcher({num_v_heads})  //
        .with_dtype<fp32_t>()
        .with_device<kDLCUDA>(dev)
        .verify(A_log);

    TensorMatcher({num_v_heads * kKdaK})  //
        .with_dtype<fp32_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(dt_bias);

    TensorMatcher({-1, num_v_heads, kKdaV, kKdaK})  //
        .with_strides({-1, kKdaV * kKdaK, kKdaK, 1})
        .with_dtype<fp32_t>()
        .with_device<kDLCUDA>(dev)
        .ensure_alignment(16)
        .verify(ssm_states);

    float* snap_ptr = nullptr;
    int64_t stride_snap_row = 0;
    int64_t stride_snap_step = 0;
    if constexpr (kStateMode == KdaVerifyStateMode::SNAPSHOT) {
      CHECK_HOST(inter_states.has_value()) << "kda_verify_sm90: snapshot mode requires inter_states";
      const tvm::ffi::TensorView sv = inter_states.value();
      TensorMatcher({-1, -1, num_v_heads, kKdaV, kKdaK})  //
          .with_strides({-1, -1, kKdaV * kKdaK, kKdaK, 1})
          .with_dtype<fp32_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(16)
          .verify(sv);
      CHECK_HOST(sv.size(1) >= kT) << "kda_verify_sm90: inter_states steps=" << sv.size(1) << " < T=" << kT;
      snap_ptr = static_cast<float*>(sv.data_ptr());
      stride_snap_row = sv.stride(0);
      stride_snap_step = sv.stride(1);
    }

    bf16_t* rawv_ptr = nullptr;
    bf16_t* rawk_ptr = nullptr;
    float* ring_g_ptr = nullptr;
    float* ring_beta_ptr = nullptr;
    const int32_t* ring_idx_ptr = nullptr;
    int64_t stride_rawv_slot = 0;
    int64_t stride_rawk_slot = 0;
    int64_t stride_g_slot = 0;
    int64_t stride_beta_slot = 0;
    int32_t max_cache_len = 0;
    if constexpr (kStateMode == KdaVerifyStateMode::RING) {
      CHECK_HOST(
          replayssm_rawv.has_value() && replayssm_rawk.has_value() && replayssm_g.has_value() &&
          replayssm_beta.has_value())
          << "kda_verify_sm90: ring mode requires all four replayssm_* tensors";
      const tvm::ffi::TensorView rv = replayssm_rawv.value();
      const tvm::ffi::TensorView rk = replayssm_rawk.value();
      const tvm::ffi::TensorView rg = replayssm_g.value();
      const tvm::ffi::TensorView rb = replayssm_beta.value();

      SymbolicSize r_slots{"ring_slots"};
      SymbolicSize r_len{"ring_len"};
      TensorMatcher({r_slots, num_v_heads, r_len, kKdaV})  //
          .with_strides({-1, -1, kKdaV, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(8)
          .verify(rv);
      const int64_t ring_len = r_len.unwrap();
      CHECK_HOST(ring_len >= kT) << "kda_verify_sm90: replayssm ring_len=" << ring_len << " < T=" << kT;
      CHECK_HOST(rv.stride(1) == ring_len * kKdaV) << "kda_verify_sm90: replayssm_rawv inner dims must be packed";

      TensorMatcher({r_slots, num_q_heads, r_len, kKdaK})  //
          .with_strides({-1, ring_len * kKdaK, kKdaK, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(8)
          .verify(rk);

      TensorMatcher({r_slots, num_v_heads, r_len, kKdaK})  //
          .with_strides({-1, ring_len * kKdaK, kKdaK, 1})
          .with_dtype<fp32_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(16)
          .verify(rg);

      TensorMatcher({r_slots, num_v_heads, r_len})  //
          .with_strides({-1, ring_len, 1})
          .with_dtype<fp32_t>()
          .with_device<kDLCUDA>(dev)
          .verify(rb);

      rawv_ptr = static_cast<bf16_t*>(rv.data_ptr());
      rawk_ptr = static_cast<bf16_t*>(rk.data_ptr());
      ring_g_ptr = static_cast<float*>(rg.data_ptr());
      ring_beta_ptr = static_cast<float*>(rb.data_ptr());
      stride_rawv_slot = rv.stride(0);
      stride_rawk_slot = rk.stride(0);
      stride_g_slot = rg.stride(0);
      stride_beta_slot = rb.stride(0);
      max_cache_len = static_cast<int32_t>(ring_len);

      if (ring_indices.has_value()) {
        const tvm::ffi::TensorView ri = ring_indices.value();
        TensorMatcher({batch_sym})  //
            .with_dtype<int32_t>()
            .with_device<kDLCUDA>(dev)
            .verify(ri);
        ring_idx_ptr = static_cast<const int32_t*>(ri.data_ptr());
      } else {
        ring_idx_ptr = static_cast<const int32_t*>(cache_indices.data_ptr());
      }
    }

    const bf16_t* gate_ptr = nullptr;
    const void* onorm_w_ptr = nullptr;
    int64_t stride_gate_tok = 0;
    int64_t stride_gate_head = 0;
    bool o_norm_w_is_fp32 = false;
    if constexpr (kOutputMode != KdaVerifyOutputMode::RAW_BF16) {
      CHECK_HOST(norm_gate.has_value() && o_norm_w.has_value())
          << "kda_verify_sm90: fused norm output mode requires norm_gate and o_norm_w";
      const tvm::ffi::TensorView ng = norm_gate.value();
      const tvm::ffi::TensorView nw = o_norm_w.value();
      TensorMatcher({seq_len_sym, num_v_heads, kKdaV})  //
          .with_strides({-1, -1, 1})
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(8)
          .verify(ng);
      TensorMatcher({kKdaV})  //
          .with_dtype<bf16_t, fp32_t>()
          .with_device<kDLCUDA>(dev)
          .verify(nw);
      o_norm_w_is_fp32 = is_type<fp32_t>(nw.dtype());
      const size_t nw_align = o_norm_w_is_fp32 ? 16 : 8;
      CHECK_HOST(reinterpret_cast<uintptr_t>(nw.data_ptr()) % nw_align == 0)
          << "kda_verify_sm90: o_norm_w must be vector-aligned";
      gate_ptr = static_cast<const bf16_t*>(ng.data_ptr());
      onorm_w_ptr = nw.data_ptr();
      stride_gate_tok = ng.stride(0);
      stride_gate_head = ng.stride(1);
    }

    bf16_t* o_ptr = nullptr;
    fp8_e4m3_t* out_q_ptr = nullptr;
    float* out_scale_ptr = nullptr;
    int64_t stride_s_tok = 0;
    int64_t stride_s_head = 0;
    if constexpr (kOutputMode == KdaVerifyOutputMode::GATED_RMSNORM_FP8) {
      CHECK_HOST(out_q.has_value() && out_scale.has_value())
          << "kda_verify_sm90: FP8 output mode requires out_q and out_scale";
      const tvm::ffi::TensorView oq = out_q.value();
      const tvm::ffi::TensorView os = out_scale.value();
      TensorMatcher({seq_len_sym, num_v_heads * kKdaV})  //
          .with_dtype<fp8_e4m3_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(4)
          .verify(oq);
      TensorMatcher({seq_len_sym, num_v_heads})  //
          .with_strides({-1, -1})
          .with_dtype<fp32_t>()
          .with_device<kDLCUDA>(dev)
          .verify(os);
      out_q_ptr = static_cast<fp8_e4m3_t*>(oq.data_ptr());
      out_scale_ptr = static_cast<float*>(os.data_ptr());
      stride_s_tok = os.stride(0);
      stride_s_head = os.stride(1);
    } else {
      CHECK_HOST(o.has_value()) << "kda_verify_sm90: BF16 output mode requires o";
      const tvm::ffi::TensorView ov = o.value();
      TensorMatcher({seq_len_sym, num_v_heads, kKdaV})  //
          .with_dtype<bf16_t>()
          .with_device<kDLCUDA>(dev)
          .ensure_alignment(8)
          .verify(ov);
      o_ptr = static_cast<bf16_t*>(ov.data_ptr());
    }

    if (batch == 0) {
      return;
    }

    const KdaVerifySm90Params<ConvWType> params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .conv_w = static_cast<const ConvWType*>(conv_w.data_ptr()),
        .conv_bias = conv_bias_ptr,
        .conv_state = static_cast<const bf16_t*>(conv_state.data_ptr()),
        .conv_state_indices = static_cast<const int32_t*>(conv_state_indices.data_ptr()),
        .inter_conv_window = iw_ptr,
        .inter_state_indices = inter_idx_ptr,
        .a = static_cast<const bf16_t*>(a.data_ptr()),
        .b = static_cast<const bf16_t*>(b.data_ptr()),
        .A_log = static_cast<const float*>(A_log.data_ptr()),
        .dt_bias = static_cast<const float*>(dt_bias.data_ptr()),
        .ssm_states = static_cast<const float*>(ssm_states.data_ptr()),
        .cache_indices = static_cast<const int32_t*>(cache_indices.data_ptr()),
        .inter_states = snap_ptr,
        .replayssm_rawv = rawv_ptr,
        .replayssm_rawk = rawk_ptr,
        .replayssm_g = ring_g_ptr,
        .replayssm_beta = ring_beta_ptr,
        .ring_indices = ring_idx_ptr,
        .norm_gate = gate_ptr,
        .o_norm_w = onorm_w_ptr,
        .o = o_ptr,
        .out_q = out_q_ptr,
        .out_scale = out_scale_ptr,
        .stride_x_tok = x.stride(0),
        .stride_w_dim = conv_w.stride(0),
        .stride_cs_line = conv_state.stride(0),
        .stride_cs_tok = conv_state.stride(2),
        .stride_iw_line = stride_iw_line,
        .stride_iw_step = stride_iw_step,
        .stride_iw_win = stride_iw_win,
        .stride_a_tok = a.stride(0),
        .stride_b_tok = b.stride(0),
        .stride_state_slot = ssm_states.stride(0),
        .stride_snap_row = stride_snap_row,
        .stride_snap_step = stride_snap_step,
        .stride_rawv_slot = stride_rawv_slot,
        .stride_rawk_slot = stride_rawk_slot,
        .stride_g_slot = stride_g_slot,
        .stride_beta_slot = stride_beta_slot,
        .stride_gate_tok = stride_gate_tok,
        .stride_gate_head = stride_gate_head,
        .stride_s_tok = stride_s_tok,
        .stride_s_head = stride_s_head,
        .scale = static_cast<float>(scale),
        .lower_bound = static_cast<float>(lower_bound),
        .softplus_beta = static_cast<float>(softplus_beta),
        .softplus_threshold = static_cast<float>(softplus_threshold),
        .norm_eps = static_cast<float>(norm_eps),
        .num_q_heads = static_cast<int32_t>(num_q_heads),
        .num_v_heads = static_cast<int32_t>(num_v_heads),
        .max_cache_len = max_cache_len,
        .o_norm_w_is_fp32 = o_norm_w_is_fp32,
    };

    const dim3 grid(static_cast<uint32_t>(batch * num_v_heads));
    LaunchKernel(grid, kWarps * 32, dev.unwrap())
        .enable_pdl(kUsePDL)(
            kda_verify_sm90_kernel<kT, kWarps, ConvWType, kUseLowerBound, kStateMode, kOutputMode, kUsePDL>, params);
  }
};

}  // namespace sglang
