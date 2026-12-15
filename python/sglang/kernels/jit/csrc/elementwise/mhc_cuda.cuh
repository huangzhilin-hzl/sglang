#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <cuda_bf16.h>
#include <dlpack/dlpack.h>
#include <math_constants.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>

namespace sglang {

namespace device::mhc::ptx {

template <int kBarId, int kNumThreads>
SGL_DEVICE void barrier_sync() {
  asm volatile("barrier.sync %0, %1;" ::"n"(kBarId), "n"(kNumThreads) : "memory");
}

SGL_DEVICE float rcp_approx_f32(float d) {
  float r;
  asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(d));
  return r;
}

}  // namespace device::mhc::ptx

namespace device::mhc {

constexpr int kHcMult = 4;
constexpr int kHcMult2 = kHcMult * kHcMult;
constexpr int kHcMixCols = kHcMult * (2 + kHcMult);

// Fast IEEE-exact division on positive normal operands (one rcp.approx + Newton
// step + residual FMA). Caller guards operands stay bounded away from subnormals
// and overflow across all iterations.
template <bool kBounded>
SGL_DEVICE float sinkhorn_div(float x, float d) {
  if constexpr (!kBounded) {
    return x / d;
  }
  float r = ptx::rcp_approx_f32(d);
  const float e = __fmaf_rn(-d, r, 1.0f);
  r = __fmaf_rn(r, e, r);
  const float q = __fmaf_rn(r, x, 0.0f);
  const float rem = __fmaf_rn(-d, q, x);
  return __fmaf_rn(r, rem, q);
}

// 4-lane XOR sum for the 4x4 Sinkhorn matrix stored across lanes 0..15.
// kSpan=1 sums rows ({0..3}, {4..7}, ...); kSpan=4 sums columns ({0,4,8,12}, ...).
template <int kSpan>
SGL_DEVICE float sum4_matrix(float x, uint32_t mask) {
  x = __fadd_rn(x, __shfl_xor_sync(mask, x, 2 * kSpan));
  return __fadd_rn(x, __shfl_xor_sync(mask, x, kSpan));
}

template <bool kBounded>
SGL_DEVICE float finish_sinkhorn(float c, int32_t sinkhorn_repeat, float eps) {
  constexpr uint32_t kMask16 = 0x0000ffffu;
  c = sinkhorn_div<kBounded>(c, __fadd_rn(sum4_matrix<4>(c, kMask16), eps));
#pragma unroll 1
  for (int32_t t = 1; t < sinkhorn_repeat; ++t) {
    c = sinkhorn_div<kBounded>(c, __fadd_rn(sum4_matrix<1>(c, kMask16), eps));
    c = sinkhorn_div<kBounded>(c, __fadd_rn(sum4_matrix<4>(c, kMask16), eps));
  }
  return c;
}

// 4-way ILP split-K summation helper (unrolled tail avoids serial load stalls).
SGL_DEVICE float sum_strided_range(const float* __restrict__ ptr, int64_t stride, int32_t begin, int32_t end) {
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int32_t s = begin;
  for (; s + 3 < end; s += 4) {
    a0 = __fadd_rn(a0, ptr[static_cast<int64_t>(s + 0) * stride]);
    a1 = __fadd_rn(a1, ptr[static_cast<int64_t>(s + 1) * stride]);
    a2 = __fadd_rn(a2, ptr[static_cast<int64_t>(s + 2) * stride]);
    a3 = __fadd_rn(a3, ptr[static_cast<int64_t>(s + 3) * stride]);
  }
  const int32_t rem = end - s;
  if (rem >= 1) a0 = __fadd_rn(a0, ptr[static_cast<int64_t>(s + 0) * stride]);
  if (rem >= 2) a1 = __fadd_rn(a1, ptr[static_cast<int64_t>(s + 1) * stride]);
  if (rem >= 3) a2 = __fadd_rn(a2, ptr[static_cast<int64_t>(s + 2) * stride]);
  return __fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3));
}

// 8-channel warp reduction using 16 XOR shuffles instead of 40.
// Preserves the exact 16 -> 8 -> 4 -> 2 -> 1 XOR tree per channel; on exit,
// lane 4*j (j in 0..7) holds the full-warp sum of g[j].
SGL_DEVICE float partial8_warp_reduce(float (&g)[8], uint32_t lane) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    g[j] = __fadd_rn(g[j], __shfl_xor_sync(warp::kFullMask, g[j], 16));
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float z = (lane & 16u) ? g[j + 4] : g[j];
    g[j] = __fadd_rn(z, __shfl_xor_sync(warp::kFullMask, z, 8));
  }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float z = (lane & 8u) ? g[j + 2] : g[j];
    g[j] = __fadd_rn(z, __shfl_xor_sync(warp::kFullMask, z, 4));
  }
  float z = (lane & 4u) ? g[1] : g[0];
  z = __fadd_rn(z, __shfl_xor_sync(warp::kFullMask, z, 2));
  return __fadd_rn(z, __shfl_xor_sync(warp::kFullMask, z, 1));
}

// Matches mhc_post_tilelang / mhc_post_split_h contraction order bitwise:
// round comb[0][i] * residual[0] first, FMA post[i] * x, then streams 1..3.
SGL_DEVICE bf16_t
compute_post_elem(float x_val, const float (&old_vals)[4], float post_i, const float (&comb_col)[4]) {
  float v = __fmul_rn(comb_col[0], old_vals[0]);
  v = __fmaf_rn(post_i, x_val, v);
  v = __fmaf_rn(comb_col[1], old_vals[1], v);
  v = __fmaf_rn(comb_col[2], old_vals[2], v);
  v = __fmaf_rn(comb_col[3], old_vals[3], v);
  return __float2bfloat16_rn(v);
}

}  // namespace device::mhc

// ============================================================================
// 1. mhc_post (hc_mult == 4)
// ============================================================================

struct MhcPostParams {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ residual;
  const float* __restrict__ post;
  const float* __restrict__ comb;
  bf16_t* __restrict__ out;
  int64_t num_tokens;
  int64_t hidden_size;
  uint32_t num_h_blocks;
};

// 64 threads (2 warps) x 8 bf16 = 512 elements per CTA pass (128-bit LDG/STG).
// Computing one output stream at a time avoids staging 4 output vectors in
// registers, keeping register usage low and occupancy high across all shapes.
template <bool kUsePDL>
__global__ __launch_bounds__(64) void mhc_post_kernel(const __grid_constant__ MhcPostParams p) {
  using namespace device;
  using vec_t = AlignedVector<bf16_t, 8>;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const uint32_t h_block = blockIdx.y;
  const uint32_t tid = threadIdx.x;
  const int64_t num_vecs = p.hidden_size >> 3;
  const int64_t stride_vecs = static_cast<int64_t>(p.num_h_blocks) * 64;

  PDLWaitPrimary<kUsePDL>();

  const float* __restrict__ post_ptr = assume_global(p.post) + row * 4;
  const float* __restrict__ comb_ptr = assume_global(p.comb) + row * 16;
  const bf16_t* __restrict__ x_row = assume_global(p.x) + row * p.hidden_size;
  const bf16_t* __restrict__ res_row = assume_global(p.residual) + row * (4 * p.hidden_size);
  bf16_t* __restrict__ out_row = assume_global(p.out) + row * (4 * p.hidden_size);

  float post_v[4];
  float comb_v[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    post_v[i] = post_ptr[i];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      comb_v[i][k] = comb_ptr[k * 4 + i];
    }
  }

  for (int64_t vi = static_cast<int64_t>(h_block) * 64 + tid; vi < num_vecs; vi += stride_vecs) {
    vec_t x_vec;
    x_vec.load(x_row, vi);
    vec_t r0, r1, r2, r3;
    r0.load(res_row, vi);
    r1.load(res_row + p.hidden_size, vi);
    r2.load(res_row + 2 * p.hidden_size, vi);
    r3.load(res_row + 3 * p.hidden_size, vi);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      vec_t out_vec;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float old_f[4] = {
            __bfloat162float(r0[e]),
            __bfloat162float(r1[e]),
            __bfloat162float(r2[e]),
            __bfloat162float(r3[e]),
        };
        out_vec[e] = mhc::compute_post_elem(__bfloat162float(x_vec[e]), old_f, post_v[i], comb_v[i]);
      }
      out_vec.store(out_row + static_cast<int64_t>(i) * p.hidden_size, vi);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL>
struct MhcPostKernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView post,
      const tvm::ffi::TensorView comb,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({T, 4, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(residual)
        .verify(out);
    TensorMatcher({T, 4})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(post);
    TensorMatcher({T, 4, 4})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(comb);

    const int64_t num_tokens = T.unwrap();
    const int64_t hidden_size = H.unwrap();
    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0)
        << "mhc_post_cuda requires hidden_size > 0 and divisible by 8, got " << hidden_size;
    if (num_tokens == 0) return;

    uint32_t num_h_blocks = 1u;
    if (num_tokens <= 128) {
      num_h_blocks = static_cast<uint32_t>(div_ceil(hidden_size, static_cast<int64_t>(512)));
    } else if (num_tokens <= 1024) {
      num_h_blocks = static_cast<uint32_t>(div_ceil(hidden_size, static_cast<int64_t>(1024)));
    }

    MhcPostParams params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(post.data_ptr()),
        static_cast<const float*>(comb.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        num_tokens,
        hidden_size,
        num_h_blocks,
    };

    const dim3 grid(static_cast<uint32_t>(num_tokens), num_h_blocks);
    LaunchKernel(grid, 64u, dev.unwrap()).enable_pdl(kUsePDL)(mhc_post_kernel<kUsePDL>, params);
  }
};

// ============================================================================
// 2. mhc_pre_big_fuse (_with_norm) (hc_mult == 4)
// ============================================================================

struct MhcPreBigFuseParams {
  const float* __restrict__ gemm_out_mul;
  const float* __restrict__ gemm_out_sqrsum;
  const float* __restrict__ hc_scale;
  const float* __restrict__ hc_base;
  const bf16_t* __restrict__ residual;
  const bf16_t* __restrict__ norm_weight;
  float* __restrict__ post_mix;
  float* __restrict__ comb_mix;
  bf16_t* __restrict__ layer_input;
  int64_t num_tokens;
  int64_t hidden_size;
  int32_t n_splits;
  int32_t gemm_last_dim;
  int32_t sinkhorn_repeat;
  float rms_eps;
  float hc_pre_eps;
  float hc_sinkhorn_eps;
  float hc_post_mult;
  float norm_eps;
};

// (1 + kWorkerWarps) warps per token CTA with fully decoupled Sinkhorn & worker paths:
//   - kWorkerWarps == 8 (288 threads) for small/medium batches (M <= 128): halves
//     HBM loop iterations per CTA to minimize cold-L2 latency at 1 CTA/SM.
//   - kWorkerWarps == 4 (160 threads) for large batches (M > 128): maximizes CTAs/SM
//     and sustained HBM bandwidth.
//   - When n_splits >= 8, warps 0..3 cooperate via barrier 1 (128 threads) with
//     4-way ILP split-K loads before branching into independent Sinkhorn & worker paths.
//   - Warp 0 owns comb + 16-lane SIMT Sinkhorn and NEVER enters worker barriers 2/3.
//   - Warp 1 computes pre & post, publishes s_pre to worker warps via barrier 2.
//   - Worker warps collapse the 4 residual streams, stash bf16 intermediates in
//     bank-conflict-free dynamic shared memory when kWithNorm is enabled, and sync
//     via barrier 3 for fused RMSNorm.
template <bool kWithNorm, bool kEpsOutsideSqrt, int kWorkerWarps, bool kUsePDL>
__global__ __launch_bounds__((1 + kWorkerWarps) * 32) void mhc_pre_big_fuse_kernel(
    const __grid_constant__ MhcPreBigFuseParams p) {
  using namespace device;
  using vec_t = AlignedVector<bf16_t, 8>;
  constexpr uint32_t kWorkerThreads = static_cast<uint32_t>(kWorkerWarps) * 32u;
  constexpr uint32_t kHelperWarps = 4;
  static_assert(kWorkerWarps == 4 || kWorkerWarps == 8);

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = get_lane_id();
  const uint32_t num_vecs = static_cast<uint32_t>(p.hidden_size >> 3);

  extern __shared__ __align__(16) bf16_t s_y[];
  __shared__ float s_split_red[kHelperWarps][32];
  __shared__ float s_pre[4];
  __shared__ float s_sq[kWorkerWarps];

  // Prologue before PDL wait: preload static scale/base for warps 0 & 1.
  float scale_val = 0.0f;
  float base_val = 0.0f;
  if (warp == 0u && lane < 16u) {
    scale_val = p.hc_scale[2];
    base_val = p.hc_base[8u + lane];
  } else if (warp == 1u && lane < 8u) {
    scale_val = (lane < 4u) ? p.hc_scale[0] : p.hc_scale[1];
    base_val = p.hc_base[lane];
  }

  PDLWaitPrimary<kUsePDL>();

  const float* __restrict__ mul_base = assume_global(p.gemm_out_mul);
  const float* __restrict__ sq_base = assume_global(p.gemm_out_sqrsum);
  const bf16_t* __restrict__ res_row = assume_global(p.residual) + row * (4 * p.hidden_size);
  bf16_t* __restrict__ out_row = assume_global(p.layer_input) + row * p.hidden_size;

  const int32_t n_splits = p.n_splits;
  const bool multi_warp_splits = (n_splits >= 8);
  const int64_t mul_split_stride = p.num_tokens * static_cast<int64_t>(p.gemm_last_dim);
  const int64_t sq_split_stride = p.num_tokens;
  const float inv_hc_h = 1.0f / static_cast<float>(4 * p.hidden_size);

  if (multi_warp_splits && warp < kHelperWarps) {
    if (lane <= 24u) {
      const int32_t chunk = (n_splits + static_cast<int32_t>(kHelperWarps) - 1) / static_cast<int32_t>(kHelperWarps);
      const int32_t s_begin = static_cast<int32_t>(warp) * chunk;
      const int32_t s_end = (s_begin + chunk < n_splits) ? (s_begin + chunk) : n_splits;
      const float* ptr;
      int64_t stride;
      if (lane < 24u) {
        const int32_t ch = (lane < 16u) ? static_cast<int32_t>(8u + lane) : static_cast<int32_t>(lane - 16u);
        ptr = mul_base + row * static_cast<int64_t>(p.gemm_last_dim) + ch;
        stride = mul_split_stride;
      } else {
        ptr = sq_base + row;
        stride = sq_split_stride;
      }
      s_split_red[warp][lane] = mhc::sum_strided_range(ptr, stride, s_begin, s_end);
    }
    mhc::ptx::barrier_sync<1, kHelperWarps * 32>();
  }

  // Independent Sinkhorn path (Warp 0 only; never enters worker barriers 2/3).
  if (warp == 0u) {
    float sum = 0.0f;
    if (multi_warp_splits) {
      if (lane < 16u || lane == 24u) {
        sum = __fadd_rn(
            __fadd_rn(s_split_red[0][lane], s_split_red[1][lane]),
            __fadd_rn(s_split_red[2][lane], s_split_red[3][lane]));
      }
    } else if (lane < 16u) {
      const float* ptr = mul_base + row * static_cast<int64_t>(p.gemm_last_dim) + static_cast<int32_t>(8u + lane);
      sum = mhc::sum_strided_range(ptr, mul_split_stride, 0, n_splits);
    } else if (lane == 24u) {
      sum = mhc::sum_strided_range(sq_base + row, sq_split_stride, 0, n_splits);
    }
    const float sq_total = __shfl_sync(warp::kFullMask, sum, 24);
    const float mean_sq = sq_total * inv_hc_h;
    const float rms =
        kEpsOutsideSqrt ? (1.0f / (sqrtf(mean_sq) + p.rms_eps)) : rsqrtf(mean_sq + p.rms_eps);
    if (lane < 16u) {
      constexpr uint32_t kMask16 = 0x0000ffffu;
      float c = __fmaf_rn(sum * rms, scale_val, base_val);
      float hi = fmaxf(-CUDART_INF_F, c);
      hi = fmaxf(hi, __shfl_xor_sync(kMask16, hi, 2, 4));
      hi = fmaxf(hi, __shfl_xor_sync(kMask16, hi, 1, 4));
      c = expf(c - hi);
      c = c / mhc::sum4_matrix<1>(c, kMask16) + p.hc_sinkhorn_eps;
      const bool can_fast = (p.sinkhorn_repeat <= 24) && (p.hc_sinkhorn_eps >= 1e-6f) &&
                            (p.hc_sinkhorn_eps <= 1e-2f) &&
                            __all_sync(kMask16, c >= p.hc_sinkhorn_eps && c <= 1.0f + 2.0f * p.hc_sinkhorn_eps);
      if (can_fast) {
        c = mhc::finish_sinkhorn<true>(c, p.sinkhorn_repeat, p.hc_sinkhorn_eps);
      } else {
        c = mhc::finish_sinkhorn<false>(c, p.sinkhorn_repeat, p.hc_sinkhorn_eps);
      }
      assume_global(p.comb_mix)[row * 16 + lane] = c;
    }
    PDLTriggerSecondary<kUsePDL>();
    return;
  }

  // Worker path (Warps 1..kWorkerWarps): Warp 1 produces s_pre & post_mix.
  if (warp == 1u) {
    float sum = 0.0f;
    if (multi_warp_splits) {
      if (lane <= 8u) {
        const uint32_t slot = 16u + lane;
        sum = __fadd_rn(
            __fadd_rn(s_split_red[0][slot], s_split_red[1][slot]),
            __fadd_rn(s_split_red[2][slot], s_split_red[3][slot]));
      }
    } else if (lane < 8u) {
      const float* ptr = mul_base + row * static_cast<int64_t>(p.gemm_last_dim) + static_cast<int32_t>(lane);
      sum = mhc::sum_strided_range(ptr, mul_split_stride, 0, n_splits);
    } else if (lane == 8u) {
      sum = mhc::sum_strided_range(sq_base + row, sq_split_stride, 0, n_splits);
    }
    const float sq_total = __shfl_sync(warp::kFullMask, sum, 8);
    const float mean_sq = sq_total * inv_hc_h;
    const float rms =
        kEpsOutsideSqrt ? (1.0f / (sqrtf(mean_sq) + p.rms_eps)) : rsqrtf(mean_sq + p.rms_eps);
    if (lane < 8u) {
      const float affine = __fmaf_rn(sum * rms, scale_val, base_val);
      const float sig = 1.0f / (1.0f + expf(0.0f - affine));
      if (lane < 4u) {
        s_pre[lane] = sig + p.hc_pre_eps;
      } else {
        assume_global(p.post_mix)[row * 4 + (lane - 4u)] = sig * p.hc_post_mult;
      }
    }
  }

  // Publish s_pre[0..3] across the worker warps (never waits on Warp 0).
  mhc::ptx::barrier_sync<2, kWorkerThreads>();

  const uint32_t worker_tid = tid - 32u;
  const uint32_t worker_warp = warp - 1u;
  const float pre0 = s_pre[0];
  const float pre1 = s_pre[1];
  const float pre2 = s_pre[2];
  const float pre3 = s_pre[3];

  float local_sq = 0.0f;
  vec_t* s_y_vec = reinterpret_cast<vec_t*>(s_y);

  for (uint32_t vi = worker_tid; vi < num_vecs; vi += kWorkerThreads) {
    vec_t r0, r1, r2, r3;
    r0.load(res_row, vi);
    r1.load(res_row + p.hidden_size, vi);
    r2.load(res_row + 2 * p.hidden_size, vi);
    r3.load(res_row + 3 * p.hidden_size, vi);
    vec_t y_cur;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float x = __fmul_rn(pre0, __bfloat162float(r0[e]));
      x = __fmaf_rn(pre1, __bfloat162float(r1[e]), x);
      x = __fmaf_rn(pre2, __bfloat162float(r2[e]), x);
      x = __fmaf_rn(pre3, __bfloat162float(r3[e]), x);
      if constexpr (kWithNorm) {
        local_sq = __fmaf_rn(x, x, local_sq);
      }
      y_cur[e] = __float2bfloat16_rn(x);
    }
    if constexpr (kWithNorm) {
      s_y_vec[vi] = y_cur;
    } else {
      y_cur.store(out_row, vi);
    }
  }

  if constexpr (kWithNorm) {
    local_sq = warp::reduce_sum<32, 1>(local_sq);
    if (lane == 0u) {
      s_sq[worker_warp] = local_sq;
    }
    mhc::ptx::barrier_sync<3, kWorkerThreads>();

    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWorkerWarps; ++w) {
      total_sq = __fadd_rn(total_sq, s_sq[w]);
    }
    const float inv_rms = rsqrtf(total_sq * (1.0f / static_cast<float>(p.hidden_size)) + p.norm_eps);
    const bf16_t* __restrict__ w_ptr = assume_global(p.norm_weight);

    for (uint32_t vi = worker_tid; vi < num_vecs; vi += kWorkerThreads) {
      const vec_t y_vec = s_y_vec[vi];
      vec_t w_vec;
      w_vec.load(w_ptr, vi);
      vec_t out_vec;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float scaled = __bfloat162float(y_vec[e]) * inv_rms;
        out_vec[e] = __float2bfloat16_rn(scaled * __bfloat162float(w_vec[e]));
      }
      out_vec.store(out_row, vi);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <bool kWithNorm, bool kEpsOutsideSqrt, bool kUsePDL>
struct MhcPreBigFuseKernel {
  static constexpr int64_t kMaxHidden = 16384;

  static void run(
      const tvm::ffi::TensorView gemm_out_mul,
      const tvm::ffi::TensorView gemm_out_sqrsum,
      const tvm::ffi::TensorView hc_scale,
      const tvm::ffi::TensorView hc_base,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView post_mix,
      const tvm::ffi::TensorView comb_mix,
      const tvm::ffi::TensorView layer_input,
      const tvm::ffi::Optional<tvm::ffi::TensorView> norm_weight,
      const float rms_eps,
      const float hc_pre_eps,
      const float hc_sinkhorn_eps,
      const float hc_post_mult,
      const int32_t sinkhorn_repeat,
      const float norm_eps) {
    using namespace host;
    auto S = SymbolicSize{"n_splits"};
    auto T = SymbolicSize{"num_tokens"};
    auto G = SymbolicSize{"gemm_last_dim"};
    auto H = SymbolicSize{"hidden_size"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({S, T, G})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(gemm_out_mul);
    TensorMatcher({S, T})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(gemm_out_sqrsum);
    TensorMatcher({3})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(hc_scale);
    TensorMatcher({24})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(hc_base);
    TensorMatcher({T, 4, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(residual);
    TensorMatcher({T, 4})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(post_mix);
    TensorMatcher({T, 16})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(comb_mix);
    TensorMatcher({T, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(layer_input);

    const bf16_t* norm_weight_ptr = nullptr;
    if constexpr (kWithNorm) {
      CHECK_HOST(norm_weight.has_value()) << "mhc_pre_big_fuse_cuda(with_norm=True) requires norm_weight";
      TensorMatcher({H})  //
          .with_dtype<bf16_t>()
          .with_device<kDLGPU>(dev)
          .ensure_alignment(16)
          .verify(norm_weight.value());
      norm_weight_ptr = static_cast<const bf16_t*>(norm_weight.value().data_ptr());
    }

    const int64_t num_tokens = T.unwrap();
    const int64_t hidden_size = H.unwrap();
    const int64_t n_splits = S.unwrap();
    const int64_t gemm_last_dim = G.unwrap();
    CHECK_HOST(n_splits >= 1) << "n_splits must be >= 1, got " << n_splits;
    CHECK_HOST(gemm_last_dim >= 24) << "gemm_last_dim must be >= 24, got " << gemm_last_dim;
    CHECK_HOST(sinkhorn_repeat >= 1) << "sinkhorn_repeat must be >= 1, got " << sinkhorn_repeat;
    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0 && hidden_size <= kMaxHidden)
        << "hidden_size must be a multiple of 8 in (0, " << kMaxHidden << "], got " << hidden_size;
    if (num_tokens == 0) return;

    MhcPreBigFuseParams params{
        static_cast<const float*>(gemm_out_mul.data_ptr()),
        static_cast<const float*>(gemm_out_sqrsum.data_ptr()),
        static_cast<const float*>(hc_scale.data_ptr()),
        static_cast<const float*>(hc_base.data_ptr()),
        static_cast<const bf16_t*>(residual.data_ptr()),
        norm_weight_ptr,
        static_cast<float*>(post_mix.data_ptr()),
        static_cast<float*>(comb_mix.data_ptr()),
        static_cast<bf16_t*>(layer_input.data_ptr()),
        num_tokens,
        hidden_size,
        static_cast<int32_t>(n_splits),
        static_cast<int32_t>(gemm_last_dim),
        sinkhorn_repeat,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult,
        norm_eps,
    };

    const std::size_t smem_bytes = kWithNorm ? static_cast<std::size_t>(hidden_size) * sizeof(bf16_t) : 0u;
    if (num_tokens <= 128 && hidden_size > 2048) {
      LaunchKernel(static_cast<uint32_t>(num_tokens), 288u, dev.unwrap(), smem_bytes)
          .enable_pdl(kUsePDL)(mhc_pre_big_fuse_kernel<kWithNorm, kEpsOutsideSqrt, 8, kUsePDL>, params);
    } else {
      LaunchKernel(static_cast<uint32_t>(num_tokens), 160u, dev.unwrap(), smem_bytes)
          .enable_pdl(kUsePDL)(mhc_pre_big_fuse_kernel<kWithNorm, kEpsOutsideSqrt, 4, kUsePDL>, params);
    }
  }
};

// ============================================================================
// 3. mhc_fused_post_pre_fma & mhc_pre_gemm_sqrsum (hc_mult == 4, 8-col XOR)
// ============================================================================

struct MhcSplitKParams {
  const float* __restrict__ prev_comb;     // nullptr when !kFusePost
  const bf16_t* __restrict__ residual_in;  // prev_residual (kFusePost) or residual (!kFusePost)
  const float* __restrict__ prev_post;     // nullptr when !kFusePost
  const bf16_t* __restrict__ hidden_in;    // nullptr when !kFusePost
  const float* __restrict__ pre_fn;        // [24, 4, H] fp32
  float* __restrict__ mixes_partial;       // [split_k, M, 24] fp32
  float* __restrict__ sqrsum_partial;      // [split_k, M] fp32
  bf16_t* __restrict__ cur_residual_out;   // [M, 4, H] bf16, nullptr when !kFusePost
  int64_t num_tokens;
  int64_t hidden_size;
  uint32_t split_k;
};

// One CTA owns `kRowsPerCTA` tokens x 8 mix output columns (3 column tiles for
// 24 outputs) x 1 hidden-dimension split. Weights are read via coalesced 128-bit
// float4 loads and reused across all `kRowsPerCTA` rows; channel partials are
// reduced with 8-way XOR warp shuffle (`partial8_warp_reduce`).
template <bool kFusePost, int kRowsPerCTA, int kNumThreads, bool kUsePDL>
__global__ __launch_bounds__(kNumThreads, 2) void mhc_splitk_mix_kernel(const __grid_constant__ MhcSplitKParams p) {
  using namespace device;
  using bvec4_t = AlignedVector<bf16_t, 4>;
  using fvec4_t = AlignedVector<float, 4>;
  constexpr int kWarps = kNumThreads / 32;
  constexpr int kCols = 8;
  constexpr int kColTiles = 3;
  static_assert(kNumThreads % 32 == 0 && kWarps <= 8);
  static_assert(kRowsPerCTA >= 1 && kRowsPerCTA <= 4);
  static_assert(kNumThreads >= kRowsPerCTA * 16);
  static_assert(kNumThreads >= kRowsPerCTA * kCols);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = get_lane_id();

  const uint32_t row_blocks = static_cast<uint32_t>((p.num_tokens + kRowsPerCTA - 1) / kRowsPerCTA);
  const uint32_t bid = blockIdx.x;
  const uint32_t row_tile = bid % row_blocks;
  const uint32_t col_tile = (bid / row_blocks) % kColTiles;
  const uint32_t split = bid / (row_blocks * kColTiles);

  const int64_t row0 = static_cast<int64_t>(row_tile) * kRowsPerCTA;
  const int64_t col0 = static_cast<int64_t>(col_tile) * kCols;
  const bool is_owner = (col_tile == 0u);

  __shared__ float s_post[kFusePost ? kRowsPerCTA : 1][4];
  __shared__ float s_comb[kFusePost ? kRowsPerCTA : 1][4][4];
  __shared__ float s_mul[kWarps][kRowsPerCTA * kCols];
  __shared__ float s_sq[kWarps][kRowsPerCTA];

  PDLWaitPrimary<kUsePDL>();

  const bf16_t* __restrict__ res_in = assume_global(p.residual_in);
  const float* __restrict__ fn_ptr = assume_global(p.pre_fn);
  float* __restrict__ mul_out = assume_global(p.mixes_partial);
  float* __restrict__ sq_out = assume_global(p.sqrsum_partial);

  if constexpr (kFusePost) {
    const float* __restrict__ post_in = assume_global(p.prev_post);
    const float* __restrict__ comb_in = assume_global(p.prev_comb);
    if (tid < static_cast<uint32_t>(kRowsPerCTA * 4)) {
      const int u = static_cast<int>(tid >> 2);
      const int i = static_cast<int>(tid & 3u);
      const int64_t r = row0 + u;
      s_post[u][i] = (r < p.num_tokens) ? post_in[r * 4 + i] : 0.0f;
    }
    if (tid < static_cast<uint32_t>(kRowsPerCTA * 16)) {
      const int u = static_cast<int>(tid >> 4);
      const int rem = static_cast<int>(tid & 15u);
      const int k = rem >> 2;
      const int i = rem & 3;
      const int64_t r = row0 + u;
      s_comb[u][i][k] = (r < p.num_tokens) ? comb_in[r * 16 + k * 4 + i] : 0.0f;
    }
    __syncthreads();
  }

  const bf16_t* __restrict__ hidden_in = kFusePost ? assume_global(p.hidden_in) : nullptr;
  bf16_t* __restrict__ res_out = kFusePost ? assume_global(p.cur_residual_out) : nullptr;

  float acc[kRowsPerCTA][kCols] = {};
  float sq[kRowsPerCTA] = {};

  const uint32_t num_vec4 = static_cast<uint32_t>(p.hidden_size >> 2);
  const uint32_t vec4_per_split = (num_vec4 + p.split_k - 1u) / p.split_k;
  const uint32_t v_start = split * vec4_per_split;
  const uint32_t v_end = (v_start + vec4_per_split < num_vec4) ? (v_start + vec4_per_split) : num_vec4;
  const int64_t H = p.hidden_size;
  const int64_t H4 = 4 * H;

  for (uint32_t v = v_start + tid; v < v_end; v += kNumThreads) {
    // Preload all 4 streams before the weight loop so weight loads overlap
    // across all 4 streams without serializing on per-stream residual fetches.
    bvec4_t cur[kRowsPerCTA][4];
    if constexpr (kFusePost) {
#pragma unroll
      for (int u = 0; u < kRowsPerCTA; ++u) {
        const int64_t r = row0 + u;
        if (r < p.num_tokens) {
          bvec4_t x_v;
          x_v.load(hidden_in + r * H, v);
          bvec4_t prev_v[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            prev_v[k].load(res_in + r * H4 + static_cast<int64_t>(k) * H, v);
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float post_i = s_post[u][i];
            const float comb_col[4] = {s_comb[u][i][0], s_comb[u][i][1], s_comb[u][i][2], s_comb[u][i][3]};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float old_f[4] = {
                  __bfloat162float(prev_v[0][e]),
                  __bfloat162float(prev_v[1][e]),
                  __bfloat162float(prev_v[2][e]),
                  __bfloat162float(prev_v[3][e]),
              };
              const bf16_t rounded = mhc::compute_post_elem(__bfloat162float(x_v[e]), old_f, post_i, comb_col);
              cur[u][i][e] = rounded;
              if (is_owner) {
                const float rf = __bfloat162float(rounded);
                sq[u] = __fmaf_rn(rf, rf, sq[u]);
              }
            }
            if (is_owner) {
              cur[u][i].store(res_out + r * H4 + static_cast<int64_t>(i) * H, v);
            }
          }
        }
      }
    } else {
#pragma unroll
      for (int u = 0; u < kRowsPerCTA; ++u) {
        const int64_t r = row0 + u;
        if (r < p.num_tokens) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            cur[u][i].load(res_in + r * H4 + static_cast<int64_t>(i) * H, v);
            if (is_owner) {
#pragma unroll
              for (int e = 0; e < 4; ++e) {
                const float rf = __bfloat162float(cur[u][i][e]);
                sq[u] = __fmaf_rn(rf, rf, sq[u]);
              }
            }
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float vf[kRowsPerCTA][4];
#pragma unroll
      for (int u = 0; u < kRowsPerCTA; ++u) {
        if (row0 + u < p.num_tokens) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            vf[u][e] = __bfloat162float(cur[u][i][e]);
          }
        }
      }
      const float* __restrict__ fn_i = fn_ptr + col0 * H4 + static_cast<int64_t>(i) * H;
#pragma unroll
      for (int j = 0; j < kCols; ++j) {
        fvec4_t w;
        w.load(fn_i + static_cast<int64_t>(j) * H4, v);
#pragma unroll
        for (int u = 0; u < kRowsPerCTA; ++u) {
          if (row0 + u < p.num_tokens) {
            float a = acc[u][j];
            a = __fmaf_rn(w[0], vf[u][0], a);
            a = __fmaf_rn(w[1], vf[u][1], a);
            a = __fmaf_rn(w[2], vf[u][2], a);
            a = __fmaf_rn(w[3], vf[u][3], a);
            acc[u][j] = a;
          }
        }
      }
    }
  }

  // Warp-level 8-channel XOR reduction.
#pragma unroll
  for (int u = 0; u < kRowsPerCTA; ++u) {
    const float ch_sum = mhc::partial8_warp_reduce(acc[u], lane);
    if ((lane & 3u) == 0u) {
      s_mul[warp][u * kCols + static_cast<int>(lane >> 2)] = ch_sum;
    }
    if (is_owner) {
      const float sq_sum = warp::reduce_sum<32, 1>(sq[u]);
      if (lane == 0u) {
        s_sq[warp][u] = sq_sum;
      }
    }
  }

  __syncthreads();

  if (tid < static_cast<uint32_t>(kRowsPerCTA * kCols)) {
    const int u = static_cast<int>(tid / kCols);
    const int j = static_cast<int>(tid % kCols);
    const int64_t r = row0 + u;
    if (r < p.num_tokens) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        total = __fadd_rn(total, s_mul[w][tid]);
      }
      mul_out[(static_cast<int64_t>(split) * p.num_tokens + r) * 24 + col0 + j] = total;
    }
  }

  if (is_owner && tid < static_cast<uint32_t>(kRowsPerCTA)) {
    const int64_t r = row0 + static_cast<int64_t>(tid);
    if (r < p.num_tokens) {
      float total = 0.0f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        total = __fadd_rn(total, s_sq[w][tid]);
      }
      sq_out[static_cast<int64_t>(split) * p.num_tokens + r] = total;
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int kRowsPerCTA, int kNumThreads, bool kUsePDL>
struct MhcFusedPostPreFmaKernel {
  static void run(
      const tvm::ffi::TensorView prev_comb,
      const tvm::ffi::TensorView prev_residual,
      const tvm::ffi::TensorView prev_post,
      const tvm::ffi::TensorView hidden_in,
      const tvm::ffi::TensorView pre_fn,
      const tvm::ffi::TensorView mixes_partial,
      const tvm::ffi::TensorView sqrsum_partial,
      const tvm::ffi::TensorView cur_residual_out) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto S = SymbolicSize{"split_k"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T, 4, 4})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(prev_comb);
    TensorMatcher({T, 4, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(prev_residual)
        .verify(cur_residual_out);
    TensorMatcher({T, 4})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(prev_post);
    TensorMatcher({T, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(hidden_in);
    TensorMatcher({24, 4, H})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(pre_fn);
    TensorMatcher({S, T, 24})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(mixes_partial);
    TensorMatcher({S, T})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(sqrsum_partial);

    const int64_t num_tokens = T.unwrap();
    const int64_t hidden_size = H.unwrap();
    const int64_t split_k = S.unwrap();
    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0)
        << "mhc_fused_post_pre_fma_cuda requires hidden_size > 0 and divisible by 8, got " << hidden_size;
    CHECK_HOST(split_k >= 1) << "split_k must be >= 1, got " << split_k;
    if (num_tokens == 0) return;

    MhcSplitKParams params{
        static_cast<const float*>(prev_comb.data_ptr()),
        static_cast<const bf16_t*>(prev_residual.data_ptr()),
        static_cast<const float*>(prev_post.data_ptr()),
        static_cast<const bf16_t*>(hidden_in.data_ptr()),
        static_cast<const float*>(pre_fn.data_ptr()),
        static_cast<float*>(mixes_partial.data_ptr()),
        static_cast<float*>(sqrsum_partial.data_ptr()),
        static_cast<bf16_t*>(cur_residual_out.data_ptr()),
        num_tokens,
        hidden_size,
        static_cast<uint32_t>(split_k),
    };

    const uint32_t row_blocks = static_cast<uint32_t>(div_ceil(num_tokens, static_cast<int64_t>(kRowsPerCTA)));
    const uint32_t grid = row_blocks * 3u * static_cast<uint32_t>(split_k);
    LaunchKernel(grid, static_cast<uint32_t>(kNumThreads), dev.unwrap())
        .enable_pdl(kUsePDL)(mhc_splitk_mix_kernel<true, kRowsPerCTA, kNumThreads, kUsePDL>, params);
  }
};

template <int kRowsPerCTA, int kNumThreads, bool kUsePDL>
struct MhcPreGemmSqrsumKernel {
  static void run(
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView pre_fn,
      const tvm::ffi::TensorView mixes_partial,
      const tvm::ffi::TensorView sqrsum_partial) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto H = SymbolicSize{"hidden_size"};
    auto S = SymbolicSize{"split_k"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();

    TensorMatcher({T, 4, H})  //
        .with_dtype<bf16_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(residual);
    TensorMatcher({24, 4, H})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(16)
        .verify(pre_fn);
    TensorMatcher({S, T, 24})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(mixes_partial);
    TensorMatcher({S, T})  //
        .with_dtype<fp32_t>()
        .with_device<kDLGPU>(dev)
        .ensure_alignment(4)
        .verify(sqrsum_partial);

    const int64_t num_tokens = T.unwrap();
    const int64_t hidden_size = H.unwrap();
    const int64_t split_k = S.unwrap();
    CHECK_HOST(hidden_size > 0 && hidden_size % 8 == 0)
        << "mhc_pre_gemm_sqrsum_cuda requires hidden_size > 0 and divisible by 8, got " << hidden_size;
    CHECK_HOST(split_k >= 1) << "split_k must be >= 1, got " << split_k;
    if (num_tokens == 0) return;

    MhcSplitKParams params{
        nullptr,
        static_cast<const bf16_t*>(residual.data_ptr()),
        nullptr,
        nullptr,
        static_cast<const float*>(pre_fn.data_ptr()),
        static_cast<float*>(mixes_partial.data_ptr()),
        static_cast<float*>(sqrsum_partial.data_ptr()),
        nullptr,
        num_tokens,
        hidden_size,
        static_cast<uint32_t>(split_k),
    };

    const uint32_t row_blocks = static_cast<uint32_t>(div_ceil(num_tokens, static_cast<int64_t>(kRowsPerCTA)));
    const uint32_t grid = row_blocks * 3u * static_cast<uint32_t>(split_k);
    LaunchKernel(grid, static_cast<uint32_t>(kNumThreads), dev.unwrap())
        .enable_pdl(kUsePDL)(mhc_splitk_mix_kernel<false, kRowsPerCTA, kNumThreads, kUsePDL>, params);
  }
};

}  // namespace sglang
