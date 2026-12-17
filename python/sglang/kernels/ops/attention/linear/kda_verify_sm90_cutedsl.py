"""CuTe-DSL implementation of the fused SM90 KDA chain spec-verify kernel.

This is a 1:1 CuTe-DSL counterpart to ``kda_verify_sm90.cuh`` /
``kda_verify_sm90.py`` for direct side-by-side accuracy, register/spill,
compile-time, host-launch, and in-graph latency comparisons on Hopper (SM90):

  1. Phase 1: 4-job warp split (Q conv + L2 norm, K conv + L2 norm, V conv,
     gate/beta) with zero Q/K conv duplication across V=128 rows and streaming
     (.cs) intermediate_conv_window / ReplaySSM ring writes.
  2. Phase 2: permuted 8-row warp register reduction (9 shuffles per 8 rows,
     128-bit ld.global.cg.v4.f32 state loads, 128-bit st.global.cs.v4.f32
     snapshot stores, rolled T-step / V-pass loops for zero register spills,
     16 warps for single-wave grids and 8 warps for multi-wave grids).
  3. Phase 3: optional warp-per-token in-register sigmoid-gated RMSNorm and
     block-128 FP8 E4M3 quantization (row-major or DeepGEMM column-major TMA
     aligned scales).

Compiled with TVM-FFI (``--enable-tvm-ffi``) and dynamic layouts so one
compiled binary handles all batch sizes B, head counts (H, HV), and pool sizes.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.linear.kda_verify_sm90 import (
    KdaVerifyOutputMode,
    KdaVerifyStateMode,
    _select_num_warps,
    supports_kda_verify_sm90,
)

_KDA_HEAD_DIM = 128
_KDA_CONV_WIDTH = 4
_ROWS_PER_WARP = 8
_NEG_LOG2E = -1.4426950408889634
_LOG2E = 1.4426950408889634
_FP8_MAX = 448.0
_FP8_MAX_INV = 1.0 / 448.0
_SCALE_EPS = 1.0e-10

_COMPILED_CACHE: Dict[Tuple, object] = {}


# ---------------------------------------------------------------------------
# Vectorized PTX helpers (matching kda_verify_sm90.cuh instruction-for-instruction)
# ---------------------------------------------------------------------------


@dsl_user_op
def _ex2_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    out = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "ex2.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _sqrt_approx_ftz(x: Float32, *, loc=None, ip=None) -> Float32:
    out = llvm.inline_asm(
        T.f32(),
        [Float32(x).ir_value(loc=loc, ip=ip)],
        "sqrt.approx.ftz.f32 $0, $1;",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _div_full(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    out = llvm.inline_asm(
        T.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "div.full.f32 $0, $1, $2;",
        "=f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(out)


@dsl_user_op
def _ld_cg_f4(ptr_i64: Int64, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_f4(ptr_i64: Int64, *, loc=None, ip=None):
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_cs_f4(
    ptr_i64: Int64,
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            Float32(a0).ir_value(loc=loc, ip=ip),
            Float32(a1).ir_value(loc=loc, ip=ip),
            Float32(a2).ir_value(loc=loc, ip=ip),
            Float32(a3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_cs_f1(ptr_i64: Int64, a0: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip), Float32(a0).ir_value(loc=loc, ip=ip)],
        "st.global.cs.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_u64(ptr_i64: Int64, *, loc=None, ip=None) -> Int64:
    out = llvm.inline_asm(
        T.i64(),
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        "ld.global.u64 $0, [$1];",
        "=l,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int64(out)


@dsl_user_op
def _st_u64(ptr_i64: Int64, val: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.global.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_cs_u64(ptr_i64: Int64, val: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(ptr_i64).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.global.cs.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _u64_bf16x4_to_f4(val: Int64, *, loc=None, ip=None):
    """Unpack 4 BF16 values packed in an int64 into 4 FP32 registers."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(val).ir_value(loc=loc, ip=ip)],
        "{\n\t"
        ".reg .b32 lo, hi;\n\t"
        "mov.b64 {lo, hi}, $4;\n\t"
        "shl.b32 $0, lo, 16;\n\t"
        "and.b32 $1, lo, 0xFFFF0000;\n\t"
        "shl.b32 $2, hi, 16;\n\t"
        "and.b32 $3, hi, 0xFFFF0000;\n\t"
        "}",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f4_to_bf16x4_u64(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    *,
    loc=None,
    ip=None,
) -> Int64:
    """Convert 4 FP32 values to 4 packed BF16 values in one int64."""
    out = llvm.inline_asm(
        T.i64(),
        [
            Float32(a0).ir_value(loc=loc, ip=ip),
            Float32(a1).ir_value(loc=loc, ip=ip),
            Float32(a2).ir_value(loc=loc, ip=ip),
            Float32(a3).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .b32 lo, hi;\n\t"
        "cvt.rn.bf16x2.f32 lo, $2, $1;\n\t"
        "cvt.rn.bf16x2.f32 hi, $4, $3;\n\t"
        "mov.b64 $0, {lo, hi};\n\t"
        "}",
        "=l,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int64(out)


@dsl_user_op
def _cvt_rn_satfinite_e4m3x2_pack4(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Convert 4 FP32 values to 4 packed FP8 E4M3FN bytes in one int32."""
    out = llvm.inline_asm(
        T.i32(),
        [
            Float32(a0).ir_value(loc=loc, ip=ip),
            Float32(a1).ir_value(loc=loc, ip=ip),
            Float32(a2).ir_value(loc=loc, ip=ip),
            Float32(a3).ir_value(loc=loc, ip=ip),
        ],
        "{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;\n\t"
        "cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;\n\t"
        "mov.b32 $0, {lo, hi};\n\t"
        "}",
        "=r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(out)


@cute.jit
def _bf16_rt(v: Float32) -> Float32:
    return Float32(BFloat16(v))


@cute.jit
def _exp_triton(x: Float32) -> Float32:
    return _ex2_approx_ftz(x * Float32(_LOG2E))


@cute.jit
def _sigmoid_triton(x: Float32) -> Float32:
    return _div_full(
        Float32(1.0), Float32(1.0) + _ex2_approx_ftz(x * Float32(_NEG_LOG2E))
    )


@cute.jit
def _conv_silu_bf16_rt(
    bias: Float32,
    fs0: Float32,
    fs1: Float32,
    fs2: Float32,
    fxt: Float32,
    w0: Float32,
    w1: Float32,
    w2: Float32,
    w3: Float32,
    CONV_W_IS_BF16: cutlass.Constexpr[bool],
) -> Float32:
    if cutlass.const_expr(CONV_W_IS_BF16):
        acc = bias + _bf16_rt(fs0 * w0)
        acc = acc + _bf16_rt(fs1 * w1)
        acc = acc + _bf16_rt(fs2 * w2)
        acc = acc + _bf16_rt(fxt * w3)
    else:
        acc = fs0 * w0 + bias
        acc = fs1 * w1 + acc
        acc = fs2 * w2 + acc
        acc = fxt * w3 + acc
    den = Float32(1.0) + _ex2_approx_ftz(acc * Float32(_NEG_LOG2E))
    return _bf16_rt(_div_full(acc, den))


@cute.jit
def _kda_gate_scalar(
    a_val: Float32,
    dt_bias_val: Float32,
    exp_a_log: Float32,
    lower_bound: Float32,
    softplus_beta: Float32,
    softplus_threshold: Float32,
    USE_LOWER_BOUND: cutlass.Constexpr[bool],
) -> Float32:
    gx = a_val + dt_bias_val
    if cutlass.const_expr(USE_LOWER_BOUND):
        return lower_bound * _sigmoid_triton(exp_a_log * gx)
    beta_x = softplus_beta * gx
    sp = gx
    if beta_x <= softplus_threshold:
        sp = _div_full(Float32(1.0), softplus_beta) * cute.math.log(
            Float32(1.0) + _exp_triton(beta_x), fastmath=True
        )
    return (-exp_a_log) * sp


@cute.jit
def _local_dot4(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    b0: Float32,
    b1: Float32,
    b2: Float32,
    b3: Float32,
) -> Float32:
    return (a0 * b0 + a1 * b1) + (a2 * b2 + a3 * b3)


@cute.jit
def _warp_sum_32(v: Float32) -> Float32:
    v = v + cute.arch.shuffle_sync_bfly(v, offset=16, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=8, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=4, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=2, mask=-1, mask_and_clamp=31)
    v = v + cute.arch.shuffle_sync_bfly(v, offset=1, mask=-1, mask_and_clamp=31)
    return v


@cute.jit
def _reduce_permuted_rows8(d: cute.Tensor) -> Float32:
    """9-shuffle warp reduction for 8 permuted rows (identical to kda_verify_sm90.cuh)."""
    a0 = d[0] + cute.arch.shuffle_sync_bfly(d[4], offset=16, mask=-1, mask_and_clamp=31)
    a1 = d[1] + cute.arch.shuffle_sync_bfly(d[5], offset=16, mask=-1, mask_and_clamp=31)
    a2 = d[2] + cute.arch.shuffle_sync_bfly(d[6], offset=16, mask=-1, mask_and_clamp=31)
    a3 = d[3] + cute.arch.shuffle_sync_bfly(d[7], offset=16, mask=-1, mask_and_clamp=31)
    lo = a0 + cute.arch.shuffle_sync_bfly(a2, offset=8, mask=-1, mask_and_clamp=31)
    hi = a1 + cute.arch.shuffle_sync_bfly(a3, offset=8, mask=-1, mask_and_clamp=31)
    c = lo + cute.arch.shuffle_sync_bfly(hi, offset=4, mask=-1, mask_and_clamp=31)
    c = c + cute.arch.shuffle_sync_bfly(c, offset=2, mask=-1, mask_and_clamp=31)
    c = c + cute.arch.shuffle_sync_bfly(c, offset=1, mask=-1, mask_and_clamp=31)
    return c


@cute.kernel
def kda_verify_sm90_cutedsl_kernel(
    x: cute.Tensor,  # [seq_len, dim] bf16
    conv_w: cute.Tensor,  # [dim, 4] bf16 or fp32
    conv_bias: cute.Tensor,  # [dim] bf16 or fp32 (or dummy)
    conv_state: cute.Tensor,  # [lines, 3, dim] bf16 (transposed view)
    conv_state_indices: cute.Tensor,  # [B] int32
    inter_conv_window: cute.Tensor,  # [lines, steps, 3, dim] bf16 (or dummy)
    inter_state_indices: cute.Tensor,  # [B] int32 (or dummy)
    a: cute.Tensor,  # [seq_len, HV * 128] bf16
    b_gate: cute.Tensor,  # [seq_len, HV] bf16
    A_log: cute.Tensor,  # [HV] fp32
    dt_bias: cute.Tensor,  # [HV * 128] fp32
    ssm_states: cute.Tensor,  # [pool, HV, 128, 128] fp32
    cache_indices: cute.Tensor,  # [B] int32
    inter_states: cute.Tensor,  # [lines, steps, HV, 128, 128] fp32 (or dummy)
    replayssm_rawv: cute.Tensor,  # [slots, HV, ring_len, 128] bf16 (or dummy)
    replayssm_rawk: cute.Tensor,  # [slots, H, ring_len, 128] bf16 (or dummy)
    replayssm_g: cute.Tensor,  # [slots, HV, ring_len, 128] fp32 (or dummy)
    replayssm_beta: cute.Tensor,  # [slots, HV, ring_len] fp32 (or dummy)
    ring_indices: cute.Tensor,  # [B] int32 (or dummy)
    norm_gate: cute.Tensor,  # [seq_len, HV, 128] bf16 (or dummy)
    o_norm_w: cute.Tensor,  # [128] bf16 or fp32 (or dummy)
    o: cute.Tensor,  # [seq_len, HV, 128] bf16 (or dummy)
    out_q_u32: cute.Tensor,  # [seq_len, HV, 32] int32 view of fp8 (or dummy)
    out_scale: cute.Tensor,  # [seq_len, HV] fp32 (or dummy)
    num_q_heads: Int32,
    num_v_heads: Int32,
    max_cache_len: Int32,
    scale: Float32,
    lower_bound: Float32,
    softplus_beta: Float32,
    softplus_threshold: Float32,
    norm_eps: Float32,
    K_T: cutlass.Constexpr[int],
    K_WARPS: cutlass.Constexpr[int],
    CONV_W_IS_BF16: cutlass.Constexpr[bool],
    ONORM_W_IS_FP32: cutlass.Constexpr[bool],
    HAS_BIAS: cutlass.Constexpr[bool],
    SAVE_IW: cutlass.Constexpr[bool],
    USE_LOWER_BOUND: cutlass.Constexpr[bool],
    STATE_MODE: cutlass.Constexpr[int],  # 0=NONE, 1=SNAPSHOT, 2=RING
    OUTPUT_MODE: cutlass.Constexpr[
        int
    ],  # 0=RAW_BF16, 1=GATED_RMSNORM_BF16, 2=GATED_RMSNORM_FP8
    USE_PDL: cutlass.Constexpr[bool],
):
    """Fused SM90 KDA verify kernel in CuTe-DSL with vectorized PTX loads/stores."""
    K_CHUNK_V: cutlass.Constexpr[int] = K_WARPS * _ROWS_PER_WARP
    K_V_PASSES: cutlass.Constexpr[int] = _KDA_HEAD_DIM // K_CHUNK_V
    K_P1_GROUP_WARPS: cutlass.Constexpr[int] = K_WARPS // 4
    K_HEAD_ELEMS: cutlass.Constexpr[int] = _KDA_HEAD_DIM * _KDA_HEAD_DIM

    tidx, _, _ = cute.arch.thread_idx()
    warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    lane_id = tidx % 32
    k_base = lane_id * 4
    lane_grp = (lane_id // 4) % 8
    load_xor = lane_grp & 6
    swap_pair = (lane_id & 4) != 0

    blk_x, _, _ = cute.arch.block_idx()
    hv = blk_x % num_v_heads
    b = blk_x // num_v_heads
    heads_per_q = num_v_heads // num_q_heads
    q_head = hv // heads_per_q
    is_qk_owner = (hv % heads_per_q) == 0
    bos = b * K_T

    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_wait()

    # ---- Shared memory allocation ----
    smem = cutlass.utils.SmemAllocator()
    s_q = smem.allocate_tensor(
        Float32, cute.make_layout((K_T, _KDA_HEAD_DIM), stride=(_KDA_HEAD_DIM, 1)), 16
    )
    s_k = smem.allocate_tensor(
        Float32, cute.make_layout((K_T, _KDA_HEAD_DIM), stride=(_KDA_HEAD_DIM, 1)), 16
    )
    s_eg = smem.allocate_tensor(
        Float32, cute.make_layout((K_T, _KDA_HEAD_DIM), stride=(_KDA_HEAD_DIM, 1)), 16
    )
    s_v = smem.allocate_tensor(
        Float32, cute.make_layout((K_T, _KDA_HEAD_DIM), stride=(_KDA_HEAD_DIM, 1)), 16
    )
    s_beta = smem.allocate_tensor(Float32, cute.make_layout((K_T,), stride=(1,)), 16)
    if cutlass.const_expr(OUTPUT_MODE != 0):
        s_out = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((K_T, _KDA_HEAD_DIM), stride=(_KDA_HEAD_DIM, 1)),
            16,
        )
    else:
        s_out = s_v  # dead-branch placeholder

    cs_idx = conv_state_indices[b]
    if cs_idx < 0:
        # Padded CUDA-graph row: leave state / window / ring untouched and zero outputs.
        o_base_ptr = Int64(o.iterator.toint())
        for t in cutlass.range(warp_id, K_T, K_WARPS, unroll=1):
            tok = Int64(bos + t)
            if cutlass.const_expr(OUTPUT_MODE == 2):
                out_q_u32[tok, hv, lane_id] = Int32(0)
                if lane_id == 0:
                    out_scale[tok, hv] = Float32(_SCALE_EPS * _FP8_MAX_INV)
            else:
                o_off_bytes = (
                    (tok * Int64(num_v_heads) + Int64(hv)) * Int64(_KDA_HEAD_DIM)
                    + Int64(k_base)
                ) * Int64(2)
                _st_u64(o_base_ptr + o_off_bytes, Int64(0))
    else:
        h0_idx = cache_indices[b]
        inter_idx = Int32(-1)
        if cutlass.const_expr(SAVE_IW or STATE_MODE == 1):
            inter_idx = inter_state_indices[b]
        ring_slot = Int32(-1)
        if cutlass.const_expr(STATE_MODE == 2):
            ring_slot = ring_indices[b]

        # ---- Phase 1: 4-job warp split (Q, K, V conv + gate/beta) ----
        job = warp_id // K_P1_GROUP_WARPS
        sub_w = warp_id % K_P1_GROUP_WARPS
        t_begin = (sub_w * K_T) // K_P1_GROUP_WARPS
        t_end = ((sub_w + 1) * K_T) // K_P1_GROUP_WARPS

        r_f4_tmp = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)

        if t_begin < t_end:
            if job < 3:
                ch = k_base
                if job == 0:
                    ch = q_head * _KDA_HEAD_DIM + k_base
                elif job == 1:
                    ch = (num_q_heads + q_head) * _KDA_HEAD_DIM + k_base
                else:
                    ch = (2 * num_q_heads + hv) * _KDA_HEAD_DIM + k_base

                # Vectorized 4-tap conv weight loads (4x LDG.64 for bf16 or 4x LDG.128 for fp32).
                w_base_ptr = Int64(conv_w.iterator.toint())
                w_stride_elems = Int64(conv_w.stride[0])
                if cutlass.const_expr(CONV_W_IS_BF16):
                    w_stride_b = w_stride_elems * Int64(2)
                    w00, w01, w02, w03 = _u64_bf16x4_to_f4(
                        _ld_u64(w_base_ptr + Int64(ch + 0) * w_stride_b)
                    )
                    w10, w11, w12, w13 = _u64_bf16x4_to_f4(
                        _ld_u64(w_base_ptr + Int64(ch + 1) * w_stride_b)
                    )
                    w20, w21, w22, w23 = _u64_bf16x4_to_f4(
                        _ld_u64(w_base_ptr + Int64(ch + 2) * w_stride_b)
                    )
                    w30, w31, w32, w33 = _u64_bf16x4_to_f4(
                        _ld_u64(w_base_ptr + Int64(ch + 3) * w_stride_b)
                    )
                else:
                    w_stride_b = w_stride_elems * Int64(4)
                    w00, w01, w02, w03 = _ld_f4(w_base_ptr + Int64(ch + 0) * w_stride_b)
                    w10, w11, w12, w13 = _ld_f4(w_base_ptr + Int64(ch + 1) * w_stride_b)
                    w20, w21, w22, w23 = _ld_f4(w_base_ptr + Int64(ch + 2) * w_stride_b)
                    w30, w31, w32, w33 = _ld_f4(w_base_ptr + Int64(ch + 3) * w_stride_b)

                b0 = Float32(0.0)
                b1 = Float32(0.0)
                b2 = Float32(0.0)
                b3 = Float32(0.0)
                if cutlass.const_expr(HAS_BIAS):
                    cb_ptr = Int64(conv_bias.iterator.toint())
                    if cutlass.const_expr(CONV_W_IS_BF16):
                        b0, b1, b2, b3 = _u64_bf16x4_to_f4(
                            _ld_u64(cb_ptr + Int64(ch) * Int64(2))
                        )
                    else:
                        b0, b1, b2, b3 = _ld_f4(cb_ptr + Int64(ch) * Int64(4))

                x_base_ptr = Int64(x.iterator.toint()) + Int64(ch) * Int64(2)
                x_stride_b = Int64(x.stride[0]) * Int64(2)
                cs_base_ptr = Int64(conv_state.iterator.toint()) + (
                    Int64(cs_idx) * Int64(conv_state.stride[0]) + Int64(ch)
                ) * Int64(2)
                cs_win_stride_b = Int64(conv_state.stride[1]) * Int64(2)

                # Load initial 3-step conv window via 64-bit LDG.E.64.
                p0 = t_begin - 3
                rs0 = (
                    _ld_u64(cs_base_ptr + Int64(3 + p0) * cs_win_stride_b)
                    if p0 < 0
                    else _ld_u64(x_base_ptr + Int64(bos + p0) * x_stride_b)
                )
                p1 = t_begin - 2
                rs1 = (
                    _ld_u64(cs_base_ptr + Int64(3 + p1) * cs_win_stride_b)
                    if p1 < 0
                    else _ld_u64(x_base_ptr + Int64(bos + p1) * x_stride_b)
                )
                p2 = t_begin - 1
                rs2 = (
                    _ld_u64(cs_base_ptr + Int64(3 + p2) * cs_win_stride_b)
                    if p2 < 0
                    else _ld_u64(x_base_ptr + Int64(bos + p2) * x_stride_b)
                )

                fs0_0, fs0_1, fs0_2, fs0_3 = _u64_bf16x4_to_f4(rs0)
                fs1_0, fs1_1, fs1_2, fs1_3 = _u64_bf16x4_to_f4(rs1)
                fs2_0, fs2_1, fs2_2, fs2_3 = _u64_bf16x4_to_f4(rs2)

                write_iw = False
                iw_slot_ptr = Int64(0)
                iw_step_b = Int64(0)
                iw_win_b = Int64(0)
                if cutlass.const_expr(SAVE_IW):
                    write_iw = (inter_idx >= 0) and ((job == 2) or is_qk_owner)
                    iw_slot_ptr = Int64(inter_conv_window.iterator.toint()) + (
                        Int64(inter_idx) * Int64(inter_conv_window.stride[0])
                        + Int64(ch)
                    ) * Int64(2)
                    iw_step_b = Int64(inter_conv_window.stride[1]) * Int64(2)
                    iw_win_b = Int64(inter_conv_window.stride[2]) * Int64(2)

                rk_base_ptr = Int64(0)
                rv_base_ptr = Int64(0)
                if cutlass.const_expr(STATE_MODE == 2):
                    rk_base_ptr = Int64(replayssm_rawk.iterator.toint()) + (
                        Int64(ring_slot) * Int64(replayssm_rawk.stride[0])
                        + Int64(q_head) * Int64(max_cache_len) * Int64(_KDA_HEAD_DIM)
                        + Int64(k_base)
                    ) * Int64(2)
                    rv_base_ptr = Int64(replayssm_rawv.iterator.toint()) + (
                        Int64(ring_slot) * Int64(replayssm_rawv.stride[0])
                        + Int64(hv) * Int64(max_cache_len) * Int64(_KDA_HEAD_DIM)
                        + Int64(k_base)
                    ) * Int64(2)

                for t in cutlass.range(t_begin, t_end, unroll=1):
                    rxt = _ld_u64(x_base_ptr + Int64(bos + t) * x_stride_b)
                    fxt_0, fxt_1, fxt_2, fxt_3 = _u64_bf16x4_to_f4(rxt)

                    y0 = _conv_silu_bf16_rt(
                        b0,
                        fs0_0,
                        fs1_0,
                        fs2_0,
                        fxt_0,
                        w00,
                        w01,
                        w02,
                        w03,
                        CONV_W_IS_BF16,
                    )
                    y1 = _conv_silu_bf16_rt(
                        b1,
                        fs0_1,
                        fs1_1,
                        fs2_1,
                        fxt_1,
                        w10,
                        w11,
                        w12,
                        w13,
                        CONV_W_IS_BF16,
                    )
                    y2 = _conv_silu_bf16_rt(
                        b2,
                        fs0_2,
                        fs1_2,
                        fs2_2,
                        fxt_2,
                        w20,
                        w21,
                        w22,
                        w23,
                        CONV_W_IS_BF16,
                    )
                    y3 = _conv_silu_bf16_rt(
                        b3,
                        fs0_3,
                        fs1_3,
                        fs2_3,
                        fxt_3,
                        w30,
                        w31,
                        w32,
                        w33,
                        CONV_W_IS_BF16,
                    )

                    rs0, rs1, rs2 = rs1, rs2, rxt
                    fs0_0, fs0_1, fs0_2, fs0_3 = fs1_0, fs1_1, fs1_2, fs1_3
                    fs1_0, fs1_1, fs1_2, fs1_3 = fs2_0, fs2_1, fs2_2, fs2_3
                    fs2_0, fs2_1, fs2_2, fs2_3 = fxt_0, fxt_1, fxt_2, fxt_3

                    if cutlass.const_expr(SAVE_IW):
                        if write_iw:
                            iw_t_ptr = iw_slot_ptr + Int64(t) * iw_step_b
                            _st_cs_u64(iw_t_ptr, rs0)
                            _st_cs_u64(iw_t_ptr + iw_win_b, rs1)
                            _st_cs_u64(iw_t_ptr + Int64(2) * iw_win_b, rs2)

                    if job == 0:
                        q_ss = _warp_sum_32(_local_dot4(y0, y1, y2, y3, y0, y1, y2, y3))
                        q_rsqrt = _div_full(
                            Float32(1.0), _sqrt_approx_ftz(q_ss + Float32(1.0e-6))
                        )
                        r_f4_tmp[0] = (y0 * q_rsqrt) * scale
                        r_f4_tmp[1] = (y1 * q_rsqrt) * scale
                        r_f4_tmp[2] = (y2 * q_rsqrt) * scale
                        r_f4_tmp[3] = (y3 * q_rsqrt) * scale
                        cute.autovec_copy(
                            r_f4_tmp, cute.local_tile(s_q[(t, None)], (4,), (lane_id,))
                        )
                    elif job == 1:
                        if cutlass.const_expr(STATE_MODE == 2):
                            if is_qk_owner and ring_slot >= 0 and t < max_cache_len:
                                _st_cs_u64(
                                    rk_base_ptr + Int64(t) * Int64(_KDA_HEAD_DIM * 2),
                                    _f4_to_bf16x4_u64(y0, y1, y2, y3),
                                )
                        k_ss = _warp_sum_32(_local_dot4(y0, y1, y2, y3, y0, y1, y2, y3))
                        k_rsqrt = _div_full(
                            Float32(1.0), _sqrt_approx_ftz(k_ss + Float32(1.0e-6))
                        )
                        r_f4_tmp[0] = y0 * k_rsqrt
                        r_f4_tmp[1] = y1 * k_rsqrt
                        r_f4_tmp[2] = y2 * k_rsqrt
                        r_f4_tmp[3] = y3 * k_rsqrt
                        cute.autovec_copy(
                            r_f4_tmp, cute.local_tile(s_k[(t, None)], (4,), (lane_id,))
                        )
                    else:
                        r_f4_tmp[0] = y0
                        r_f4_tmp[1] = y1
                        r_f4_tmp[2] = y2
                        r_f4_tmp[3] = y3
                        cute.autovec_copy(
                            r_f4_tmp, cute.local_tile(s_v[(t, None)], (4,), (lane_id,))
                        )
                        if cutlass.const_expr(STATE_MODE == 2):
                            if ring_slot >= 0 and t < max_cache_len:
                                _st_cs_u64(
                                    rv_base_ptr + Int64(t) * Int64(_KDA_HEAD_DIM * 2),
                                    _f4_to_bf16x4_u64(y0, y1, y2, y3),
                                )
            else:
                exp_a = _exp_triton(Float32(A_log[hv]))
                dt_ptr = Int64(dt_bias.iterator.toint()) + (
                    Int64(hv) * Int64(_KDA_HEAD_DIM) + Int64(k_base)
                ) * Int64(4)
                dt0, dt1, dt2, dt3 = _ld_f4(dt_ptr)
                a_base_ptr = Int64(a.iterator.toint()) + (
                    Int64(hv) * Int64(_KDA_HEAD_DIM) + Int64(k_base)
                ) * Int64(2)
                a_stride_b = Int64(a.stride[0]) * Int64(2)

                rg_base_ptr = Int64(0)
                rb_base_ptr = Int64(0)
                if cutlass.const_expr(STATE_MODE == 2):
                    rg_base_ptr = Int64(replayssm_g.iterator.toint()) + (
                        Int64(ring_slot) * Int64(replayssm_g.stride[0])
                        + Int64(hv) * Int64(max_cache_len) * Int64(_KDA_HEAD_DIM)
                        + Int64(k_base)
                    ) * Int64(4)
                    rb_base_ptr = Int64(replayssm_beta.iterator.toint()) + (
                        Int64(ring_slot) * Int64(replayssm_beta.stride[0])
                        + Int64(hv) * Int64(max_cache_len)
                    ) * Int64(4)

                for t in cutlass.range(t_begin, t_end, unroll=1):
                    tok = Int64(bos + t)
                    a0, a1, a2, a3 = _u64_bf16x4_to_f4(
                        _ld_u64(a_base_ptr + tok * a_stride_b)
                    )
                    bv_s = Float32(b_gate[tok, hv])
                    g0 = _kda_gate_scalar(
                        a0,
                        dt0,
                        exp_a,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        USE_LOWER_BOUND,
                    )
                    g1 = _kda_gate_scalar(
                        a1,
                        dt1,
                        exp_a,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        USE_LOWER_BOUND,
                    )
                    g2 = _kda_gate_scalar(
                        a2,
                        dt2,
                        exp_a,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        USE_LOWER_BOUND,
                    )
                    g3 = _kda_gate_scalar(
                        a3,
                        dt3,
                        exp_a,
                        lower_bound,
                        softplus_beta,
                        softplus_threshold,
                        USE_LOWER_BOUND,
                    )
                    r_f4_tmp[0] = _exp_triton(g0)
                    r_f4_tmp[1] = _exp_triton(g1)
                    r_f4_tmp[2] = _exp_triton(g2)
                    r_f4_tmp[3] = _exp_triton(g3)
                    cute.autovec_copy(
                        r_f4_tmp, cute.local_tile(s_eg[(t, None)], (4,), (lane_id,))
                    )
                    beta_val = _sigmoid_triton(bv_s)
                    if lane_id == 0:
                        s_beta[t] = beta_val
                    if cutlass.const_expr(STATE_MODE == 2):
                        if ring_slot >= 0 and t < max_cache_len:
                            _st_cs_f4(
                                rg_base_ptr + Int64(t) * Int64(_KDA_HEAD_DIM * 4),
                                g0,
                                g1,
                                g2,
                                g3,
                            )
                            if lane_id == 0:
                                _st_cs_f1(rb_base_ptr + Int64(t) * Int64(4), beta_val)

        # ---- Overlap pass-0 SSM state loads (LDG.E.128.CG) ahead of CTA barrier ----
        st = cute.make_rmem_tensor(
            cute.make_layout((_ROWS_PER_WARP, 4), stride=(4, 1)), Float32
        )
        r_q4 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        r_k4 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        r_eg4 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        dk = cute.make_rmem_tensor(
            cute.make_layout((_ROWS_PER_WARP,), stride=(1,)), Float32
        )
        dv_v = cute.make_rmem_tensor(
            cute.make_layout((_ROWS_PER_WARP,), stride=(1,)), Float32
        )
        dq = cute.make_rmem_tensor(
            cute.make_layout((_ROWS_PER_WARP,), stride=(1,)), Float32
        )

        init_head_ptr = Int64(ssm_states.iterator.toint()) + (
            Int64(h0_idx) * Int64(ssm_states.stride[0])
            + Int64(hv) * Int64(K_HEAD_ELEMS)
            + Int64(k_base)
        ) * Int64(4)
        v0_warp_base = warp_id * _ROWS_PER_WARP
        if h0_idx >= 0:
            for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                row_off = Int64(v0_warp_base + (r ^ load_xor)) * Int64(
                    _KDA_HEAD_DIM * 4
                )
                st[r, 0], st[r, 1], st[r, 2], st[r, 3] = _ld_cg_f4(
                    init_head_ptr + row_off
                )
        else:
            for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                for c in cutlass.range_constexpr(4):
                    st[r, c] = Float32(0.0)

        cute.arch.barrier()

        # ---- Phase 2: serial T-step rank-1 delta-rule recurrence ----
        snap_row_ptr = Int64(0)
        snap_step_b = Int64(0)
        if cutlass.const_expr(STATE_MODE == 1):
            snap_row_ptr = Int64(inter_states.iterator.toint()) + (
                Int64(inter_idx) * Int64(inter_states.stride[0])
                + Int64(hv) * Int64(K_HEAD_ELEMS)
                + Int64(k_base)
            ) * Int64(4)
            snap_step_b = Int64(inter_states.stride[1]) * Int64(4)

        for vp in cutlass.range(K_V_PASSES, unroll=1):
            v_warp_base = vp * K_CHUNK_V + warp_id * _ROWS_PER_WARP
            if vp == 0:
                if h0_idx >= 0:
                    for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                        for c in cutlass.range_constexpr(4):
                            st[r, c] = st[r, c] + Float32(0.0)
            else:
                if h0_idx >= 0:
                    for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                        row_off_p = Int64(v_warp_base + (r ^ load_xor)) * Int64(
                            _KDA_HEAD_DIM * 4
                        )
                        s0, s1, s2, s3 = _ld_cg_f4(init_head_ptr + row_off_p)
                        st[r, 0] = s0 + Float32(0.0)
                        st[r, 1] = s1 + Float32(0.0)
                        st[r, 2] = s2 + Float32(0.0)
                        st[r, 3] = s3 + Float32(0.0)
                else:
                    for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                        for c in cutlass.range_constexpr(4):
                            st[r, c] = Float32(0.0)

            # Complete 3-bit row permutation r -> r ^ lane_grp in registers.
            if swap_pair:
                for r in cutlass.range_constexpr(0, _ROWS_PER_WARP, 2):
                    for c in cutlass.range_constexpr(4):
                        tmp_s = st[r, c]
                        st[r, c] = st[r + 1, c]
                        st[r + 1, c] = tmp_s

            for t in cutlass.range(K_T, unroll=1):
                cute.autovec_copy(
                    cute.local_tile(s_q[(t, None)], (4,), (lane_id,)), r_q4
                )
                cute.autovec_copy(
                    cute.local_tile(s_k[(t, None)], (4,), (lane_id,)), r_k4
                )
                cute.autovec_copy(
                    cute.local_tile(s_eg[(t, None)], (4,), (lane_id,)), r_eg4
                )
                beta_t = s_beta[t]

                q0, q1, q2, q3 = r_q4[0], r_q4[1], r_q4[2], r_q4[3]
                k0, k1, k2, k3 = r_k4[0], r_k4[1], r_k4[2], r_k4[3]
                e0, e1, e2, e3 = r_eg4[0], r_eg4[1], r_eg4[2], r_eg4[3]

                for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                    st[r, 0] = st[r, 0] * e0
                    st[r, 1] = st[r, 1] * e1
                    st[r, 2] = st[r, 2] * e2
                    st[r, 3] = st[r, 3] * e3
                    dk[r] = _local_dot4(
                        st[r, 0], st[r, 1], st[r, 2], st[r, 3], k0, k1, k2, k3
                    )

                my_dot_k = _reduce_permuted_rows8(dk)
                my_dv = (s_v[t, v_warp_base + lane_grp] - my_dot_k) * beta_t

                dv_v[0] = my_dv
                for r in cutlass.range_constexpr(1, _ROWS_PER_WARP):
                    dv_v[r] = cute.arch.shuffle_sync_bfly(
                        my_dv, offset=r * 4, mask=-1, mask_and_clamp=31
                    )

                for r in cutlass.range_constexpr(_ROWS_PER_WARP):
                    dvr = dv_v[r]
                    st[r, 0] = k0 * dvr + st[r, 0]
                    st[r, 1] = k1 * dvr + st[r, 1]
                    st[r, 2] = k2 * dvr + st[r, 2]
                    st[r, 3] = k3 * dvr + st[r, 3]
                    dq[r] = _local_dot4(
                        st[r, 0], st[r, 1], st[r, 2], st[r, 3], q0, q1, q2, q3
                    )

                my_dot_q = _reduce_permuted_rows8(dq)
                if (lane_id & 3) == 0:
                    out_val = BFloat16(my_dot_q)
                    if cutlass.const_expr(OUTPUT_MODE == 0):
                        o[Int64(bos + t), hv, v_warp_base + lane_grp] = out_val
                    else:
                        s_out[t, v_warp_base + lane_grp] = out_val

                if cutlass.const_expr(STATE_MODE == 1):
                    if inter_idx >= 0:
                        snap_t_ptr = snap_row_ptr + Int64(t) * snap_step_b
                        for r in cutlass.range_constexpr(0, _ROWS_PER_WARP, 2):
                            off0 = Int64(v_warp_base + (r ^ load_xor)) * Int64(
                                _KDA_HEAD_DIM * 4
                            )
                            off1 = Int64(v_warp_base + ((r + 1) ^ load_xor)) * Int64(
                                _KDA_HEAD_DIM * 4
                            )
                            if swap_pair:
                                _st_cs_f4(
                                    snap_t_ptr + off0,
                                    st[r + 1, 0],
                                    st[r + 1, 1],
                                    st[r + 1, 2],
                                    st[r + 1, 3],
                                )
                                _st_cs_f4(
                                    snap_t_ptr + off1,
                                    st[r, 0],
                                    st[r, 1],
                                    st[r, 2],
                                    st[r, 3],
                                )
                            else:
                                _st_cs_f4(
                                    snap_t_ptr + off0,
                                    st[r, 0],
                                    st[r, 1],
                                    st[r, 2],
                                    st[r, 3],
                                )
                                _st_cs_f4(
                                    snap_t_ptr + off1,
                                    st[r + 1, 0],
                                    st[r + 1, 1],
                                    st[r + 1, 2],
                                    st[r + 1, 3],
                                )

        # ---- Phase 3: optional warp-per-token gated RMSNorm (+ block-128 FP8 quant) ----
        if cutlass.const_expr(OUTPUT_MODE != 0):
            cute.arch.barrier()
            if warp_id < K_T:
                t = warp_id
                tok = Int64(bos + t)
                r_out_bf4 = cute.make_rmem_tensor(
                    cute.make_layout((4,), stride=(1,)), BFloat16
                )
                cute.autovec_copy(
                    cute.local_tile(s_out[(t, None)], (4,), (lane_id,)), r_out_bf4
                )
                x0 = Float32(r_out_bf4[0])
                x1 = Float32(r_out_bf4[1])
                x2 = Float32(r_out_bf4[2])
                x3 = Float32(r_out_bf4[3])

                gate_ptr = Int64(norm_gate.iterator.toint()) + (
                    tok * Int64(norm_gate.stride[0])
                    + Int64(hv) * Int64(norm_gate.stride[1])
                    + Int64(k_base)
                ) * Int64(2)
                g0, g1, g2, g3 = _u64_bf16x4_to_f4(_ld_u64(gate_ptr))

                ow_ptr = Int64(o_norm_w.iterator.toint())
                if cutlass.const_expr(ONORM_W_IS_FP32):
                    wv0, wv1, wv2, wv3 = _ld_f4(ow_ptr + Int64(k_base) * Int64(4))
                else:
                    wv0, wv1, wv2, wv3 = _u64_bf16x4_to_f4(
                        _ld_u64(ow_ptr + Int64(k_base) * Int64(2))
                    )

                ss = _local_dot4(x0, x1, x2, x3, x0, x1, x2, x3)
                ss = ss + cute.arch.shuffle_sync_bfly(
                    ss, offset=1, mask=-1, mask_and_clamp=31
                )
                ss = ss + cute.arch.shuffle_sync_bfly(
                    ss, offset=16, mask=-1, mask_and_clamp=31
                )
                ss = ss + cute.arch.shuffle_sync_bfly(
                    ss, offset=8, mask=-1, mask_and_clamp=31
                )
                ss = ss + cute.arch.shuffle_sync_bfly(
                    ss, offset=4, mask=-1, mask_and_clamp=31
                )
                ss = ss + cute.arch.shuffle_sync_bfly(
                    ss, offset=2, mask=-1, mask_and_clamp=31
                )

                var_eps = ss * Float32(1.0 / float(_KDA_HEAD_DIM)) + norm_eps
                rstd = _div_full(Float32(1.0), _sqrt_approx_ftz(var_eps))

                y0 = ((x0 * rstd) * wv0) * _sigmoid_triton(g0)
                y1 = ((x1 * rstd) * wv1) * _sigmoid_triton(g1)
                y2 = ((x2 * rstd) * wv2) * _sigmoid_triton(g2)
                y3 = ((x3 * rstd) * wv3) * _sigmoid_triton(g3)

                if cutlass.const_expr(OUTPUT_MODE == 1):
                    o_ptr = Int64(o.iterator.toint()) + (
                        (tok * Int64(num_v_heads) + Int64(hv)) * Int64(_KDA_HEAD_DIM)
                        + Int64(k_base)
                    ) * Int64(2)
                    _st_u64(o_ptr, _f4_to_bf16x4_u64(y0, y1, y2, y3))
                else:
                    y0 = _bf16_rt(y0)
                    y1 = _bf16_rt(y1)
                    y2 = _bf16_rt(y2)
                    y3 = _bf16_rt(y3)

                    amax = Float32(_SCALE_EPS)
                    amax = cutlass.max(amax, cute.math.absf(y0))
                    amax = cutlass.max(amax, cute.math.absf(y1))
                    amax = cutlass.max(amax, cute.math.absf(y2))
                    amax = cutlass.max(amax, cute.math.absf(y3))
                    amax = cutlass.max(
                        amax,
                        cute.arch.shuffle_sync_bfly(
                            amax, offset=16, mask=-1, mask_and_clamp=31
                        ),
                    )
                    amax = cutlass.max(
                        amax,
                        cute.arch.shuffle_sync_bfly(
                            amax, offset=8, mask=-1, mask_and_clamp=31
                        ),
                    )
                    amax = cutlass.max(
                        amax,
                        cute.arch.shuffle_sync_bfly(
                            amax, offset=4, mask=-1, mask_and_clamp=31
                        ),
                    )
                    amax = cutlass.max(
                        amax,
                        cute.arch.shuffle_sync_bfly(
                            amax, offset=2, mask=-1, mask_and_clamp=31
                        ),
                    )
                    amax = cutlass.max(
                        amax,
                        cute.arch.shuffle_sync_bfly(
                            amax, offset=1, mask=-1, mask_and_clamp=31
                        ),
                    )

                    fp8_scale = amax * Float32(_FP8_MAX_INV)
                    inv = _div_full(Float32(_FP8_MAX), amax)
                    out_q_u32[tok, hv, lane_id] = _cvt_rn_satfinite_e4m3x2_pack4(
                        y0 * inv, y1 * inv, y2 * inv, y3 * inv
                    )
                    if lane_id == 0:
                        out_scale[tok, hv] = fp8_scale

    if cutlass.const_expr(USE_PDL):
        cute.arch.griddepcontrol_launch_dependents()


@cute.jit
def _launch_kda_verify_sm90_cutedsl(
    x: cute.Tensor,
    conv_w: cute.Tensor,
    conv_bias: cute.Tensor,
    conv_state: cute.Tensor,
    conv_state_indices: cute.Tensor,
    inter_conv_window: cute.Tensor,
    inter_state_indices: cute.Tensor,
    a: cute.Tensor,
    b_gate: cute.Tensor,
    A_log: cute.Tensor,
    dt_bias: cute.Tensor,
    ssm_states: cute.Tensor,
    cache_indices: cute.Tensor,
    inter_states: cute.Tensor,
    replayssm_rawv: cute.Tensor,
    replayssm_rawk: cute.Tensor,
    replayssm_g: cute.Tensor,
    replayssm_beta: cute.Tensor,
    ring_indices: cute.Tensor,
    norm_gate: cute.Tensor,
    o_norm_w: cute.Tensor,
    o: cute.Tensor,
    out_q_u32: cute.Tensor,
    out_scale: cute.Tensor,
    num_q_heads: Int32,
    num_v_heads: Int32,
    batch_size: Int32,
    max_cache_len: Int32,
    scale: Float32,
    lower_bound: Float32,
    softplus_beta: Float32,
    softplus_threshold: Float32,
    norm_eps: Float32,
    K_T: cutlass.Constexpr[int],
    K_WARPS: cutlass.Constexpr[int],
    CONV_W_IS_BF16: cutlass.Constexpr[bool],
    ONORM_W_IS_FP32: cutlass.Constexpr[bool],
    HAS_BIAS: cutlass.Constexpr[bool],
    SAVE_IW: cutlass.Constexpr[bool],
    USE_LOWER_BOUND: cutlass.Constexpr[bool],
    STATE_MODE: cutlass.Constexpr[int],
    OUTPUT_MODE: cutlass.Constexpr[int],
    USE_PDL: cutlass.Constexpr[bool],
    stream: cuda.CUstream,
):
    smem_bytes = (
        (4 * K_T * _KDA_HEAD_DIM + K_T) * 4
        + (K_T * _KDA_HEAD_DIM * 2 if cutlass.const_expr(OUTPUT_MODE != 0) else 0)
        + 256
    )
    kda_verify_sm90_cutedsl_kernel(
        x,
        conv_w,
        conv_bias,
        conv_state,
        conv_state_indices,
        inter_conv_window,
        inter_state_indices,
        a,
        b_gate,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        inter_states,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ring_indices,
        norm_gate,
        o_norm_w,
        o,
        out_q_u32,
        out_scale,
        num_q_heads,
        num_v_heads,
        max_cache_len,
        scale,
        lower_bound,
        softplus_beta,
        softplus_threshold,
        norm_eps,
        K_T,
        K_WARPS,
        CONV_W_IS_BF16,
        ONORM_W_IS_FP32,
        HAS_BIAS,
        SAVE_IW,
        USE_LOWER_BOUND,
        STATE_MODE,
        OUTPUT_MODE,
        USE_PDL,
    ).launch(
        grid=(batch_size * num_v_heads, 1, 1),
        block=[K_WARPS * 32, 1, 1],
        smem=smem_bytes,
        stream=stream,
        use_pdl=USE_PDL,
        min_blocks_per_mp=(
            (3 if cutlass.const_expr(STATE_MODE != 1) else 2)
            if cutlass.const_expr(K_WARPS == 8)
            else 1
        ),
    )


def _dyn_tensor(
    t: torch.Tensor, *, leading_dim: Optional[int] = None, assumed_align: int = 16
):
    ct = from_dlpack(t, assumed_align=assumed_align, enable_tvm_ffi=True)
    if leading_dim is None:
        return ct.mark_layout_dynamic()
    return ct.mark_layout_dynamic(leading_dim=leading_dim)


@lru_cache(maxsize=8)
def _dummy_tensors(device: torch.device) -> Dict[str, torch.Tensor]:
    """Tiny per-device placeholder tensors for compile-time-dead optional args."""
    return {
        "bf16_1d": torch.empty(128, dtype=torch.bfloat16, device=device),
        "fp32_1d": torch.empty(128, dtype=torch.float32, device=device),
        "bf16_3d": torch.empty(1, 1, 128, dtype=torch.bfloat16, device=device),
        "bf16_4d_iw": torch.empty(1, 1, 3, 128, dtype=torch.bfloat16, device=device),
        "bf16_4d_ring": torch.empty(1, 1, 1, 128, dtype=torch.bfloat16, device=device),
        "fp32_4d_ring": torch.empty(1, 1, 1, 128, dtype=torch.float32, device=device),
        "fp32_3d_ring": torch.empty(1, 1, 1, dtype=torch.float32, device=device),
        "fp32_5d_snap": torch.empty(
            1, 1, 1, 128, 128, dtype=torch.float32, device=device
        ),
        "i32_1d": torch.zeros(1, dtype=torch.int32, device=device),
        "i32_3d_q": torch.empty(1, 1, 32, dtype=torch.int32, device=device),
        "fp32_2d_s": torch.empty(1, 1, dtype=torch.float32, device=device),
    }


def _state_mode_int(state_mode: KdaVerifyStateMode) -> int:
    if state_mode == KdaVerifyStateMode.NONE:
        return 0
    if state_mode == KdaVerifyStateMode.SNAPSHOT:
        return 1
    return 2


def _output_mode_int(output_mode: KdaVerifyOutputMode) -> int:
    if output_mode == KdaVerifyOutputMode.RAW_BF16:
        return 0
    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_BF16:
        return 1
    return 2


def kda_verify_sm90_cutedsl(
    mixed_qkv: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: Optional[torch.Tensor],
    conv_state: torch.Tensor,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    intermediate_states_buffer: Optional[torch.Tensor],
    scale: float,
    T: int,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    lower_bound: Optional[float] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_qk_l2norm_in_kernel: bool = True,
    cache_ring: bool = False,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    ring_indices: Optional[torch.Tensor] = None,
    norm_gate: Optional[torch.Tensor] = None,
    o_norm_weight: Optional[torch.Tensor] = None,
    o_norm_eps: float = 1e-5,
    output_mode: KdaVerifyOutputMode = KdaVerifyOutputMode.RAW_BF16,
    scale_column_major_tma_aligned: bool = False,
    num_warps: Optional[int] = None,
) -> Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run the CuTe-DSL SM90 KDA chain-verify kernel (same contract as kda_verify_sm90)."""
    assert use_qk_l2norm_in_kernel
    assert head_k_dim == _KDA_HEAD_DIM and head_v_dim == _KDA_HEAD_DIM
    assert 2 <= T <= 8
    seq_len = mixed_qkv.shape[0]
    batch_size = seq_len // T
    assert batch_size * T == seq_len

    if cache_ring:
        if intermediate_states_buffer is not None:
            raise ValueError(
                "kda_verify_sm90_cutedsl: cache_ring=True cannot be combined with "
                "intermediate_states_buffer"
            )
        if replayssm_rawv is None or replayssm_rawv.shape[-2] < T:
            raise ValueError(
                f"kda_verify_sm90_cutedsl: ReplaySSM ring length must be >= T={T}"
            )
        state_mode = KdaVerifyStateMode.RING
    elif intermediate_states_buffer is not None:
        state_mode = KdaVerifyStateMode.SNAPSHOT
    else:
        state_mode = KdaVerifyStateMode.NONE

    warps = (
        num_warps
        if num_warps is not None
        else _select_num_warps(batch_size, num_v_heads, mixed_qkv.device)
    )
    dev = mixed_qkv.device
    dummies = _dummy_tensors(dev)

    cs_3d = conv_state.transpose(-1, -2)  # [lines, 3, dim]
    save_iw = intermediate_conv_window is not None
    iw_4d = (
        intermediate_conv_window.transpose(-1, -2) if save_iw else dummies["bf16_4d_iw"]
    )
    inter_idx_arg = (
        intermediate_state_indices
        if intermediate_state_indices is not None
        else dummies["i32_1d"]
    )
    a2 = a.reshape(seq_len, num_v_heads * _KDA_HEAD_DIM)
    b2 = b.reshape(seq_len, num_v_heads)
    a_log_1d = A_log.reshape(num_v_heads)
    dt_bias_1d = dt_bias.reshape(num_v_heads * _KDA_HEAD_DIM)

    conv_w_is_bf16 = conv_weight.dtype == torch.bfloat16
    has_bias = conv_bias is not None
    bias_arg = (
        conv_bias
        if has_bias
        else (dummies["bf16_1d"] if conv_w_is_bf16 else dummies["fp32_1d"])
    )

    inter_states_arg = (
        intermediate_states_buffer
        if state_mode == KdaVerifyStateMode.SNAPSHOT
        else dummies["fp32_5d_snap"]
    )
    if state_mode == KdaVerifyStateMode.RING:
        assert (
            replayssm_rawv is not None
            and replayssm_rawk is not None
            and replayssm_g is not None
            and replayssm_beta is not None
        )
        rawv_arg = replayssm_rawv
        rawk_arg = replayssm_rawk
        rg_arg = replayssm_g
        rb_arg = replayssm_beta
        ring_idx_arg = ring_indices if ring_indices is not None else cache_indices
        max_cache_len = int(replayssm_rawv.shape[-2])
    else:
        rawv_arg = dummies["bf16_4d_ring"]
        rawk_arg = dummies["bf16_4d_ring"]
        rg_arg = dummies["fp32_4d_ring"]
        rb_arg = dummies["fp32_3d_ring"]
        ring_idx_arg = dummies["i32_1d"]
        max_cache_len = 0

    if output_mode != KdaVerifyOutputMode.RAW_BF16:
        assert norm_gate is not None and o_norm_weight is not None
        gate_3d = (
            norm_gate.view(seq_len, num_v_heads, _KDA_HEAD_DIM)
            if norm_gate.ndim == 2
            else norm_gate
        )
        onorm_w_arg = o_norm_weight
        onorm_w_is_fp32 = o_norm_weight.dtype == torch.float32
    else:
        gate_3d = dummies["bf16_3d"]
        onorm_w_arg = dummies["bf16_1d"]
        onorm_w_is_fp32 = False

    o: Optional[torch.Tensor] = None
    out_q: Optional[torch.Tensor] = None
    out_scale: Optional[torch.Tensor] = None
    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8:
        out_q = torch.empty(
            (seq_len, num_v_heads * _KDA_HEAD_DIM),
            dtype=torch.float8_e4m3fn,
            device=dev,
        )
        if scale_column_major_tma_aligned:
            aligned_m = (seq_len + 3) // 4 * 4
            out_scale = torch.empty(
                (num_v_heads, aligned_m), dtype=torch.float32, device=dev
            ).transpose(-1, -2)[:seq_len, :]
        else:
            out_scale = torch.empty(
                (seq_len, num_v_heads), dtype=torch.float32, device=dev
            )
        o_arg = dummies["bf16_3d"]
        out_q_u32_arg = out_q.view(torch.int32).view(seq_len, num_v_heads, 32)
        out_scale_arg = out_scale
    else:
        o = torch.empty(
            (seq_len, num_v_heads, _KDA_HEAD_DIM), dtype=torch.bfloat16, device=dev
        )
        o_arg = o
        out_q_u32_arg = dummies["i32_3d_q"]
        out_scale_arg = dummies["fp32_2d_s"]

    use_pdl = is_arch_support_pdl()
    use_lb = lower_bound is not None
    state_mode_i = _state_mode_int(state_mode)
    output_mode_i = _output_mode_int(output_mode)
    scale_leading_dim = (
        0
        if (
            output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8
            and scale_column_major_tma_aligned
        )
        else 1
    )

    cache_key = (
        dev,
        T,
        warps,
        conv_w_is_bf16,
        onorm_w_is_fp32,
        has_bias,
        save_iw,
        use_lb,
        state_mode_i,
        output_mode_i,
        scale_leading_dim,
        use_pdl,
    )
    stream = cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    compiled = _COMPILED_CACHE.get(cache_key)
    if compiled is None:
        w_align = 8 if conv_w_is_bf16 else 16
        onorm_align = 16 if onorm_w_is_fp32 else 8
        compiled = cute.compile(
            _launch_kda_verify_sm90_cutedsl,
            _dyn_tensor(mixed_qkv, leading_dim=1, assumed_align=8),
            _dyn_tensor(conv_weight, leading_dim=1, assumed_align=w_align),
            _dyn_tensor(bias_arg, leading_dim=0, assumed_align=w_align),
            _dyn_tensor(cs_3d, leading_dim=2, assumed_align=8),
            _dyn_tensor(conv_state_indices, leading_dim=0, assumed_align=4),
            _dyn_tensor(iw_4d, leading_dim=3, assumed_align=8),
            _dyn_tensor(inter_idx_arg, leading_dim=0, assumed_align=4),
            _dyn_tensor(a2, leading_dim=1, assumed_align=8),
            _dyn_tensor(b2, leading_dim=1, assumed_align=2),
            _dyn_tensor(a_log_1d, leading_dim=0, assumed_align=4),
            _dyn_tensor(dt_bias_1d, leading_dim=0, assumed_align=16),
            _dyn_tensor(ssm_states, leading_dim=3, assumed_align=16),
            _dyn_tensor(cache_indices, leading_dim=0, assumed_align=4),
            _dyn_tensor(inter_states_arg, leading_dim=4, assumed_align=16),
            _dyn_tensor(rawv_arg, leading_dim=3, assumed_align=8),
            _dyn_tensor(rawk_arg, leading_dim=3, assumed_align=8),
            _dyn_tensor(rg_arg, leading_dim=3, assumed_align=16),
            _dyn_tensor(rb_arg, leading_dim=2, assumed_align=4),
            _dyn_tensor(ring_idx_arg, leading_dim=0, assumed_align=4),
            _dyn_tensor(gate_3d, leading_dim=2, assumed_align=8),
            _dyn_tensor(onorm_w_arg, leading_dim=0, assumed_align=onorm_align),
            _dyn_tensor(o_arg, leading_dim=2, assumed_align=8),
            _dyn_tensor(out_q_u32_arg, leading_dim=2, assumed_align=4),
            _dyn_tensor(out_scale_arg, leading_dim=scale_leading_dim, assumed_align=4),
            Int32(num_q_heads),
            Int32(num_v_heads),
            Int32(batch_size),
            Int32(max_cache_len),
            Float32(scale),
            Float32(lower_bound if lower_bound is not None else 0.0),
            Float32(softplus_beta),
            Float32(softplus_threshold),
            Float32(o_norm_eps),
            T,
            warps,
            conv_w_is_bf16,
            onorm_w_is_fp32,
            has_bias,
            save_iw,
            use_lb,
            state_mode_i,
            output_mode_i,
            use_pdl,
            stream,
            options="--enable-tvm-ffi --opt-level 3",
        )
        _COMPILED_CACHE[cache_key] = compiled

    compiled(
        mixed_qkv,
        conv_weight,
        bias_arg,
        cs_3d,
        conv_state_indices,
        iw_4d,
        inter_idx_arg,
        a2,
        b2,
        a_log_1d,
        dt_bias_1d,
        ssm_states,
        cache_indices,
        inter_states_arg,
        rawv_arg,
        rawk_arg,
        rg_arg,
        rb_arg,
        ring_idx_arg,
        gate_3d,
        onorm_w_arg,
        o_arg,
        out_q_u32_arg,
        out_scale_arg,
        num_q_heads,
        num_v_heads,
        batch_size,
        max_cache_len,
        float(scale),
        float(lower_bound) if lower_bound is not None else 0.0,
        float(softplus_beta),
        float(softplus_threshold),
        float(o_norm_eps),
        stream,
    )

    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8:
        assert out_q is not None and out_scale is not None
        return out_q, out_scale
    assert o is not None
    return o.view(1, seq_len, num_v_heads, _KDA_HEAD_DIM)


__all__ = [
    "KdaVerifyOutputMode",
    "KdaVerifyStateMode",
    "kda_verify_sm90_cutedsl",
    "supports_kda_verify_sm90",
]
