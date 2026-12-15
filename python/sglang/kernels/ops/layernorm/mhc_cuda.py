"""Native CUDA JIT kernels for 4-stream manifold-constrained hyper-connections (mHC).

Provides drop-in CUDA replacements for the TileLang mHC kernels on NVIDIA SM90:
- ``mhc_post_cuda``: bitwise-identical to ``mhc_post_tilelang`` / ``mhc_post_split_h``.
- ``mhc_pre_big_fuse_cuda``: split-K reduction, pre/post/Sinkhorn in warp registers,
  and overlapped 4-stream collapse with optional fused RMSNorm.
- ``mhc_fused_post_pre_fma_cuda``: fused small-batch post + pre-norm GEMM + sqrsum
  with 8-column XOR warp reduction and multi-row weight reuse.
- ``mhc_pre_gemm_sqrsum_cuda``: standalone split-K pre-norm GEMM + sqrsum.

Coverage: NVIDIA SM90+ (auto-dispatched by default on SM90), ``hc_mult == 4``,
BF16 activations, FP32 mixing parameters, contiguous tensors with ``hidden_size``
divisible by 8 (and ``<= 16384`` for ``mhc_pre_big_fuse_cuda``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.jit.utils.compile.parallel import parallel_compile

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HC_MULT = 4
_BIG_FUSE_MAX_HIDDEN = 16384
_CUDA_CFLAGS = ("--ftz=false", "--prec-div=true", "--prec-sqrt=true")


def _check_cuda_sm90_plus() -> None:
    arch = current_arch()
    if not (arch.cuda and arch.is_sm_at_least(9)):
        raise RuntimeError("mHC CUDA JIT kernels require an NVIDIA SM90+ GPU")


def mhc_cuda_auto_dispatch_supported(
    hc_mult: int,
    hidden_size: int,
    dtype: torch.dtype,
    *,
    for_big_fuse: bool = False,
) -> bool:
    """Whether SM90 auto-dispatch in ``mhc.py`` should select the native CUDA JIT path."""
    arch = current_arch()
    if not (arch.cuda and arch.is_sm(9)):
        return False
    if hc_mult != _HC_MULT or dtype != torch.bfloat16:
        return False
    if hidden_size <= 0 or hidden_size % 8 != 0:
        return False
    if for_big_fuse and hidden_size > _BIG_FUSE_MAX_HIDDEN:
        return False
    return True


def choose_splitk_schedule(
    num_tokens: int,
    hidden_size: int,
    *,
    num_sms: int | None = None,
    rows_per_cta: int | None = None,
    num_threads: int | None = None,
    split_k: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(rows_per_cta, num_threads, split_k)`` for 8-col XOR split-K kernels."""
    if rows_per_cta is None:
        rows_per_cta = 1 if num_tokens <= 6 else 2
    if num_threads is None:
        num_threads = 128

    num_vec4 = hidden_size // 4
    max_useful_splits = max(1, num_vec4 // num_threads)
    if split_k is None:
        sms = current_arch().num_sms if num_sms is None else num_sms
        row_blocks = (num_tokens + rows_per_cta - 1) // rows_per_cta
        base_ctas = max(1, row_blocks * 3)
        max_s = min(max_useful_splits, 16)
        # Launch bounds guarantee >= 2 concurrent CTAs/SM; size waves against
        # 2 * sms so small/medium batches hide HBM weight-load latency without
        # triggering tail-wave cliffs or redundant split-K partials.
        wave_cap = max(1, 2 * sms)
        best_s = 1
        best_score = None
        for s in range(1, max_s + 1):
            waves = (base_ctas * s + wave_cap - 1) // wave_cap
            vec4_per_split = (num_vec4 + s - 1) // s
            iters = (vec4_per_split + num_threads - 1) // num_threads
            score = (waves * iters, waves, s)
            if best_score is None or score < best_score:
                best_score = score
                best_s = s
        split_k = best_s
    return rows_per_cta, num_threads, split_k


@cache_once
def _jit_mhc_post_module() -> Module:
    _check_cuda_sm90_plus()
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "mhc_post_cuda",
        *args,
        cuda_files=["elementwise/mhc_cuda.cuh"],
        cuda_wrappers=[("run", f"MhcPostKernel<{args}>::run")],
        extra_cuda_cflags=list(_CUDA_CFLAGS),
    )


@cache_once
def _jit_mhc_pre_big_fuse_module(with_norm: bool, eps_outside_sqrt: bool) -> Module:
    _check_cuda_sm90_plus()
    args = make_cpp_args(with_norm, eps_outside_sqrt, is_arch_support_pdl())
    return load_jit(
        "mhc_pre_big_fuse_cuda",
        *args,
        cuda_files=["elementwise/mhc_cuda.cuh"],
        cuda_wrappers=[("run", f"MhcPreBigFuseKernel<{args}>::run")],
        extra_cuda_cflags=list(_CUDA_CFLAGS),
    )


@cache_once
def _jit_mhc_fused_post_pre_fma_module(rows_per_cta: int, num_threads: int) -> Module:
    _check_cuda_sm90_plus()
    if rows_per_cta not in (1, 2, 4) or num_threads not in (128, 256):
        raise ValueError(
            f"Unsupported schedule: rows_per_cta={rows_per_cta}, num_threads={num_threads}"
        )
    args = make_cpp_args(rows_per_cta, num_threads, is_arch_support_pdl())
    return load_jit(
        "mhc_fused_post_pre_fma_cuda",
        *args,
        cuda_files=["elementwise/mhc_cuda.cuh"],
        cuda_wrappers=[("run", f"MhcFusedPostPreFmaKernel<{args}>::run")],
        extra_cuda_cflags=list(_CUDA_CFLAGS),
    )


@cache_once
def _jit_mhc_pre_gemm_sqrsum_module(rows_per_cta: int, num_threads: int) -> Module:
    _check_cuda_sm90_plus()
    if rows_per_cta not in (1, 2, 4) or num_threads not in (128, 256):
        raise ValueError(
            f"Unsupported schedule: rows_per_cta={rows_per_cta}, num_threads={num_threads}"
        )
    args = make_cpp_args(rows_per_cta, num_threads, is_arch_support_pdl())
    return load_jit(
        "mhc_pre_gemm_sqrsum_cuda",
        *args,
        cuda_files=["elementwise/mhc_cuda.cuh"],
        cuda_wrappers=[("run", f"MhcPreGemmSqrsumKernel<{args}>::run")],
        extra_cuda_cflags=list(_CUDA_CFLAGS),
    )


def precompile_mhc_cuda(
    hidden_size: int | None = None,
    *,
    eps_outside_sqrt_variants: tuple[bool, ...] = (False,),
    with_norm_variants: tuple[bool, ...] = (False, True),
    rows_per_cta_variants: tuple[int, ...] = (1, 2),
) -> None:
    """Compile the SM90 mHC CUDA JIT modules in parallel."""
    del hidden_size  # Kernels are hidden-size polymorphic via dynamic shared memory.
    tasks = [_jit_mhc_post_module]
    for with_norm in with_norm_variants:
        for eps_out in eps_outside_sqrt_variants:
            tasks.append(
                lambda wn=with_norm, eo=eps_out: _jit_mhc_pre_big_fuse_module(wn, eo)
            )
    for rows in rows_per_cta_variants:
        tasks.append(lambda r=rows: _jit_mhc_fused_post_pre_fma_module(r, 128))
        tasks.append(lambda r=rows: _jit_mhc_pre_gemm_sqrsum_module(r, 128))
    parallel_compile(tasks)


def mhc_post_cuda(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native CUDA JIT ``mhc_post`` for ``hc_mult == 4`` BF16 tensors."""
    if out is None:
        out = torch.empty_like(residual)
    if residual.shape[0] == 0:
        return out
    post_2d = post_layer_mix.squeeze(-1) if post_layer_mix.ndim == 3 else post_layer_mix
    _jit_mhc_post_module().run(x, residual, post_2d, comb_res_mix, out)
    return out


def mhc_pre_big_fuse_cuda(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    *,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 0.0,
    eps_outside_sqrt: bool = False,
) -> None:
    """Native CUDA JIT ``mhc_pre_big_fuse`` (with optional fused RMSNorm)."""
    if residual.shape[0] == 0:
        return
    with_norm = norm_weight is not None
    _jit_mhc_pre_big_fuse_module(with_norm, eps_outside_sqrt).run(
        gemm_out_mul,
        gemm_out_sqrsum,
        hc_scale,
        hc_base,
        residual,
        post_mix,
        comb_mix,
        layer_input,
        norm_weight,
        float(rms_eps),
        float(hc_pre_eps),
        float(hc_sinkhorn_eps),
        float(hc_post_mult_value),
        int(sinkhorn_repeat),
        float(norm_eps),
    )


def mhc_fused_post_pre_fma_cuda(
    prev_comb_mix: torch.Tensor,
    prev_residual: torch.Tensor,
    prev_post_mix: torch.Tensor,
    hidden_in: torch.Tensor,
    pre_fn: torch.Tensor,
    mixes_partial_out: torch.Tensor,
    sqrsum_partial_out: torch.Tensor,
    cur_residual_out: torch.Tensor,
    *,
    rows_per_cta: int | None = None,
    num_threads: int | None = None,
) -> None:
    """Native CUDA JIT fused ``mhc_post`` + pre-norm GEMM + sqrsum for ``hc_mult == 4``."""
    num_tokens = prev_residual.shape[0]
    if num_tokens == 0:
        return
    hidden_size = prev_residual.shape[2]
    split_k = mixes_partial_out.shape[0]
    rows, threads, _ = choose_splitk_schedule(
        num_tokens,
        hidden_size,
        rows_per_cta=rows_per_cta,
        num_threads=num_threads,
        split_k=split_k,
    )
    post_2d = prev_post_mix.squeeze(-1) if prev_post_mix.ndim == 3 else prev_post_mix
    fn_3d = pre_fn.view(24, 4, hidden_size)
    _jit_mhc_fused_post_pre_fma_module(rows, threads).run(
        prev_comb_mix,
        prev_residual,
        post_2d,
        hidden_in,
        fn_3d,
        mixes_partial_out,
        sqrsum_partial_out,
        cur_residual_out,
    )


def mhc_pre_gemm_sqrsum_cuda(
    residual: torch.Tensor,
    pre_fn: torch.Tensor,
    mixes_partial_out: torch.Tensor,
    sqrsum_partial_out: torch.Tensor,
    *,
    rows_per_cta: int | None = None,
    num_threads: int | None = None,
) -> None:
    """Native CUDA JIT split-K pre-norm GEMM + sqrsum for ``hc_mult == 4``."""
    num_tokens = residual.shape[0]
    if num_tokens == 0:
        return
    hidden_size = residual.shape[2]
    split_k = mixes_partial_out.shape[0]
    rows, threads, _ = choose_splitk_schedule(
        num_tokens,
        hidden_size,
        rows_per_cta=rows_per_cta,
        num_threads=num_threads,
        split_k=split_k,
    )
    fn_3d = pre_fn.view(24, 4, hidden_size)
    _jit_mhc_pre_gemm_sqrsum_module(rows, threads).run(
        residual,
        fn_3d,
        mixes_partial_out,
        sqrsum_partial_out,
    )
