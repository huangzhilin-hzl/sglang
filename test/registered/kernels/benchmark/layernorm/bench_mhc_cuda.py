"""Benchmark native SM90 CUDA JIT mHC kernels against TileLang across model shapes."""

from __future__ import annotations

import torch

import sglang.kernels.ops.layernorm.mhc as mhc
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.layernorm import mhc_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=45, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _make_inputs(num_tokens: int, hidden_size: int, split_k: int):
    g = torch.Generator(device="cuda").manual_seed(1000 + num_tokens + hidden_size)
    dev = torch.device("cuda")
    x = (
        torch.randn(
            (num_tokens, hidden_size), generator=g, device=dev, dtype=torch.bfloat16
        )
        * 0.2
    )
    residual = (
        torch.randn(
            (num_tokens, 4, hidden_size), generator=g, device=dev, dtype=torch.bfloat16
        )
        * 0.2
    )
    post = torch.rand((num_tokens, 4), generator=g, device=dev, dtype=torch.float32)
    comb = (
        torch.rand((num_tokens, 4, 4), generator=g, device=dev, dtype=torch.float32)
        * 0.25
    )
    fn = (
        torch.randn((24, 4 * hidden_size), generator=g, device=dev, dtype=torch.float32)
        * 0.02
    )
    hc_scale = torch.tensor([0.5, 0.25, 0.25], device=dev, dtype=torch.float32)
    hc_base = torch.randn((24,), generator=g, device=dev, dtype=torch.float32) * 0.1
    norm_weight = (
        1.0 + 0.1 * torch.randn((hidden_size,), generator=g, device=dev)
    ).bfloat16()
    mul = (
        torch.randn(
            (split_k, num_tokens, 24), generator=g, device=dev, dtype=torch.float32
        )
        * 0.05
    )
    sq = torch.rand((split_k, num_tokens), generator=g, device=dev, dtype=torch.float32)
    return x, residual, post, comb, fn, hc_scale, hc_base, norm_weight, mul, sq


def _run_fused_cuda(x, residual, post, comb, fn, hc_scale, hc_base, norm_weight):
    num_tokens, hidden_size = x.shape
    rows, threads, split_k = mhc_cuda.choose_splitk_schedule(num_tokens, hidden_size)
    mul = torch.empty((split_k, num_tokens, 24), device=x.device, dtype=torch.float32)
    sq = torch.empty((split_k, num_tokens), device=x.device, dtype=torch.float32)
    res_cur = torch.empty_like(residual)
    post_cur = torch.empty((num_tokens, 4), device=x.device, dtype=torch.float32)
    comb_cur = torch.empty((num_tokens, 16), device=x.device, dtype=torch.float32)
    y = torch.empty_like(x)
    mhc_cuda.mhc_fused_post_pre_fma_cuda(
        comb,
        residual,
        post,
        x,
        fn,
        mul,
        sq,
        res_cur,
        rows_per_cta=rows,
        num_threads=threads,
    )
    mhc_cuda.mhc_pre_big_fuse_cuda(
        mul,
        sq,
        hc_scale,
        hc_base,
        res_cur,
        post_cur,
        comb_cur,
        y,
        rms_eps=1e-5,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_weight=norm_weight,
        norm_eps=1e-5,
    )
    return res_cur, post_cur, comb_cur, y


def _run_fused_tilelang(x, residual, post, comb, fn, hc_scale, hc_base, norm_weight):
    num_tokens, hidden_size = x.shape
    tile_n = 2 if num_tokens < 8 else 3
    if hidden_size == 3584:
        # TileLang rounds hidden_per_split to a multiple of 256; split_k=7 gives 512.
        split_k = 7
    else:
        split_k = 8 if (num_tokens < 8 and hidden_size <= 4096) else 4
    mul = torch.empty((split_k, num_tokens, 24), device=x.device, dtype=torch.float32)
    sq = torch.empty((split_k, num_tokens), device=x.device, dtype=torch.float32)
    res_cur = torch.empty_like(residual)
    post_cur = torch.empty((num_tokens, 4), device=x.device, dtype=torch.float32)
    comb_cur = torch.empty((num_tokens, 16), device=x.device, dtype=torch.float32)
    y = torch.empty_like(x)
    mhc.mhc_fused_post_pre_fma_tilelang(
        comb,
        residual,
        post,
        x,
        fn.view(24, 4, hidden_size),
        mul,
        sq,
        res_cur,
        4,
        hidden_size,
        24,
        tile_mix_outputs=tile_n,
        split_k=split_k,
    )
    mhc.mhc_pre_big_fuse_with_norm_tilelang(
        mul,
        sq,
        hc_scale,
        hc_base,
        res_cur,
        post_cur,
        comb_cur,
        y,
        norm_weight,
        hidden_size,
        1e-5,
        1e-6,
        1e-6,
        2.0,
        20,
        1e-5,
        split_k,
        4,
        24,
        False,
    )
    return res_cur, post_cur, comb_cur, y


@marker.parametrize("hidden_size", [3584, 4096, 5120, 7168], [4096, 7168])
@marker.parametrize("num_tokens", [1, 6, 8, 12, 16, 24, 32], [6, 16])
@marker.benchmark("impl", ["cuda_jit", "tilelang"], gate=["cuda_jit"])
def benchmark(hidden_size: int, num_tokens: int, impl: str):
    x, residual, post, comb, fn, hc_scale, hc_base, norm_weight, _, _ = _make_inputs(
        num_tokens, hidden_size, 8
    )
    fn_impl = _run_fused_cuda if impl == "cuda_jit" else _run_fused_tilelang
    args = (x, residual, post, comb, fn, hc_scale, hc_base, norm_weight)
    return marker.do_bench(
        fn_impl,
        input_args=args,
        graph_clone_args=(0, 1, 2, 3, 4, 5, 6, 7),
        disable_log_bandwidth=True,
    )


if __name__ == "__main__":
    benchmark.run()
