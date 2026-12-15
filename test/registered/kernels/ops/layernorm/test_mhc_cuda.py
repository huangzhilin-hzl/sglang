"""Correctness, edge-case, and CUDA-graph tests for native SM90 CUDA JIT mHC kernels."""

from __future__ import annotations

from contextlib import nullcontext
import math

import pytest
import torch

import sglang.kernels.ops.layernorm.mhc as mhc
from sglang.kernels.arch import current_arch
from sglang.kernels.ops.layernorm import mhc_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

_HIDDEN_SIZES = (3584, 4096, 5120, 7168)


def _skip_unless_sm90_plus():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for mHC CUDA JIT kernels")
    arch = current_arch()
    if not (arch.cuda and arch.is_sm_at_least(9)):
        pytest.skip(f"mHC CUDA JIT kernels require SM90+, got {arch}")


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    if not torch.cuda.is_available():
        return
    arch = current_arch()
    if not (arch.cuda and arch.is_sm_at_least(9)):
        return
    mhc_cuda.precompile_mhc_cuda(
        eps_outside_sqrt_variants=(False, True),
        with_norm_variants=(False, True),
        rows_per_cta_variants=(1, 2, 4),
    )


def _ref_mhc_post(x, residual, post, comb):
    """Exact BF16 contraction order matching mhc_post_tilelang / mhc_post_split_h."""
    x_f = x.float()
    r_f = residual.float()
    p_f = post.squeeze(-1) if post.ndim == 3 else post
    # First term: comb[:, 0, :] * residual[:, 0, :], then FMA post * x, then k=1..3.
    acc = comb[:, 0, :, None] * r_f[:, 0, None, :]
    acc = torch.addcmul(acc, p_f[:, :, None], x_f[:, None, :])
    for k in range(1, 4):
        acc = torch.addcmul(acc, comb[:, k, :, None], r_f[:, k, None, :])
    return acc.to(torch.bfloat16)


def _ref_mhc_pre_big_fuse(
    gemm_out_mul,
    gemm_out_sqrsum,
    hc_scale,
    hc_base,
    residual,
    *,
    rms_eps,
    hc_pre_eps,
    hc_sinkhorn_eps,
    hc_post_mult_value,
    sinkhorn_repeat,
    norm_weight=None,
    norm_eps=None,
    eps_outside_sqrt=False,
):
    hc_mult = residual.shape[1]
    hidden_size = residual.shape[2]
    mixes = gemm_out_mul[:, :, :24].double().sum(dim=0)
    sq = gemm_out_sqrsum.double().sum(dim=0)
    mean_sq = sq / (hc_mult * hidden_size)
    if eps_outside_sqrt:
        rms = 1.0 / (mean_sq.sqrt() + rms_eps)
    else:
        rms = torch.rsqrt(mean_sq + rms_eps)
    mixes = mixes * rms[:, None]

    scale = hc_scale.double()
    base = hc_base.double()
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + hc_pre_eps
    post = hc_post_mult_value * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    comb = (mixes[:, 8:24] * scale[2] + base[8:24]).view(-1, 4, 4)
    comb = torch.exp(comb - comb.amax(dim=-1, keepdim=True))
    comb = comb / comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)

    y_fp = (pre[:, :, None] * residual.double()).sum(dim=1)
    if norm_weight is not None:
        # Match bf16 stash before norm scaling (same contract as TileLang big_fuse).
        inv_rms = torch.rsqrt(y_fp.square().mean(dim=-1, keepdim=True) + norm_eps)
        y_bf = y_fp.to(torch.bfloat16).double()
        layer_input = (y_bf * inv_rms * norm_weight.double()).to(torch.bfloat16)
    else:
        layer_input = y_fp.to(torch.bfloat16)
    return post.float(), comb.reshape(-1, 16).float(), layer_input


@pytest.mark.parametrize("hidden_size", _HIDDEN_SIZES)
@pytest.mark.parametrize("num_tokens", [0, 1, 6, 17, 64, 300])
def test_mhc_post_cuda_bitwise_matches_tilelang_and_edge_cases(hidden_size, num_tokens):
    _skip_unless_sm90_plus()
    torch.manual_seed(100 + num_tokens + hidden_size)
    device = torch.device("cuda")
    x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
    residual = torch.randn(
        num_tokens, 4, hidden_size, device=device, dtype=torch.bfloat16
    )
    post = torch.rand(num_tokens, 4, 1, device=device, dtype=torch.float32)
    comb = torch.rand(num_tokens, 4, 4, device=device, dtype=torch.float32) * 0.25

    if num_tokens >= 6:
        # Exercise -0.0, subnormals, exact FMA-order tie-breaker, and NaN/Inf.
        comb[0].zero_()
        post[0].fill_(-0.0)
        residual[0].fill_(-0.0)
        x[0].zero_()
        residual[1, 0, ::2] = 2.0**-133
        residual[1, 0, 1::2] = -(2.0**-133)
        x[1].fill_(2.0**-127)
        comb[3, 0, 0] = 0.1
        comb[3, 1:, 0] = 0.0
        post[3, 0, 0] = 0.1
        residual[3, 0, 0] = 1.5
        x[3, 0] = -1.5
        residual[4, 2, 7] = float("nan")
        x[5, 1] = float("inf")
        x[5, 2] = float("-inf")

    out_cuda = mhc_cuda.mhc_post_cuda(x, residual, post, comb)
    if num_tokens == 0:
        assert out_cuda.shape == residual.shape
        return

    out_tl = torch.empty_like(residual)
    mhc.mhc_post_tilelang(
        comb,
        residual,
        post.squeeze(-1),
        x,
        out_tl,
        4,
        hidden_size,
        num_h_blocks=hidden_size // math.gcd(hidden_size, 1024)
        if num_tokens <= 256
        else 1,
    )
    # Bitwise identical to TileLang including NaNs, Infs, -0.0, and FMA ties.
    assert torch.equal(out_cuda.view(torch.uint16), out_tl.view(torch.uint16)), (
        f"Bitwise mismatch for T={num_tokens}, H={hidden_size}"
    )
    if num_tokens >= 6:
        # Verify exact FMA contraction tie-breaker (+2^-28 when comb0 rounds first).
        assert out_cuda[3, 0, 0].item() == 2.0**-28


@pytest.mark.parametrize("hidden_size", _HIDDEN_SIZES)
@pytest.mark.parametrize("num_tokens", [0, 1, 6, 12, 17, 64, 256])
@pytest.mark.parametrize("n_splits", [1, 8, 16, 64])
@pytest.mark.parametrize("with_norm", [False, True])
@pytest.mark.parametrize("eps_outside_sqrt", [False, True])
def test_mhc_pre_big_fuse_cuda_matches_reference(
    hidden_size, num_tokens, n_splits, with_norm, eps_outside_sqrt
):
    _skip_unless_sm90_plus()
    # Keep matrix compact while covering every parameter axis thoroughly.
    if hidden_size in (3584, 5120) and (
        n_splits not in (8, 64) or num_tokens not in (6, 17, 256)
    ):
        pytest.skip("covered by primary 4096/7168 matrix")
    if num_tokens == 256 and n_splits not in (4, 8, 16):
        pytest.skip("large-batch worker path covered by representative n_splits")

    torch.manual_seed(200 + num_tokens + n_splits + hidden_size)
    device = torch.device("cuda")
    gemm_last_dim = 32 if n_splits == 16 else 24
    gemm_mul = (
        torch.randn(
            n_splits, num_tokens, gemm_last_dim, device=device, dtype=torch.float32
        )
        * 0.05
    )
    gemm_sq = torch.rand(n_splits, num_tokens, device=device, dtype=torch.float32) * (
        1e-2 if eps_outside_sqrt else 10.0
    )
    hc_scale = torch.tensor([0.5, 0.25, 0.25], device=device, dtype=torch.float32)
    hc_base = torch.randn(24, device=device, dtype=torch.float32) * 0.2
    residual = torch.randn(
        num_tokens, 4, hidden_size, device=device, dtype=torch.bfloat16
    ) * (1e-3 if eps_outside_sqrt else 0.5)
    norm_weight = (
        (1.0 + 0.1 * torch.randn(hidden_size, device=device)).bfloat16()
        if with_norm
        else None
    )

    post_out = torch.empty(num_tokens, 4, device=device, dtype=torch.float32)
    comb_out = torch.empty(num_tokens, 16, device=device, dtype=torch.float32)
    layer_out = torch.empty(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )

    mhc_cuda.mhc_pre_big_fuse_cuda(
        gemm_mul,
        gemm_sq,
        hc_scale,
        hc_base,
        residual,
        post_out,
        comb_out,
        layer_out,
        rms_eps=1e-5,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_weight=norm_weight,
        norm_eps=1e-5 if with_norm else 0.0,
        eps_outside_sqrt=eps_outside_sqrt,
    )
    if num_tokens == 0:
        return

    post_ref, comb_ref, layer_ref = _ref_mhc_pre_big_fuse(
        gemm_mul,
        gemm_sq,
        hc_scale,
        hc_base,
        residual,
        rms_eps=1e-5,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=1e-6,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=20,
        norm_weight=norm_weight,
        norm_eps=1e-5 if with_norm else None,
        eps_outside_sqrt=eps_outside_sqrt,
    )

    torch.testing.assert_close(post_out, post_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(comb_out, comb_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(layer_out, layer_ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "sinkhorn_repeat,hc_sinkhorn_eps", [(1, 1e-6), (20, 1e-8), (30, 1e-6)]
)
def test_mhc_pre_big_fuse_sinkhorn_fallback_and_extreme_logits(
    sinkhorn_repeat, hc_sinkhorn_eps
):
    """Exercise Sinkhorn iter=1, fallback IEEE divide path (eps<1e-6 or iters>24),
    and extreme logit magnitudes without overflow/NaN."""
    _skip_unless_sm90_plus()
    torch.manual_seed(42)
    device = torch.device("cuda")
    num_tokens, hidden_size, n_splits = 8, 4096, 4
    gemm_mul = torch.randn(n_splits, num_tokens, 24, device=device) * 2.0
    gemm_mul[:, 0, 8:] = 40.0
    gemm_mul[:, 1, 8:] = -40.0
    gemm_sq = torch.rand(n_splits, num_tokens, device=device) + 0.1
    hc_scale = torch.tensor([0.5, 0.25, 0.5], device=device)
    hc_base = torch.randn(24, device=device) * 0.1
    residual = torch.randn(
        num_tokens, 4, hidden_size, device=device, dtype=torch.bfloat16
    )

    post_out = torch.empty(num_tokens, 4, device=device)
    comb_out = torch.empty(num_tokens, 16, device=device)
    layer_out = torch.empty(
        num_tokens, hidden_size, device=device, dtype=torch.bfloat16
    )

    mhc_cuda.mhc_pre_big_fuse_cuda(
        gemm_mul,
        gemm_sq,
        hc_scale,
        hc_base,
        residual,
        post_out,
        comb_out,
        layer_out,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=sinkhorn_repeat,
    )
    post_ref, comb_ref, layer_ref = _ref_mhc_pre_big_fuse(
        gemm_mul,
        gemm_sq,
        hc_scale,
        hc_base,
        residual,
        rms_eps=1e-6,
        hc_pre_eps=1e-6,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=2.0,
        sinkhorn_repeat=sinkhorn_repeat,
    )
    # Rows 0..1 carry huge +/-5000 affine logits where FP32 quantizes hc_base
    # differently from FP64; verify finiteness and exact FP32-affine parity on
    # rows 0..1, and tight FP64 numerical parity on normal-magnitude rows 2..7.
    assert torch.isfinite(comb_out).all()
    assert torch.isfinite(post_out).all()
    assert torch.isfinite(layer_out).all()
    mixes_f32 = gemm_mul[:, :2].sum(dim=0)
    rms_f32 = torch.rsqrt(gemm_sq[:, :2].sum(dim=0) / (4 * hidden_size) + 1e-6)
    comb_f32 = (mixes_f32[:, 8:] * rms_f32[:, None] * hc_scale[2] + hc_base[8:]).view(
        2, 4, 4
    )
    comb_f32 = torch.exp(comb_f32 - comb_f32.amax(dim=-1, keepdim=True))
    comb_f32 = comb_f32 / comb_f32.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps
    comb_f32 = comb_f32 / (comb_f32.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    for _ in range(sinkhorn_repeat - 1):
        comb_f32 = comb_f32 / (comb_f32.sum(dim=-1, keepdim=True) + hc_sinkhorn_eps)
        comb_f32 = comb_f32 / (comb_f32.sum(dim=-2, keepdim=True) + hc_sinkhorn_eps)
    torch.testing.assert_close(
        comb_out[:2], comb_f32.reshape(2, 16), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(post_out[2:], post_ref[2:], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(comb_out[2:], comb_ref[2:], rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(layer_out[2:], layer_ref[2:], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("hidden_size", _HIDDEN_SIZES)
@pytest.mark.parametrize("num_tokens", [1, 6, 7, 12, 18, 24, 32])
@pytest.mark.parametrize("rows_per_cta", [1, 2, 4])
def test_mhc_fused_post_pre_fma_and_pre_gemm_cuda(
    hidden_size, num_tokens, rows_per_cta
):
    _skip_unless_sm90_plus()
    if hidden_size in (3584, 5120) and num_tokens not in (6, 18):
        pytest.skip("covered by primary 4096/7168 matrix")

    torch.manual_seed(300 + num_tokens + hidden_size + rows_per_cta)
    device = torch.device("cuda")
    x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.2
    residual = (
        torch.randn(num_tokens, 4, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.2
    )
    post = torch.rand(num_tokens, 4, device=device, dtype=torch.float32)
    comb = torch.rand(num_tokens, 4, 4, device=device, dtype=torch.float32) * 0.25
    fn = torch.randn(24, 4, hidden_size, device=device, dtype=torch.float32) * 0.02

    _, num_threads, split_k = mhc_cuda.choose_splitk_schedule(
        num_tokens, hidden_size, rows_per_cta=rows_per_cta
    )
    mul_fused = torch.empty(split_k, num_tokens, 24, device=device, dtype=torch.float32)
    sq_fused = torch.empty(split_k, num_tokens, device=device, dtype=torch.float32)
    cur_res = torch.empty_like(residual)

    mhc_cuda.mhc_fused_post_pre_fma_cuda(
        comb,
        residual,
        post,
        x,
        fn,
        mul_fused,
        sq_fused,
        cur_res,
        rows_per_cta=rows_per_cta,
        num_threads=num_threads,
    )

    ref_res = mhc_cuda.mhc_post_cuda(x, residual, post, comb)
    # Bitwise identical residual update between fused post+pre and standalone mhc_post.
    assert torch.equal(cur_res.view(torch.uint16), ref_res.view(torch.uint16))

    ref_flat = ref_res.view(num_tokens, 4 * hidden_size).double()
    ref_mul = (ref_flat @ fn.view(24, 4 * hidden_size).double().t()).float()
    ref_sq = ref_flat.square().sum(dim=-1).float()
    torch.testing.assert_close(mul_fused.sum(dim=0), ref_mul, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(sq_fused.sum(dim=0), ref_sq, rtol=1e-4, atol=1e-4)

    # Standalone mhc_pre_gemm_sqrsum_cuda must match fused GEMM + sqrsum identically.
    mul_pre = torch.empty_like(mul_fused)
    sq_pre = torch.empty_like(sq_fused)
    mhc_cuda.mhc_pre_gemm_sqrsum_cuda(
        ref_res,
        fn,
        mul_pre,
        sq_pre,
        rows_per_cta=rows_per_cta,
        num_threads=num_threads,
    )
    assert torch.equal(mul_pre, mul_fused)
    assert torch.equal(sq_pre, sq_fused)


@pytest.mark.parametrize("num_tokens", [1, 6, 12, 24, 64])
@pytest.mark.parametrize("with_norm", [False, True])
def test_mhc_cuda_graph_capture_and_replay(monkeypatch, num_tokens, with_norm):
    """Verify CUDA graph capture and multi-replay directly on the native CUDA JIT path."""
    _skip_unless_sm90_plus()
    from sglang.srt.runtime_context import get_parallel

    monkeypatch.setattr(mhc, "is_dsa_prefill_cp_interleave", lambda: False)
    monkeypatch.setattr(mhc, "use_symmetric_memory", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(mhc, "is_allocation_symmetric", lambda: False)

    device = torch.device("cuda")
    hidden_size = 4096
    torch.manual_seed(500 + num_tokens)

    x = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16) * 0.2
    residual = (
        torch.randn(num_tokens, 4, hidden_size, device=device, dtype=torch.bfloat16)
        * 0.2
    )
    post = torch.rand(num_tokens, 4, 1, device=device, dtype=torch.float32)
    comb = torch.rand(num_tokens, 4, 4, device=device, dtype=torch.float32) * 0.25
    fn = torch.randn(24, 4 * hidden_size, device=device, dtype=torch.float32) * 0.02
    hc_scale = torch.tensor([0.5, 0.25, 0.25], device=device, dtype=torch.float32)
    hc_base = torch.randn(24, device=device, dtype=torch.float32) * 0.1
    norm_weight = (
        (1.0 + 0.1 * torch.randn(hidden_size, device=device)).bfloat16()
        if with_norm
        else None
    )
    norm_eps = 1e-5 if with_norm else 0.0

    # Exercise native CUDA JIT kernels directly on SM90+ (and verify auto-dispatch on SM90).
    hits = {"fused": 0, "post": 0, "big_fuse": 0}
    orig_fused = mhc_cuda.mhc_fused_post_pre_fma_cuda
    orig_post = mhc_cuda.mhc_post_cuda
    orig_big = mhc_cuda.mhc_pre_big_fuse_cuda

    def wrap_fused(*a, **kw):
        hits["fused"] += 1
        return orig_fused(*a, **kw)

    def wrap_post(*a, **kw):
        hits["post"] += 1
        return orig_post(*a, **kw)

    def wrap_big(*a, **kw):
        hits["big_fuse"] += 1
        return orig_big(*a, **kw)

    monkeypatch.setattr(mhc_cuda, "mhc_fused_post_pre_fma_cuda", wrap_fused)
    monkeypatch.setattr(mhc_cuda, "mhc_post_cuda", wrap_post)
    monkeypatch.setattr(mhc_cuda, "mhc_pre_big_fuse_cuda", wrap_big)

    def run_native_direct():
        rows, threads, split_k = mhc_cuda.choose_splitk_schedule(
            num_tokens, hidden_size
        )
        mul = torch.empty(split_k, num_tokens, 24, device=device, dtype=torch.float32)
        sq = torch.empty(split_k, num_tokens, device=device, dtype=torch.float32)
        res_cur = torch.empty_like(residual)
        post_cur = torch.empty(num_tokens, 4, device=device, dtype=torch.float32)
        comb_cur = torch.empty(num_tokens, 16, device=device, dtype=torch.float32)
        y = torch.empty(num_tokens, hidden_size, device=device, dtype=torch.bfloat16)
        if num_tokens <= 32:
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
        else:
            mhc_cuda.mhc_post_cuda(x, residual, post, comb, out=res_cur)
            mhc_cuda.mhc_pre_gemm_sqrsum_cuda(
                res_cur, fn, mul, sq, rows_per_cta=rows, num_threads=threads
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
            norm_eps=norm_eps,
        )
        return res_cur, post_cur.unsqueeze(-1), comb_cur.view(num_tokens, 4, 4), y

    def run_once():
        if current_arch().is_sm(9):
            return mhc.mhc_fused_post_pre(
                x,
                residual,
                post,
                comb,
                fn,
                hc_scale,
                hc_base,
                1e-5,
                1e-6,
                1e-6,
                2.0,
                20,
                norm_weight=norm_weight,
                norm_eps=norm_eps if with_norm else None,
            )
        return run_native_direct()

    with get_parallel().override(tp_group=None):
        run_once()
        torch.cuda.synchronize()
        assert hits["big_fuse"] > 0
        expect_fused = num_tokens <= (
            12 if (current_arch().is_sm(9) and mhc._use_deep_gemm_hc_prenorm()) else 32
        )
        assert (hits["fused"] if expect_fused else hits["post"]) > 0

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_out = run_once()

        for _ in range(3):
            x.normal_(0.0, 0.2)
            residual.normal_(0.0, 0.2)
            post.uniform_(0.1, 1.9)
            comb.uniform_(0.0, 0.25)
            for t in g_out:
                t.zero_()
            g.replay()
            eager_out = run_once()
            torch.cuda.synchronize()
            for actual, expected in zip(g_out, eager_out):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_mhc_fused_post_pre_fullgraph_compile_zero_tokens():
    """Ensure mhc_fused_post_pre stays traceable under fullgraph torch.compile."""
    _skip_unless_sm90_plus()
    device = torch.device("cuda")
    hidden_size = 4096
    x = torch.empty(0, hidden_size, device=device, dtype=torch.bfloat16)
    residual = torch.empty(0, 4, hidden_size, device=device, dtype=torch.bfloat16)
    post = torch.empty(0, 4, 1, device=device, dtype=torch.float32)
    comb = torch.empty(0, 4, 4, device=device, dtype=torch.float32)
    fn = torch.empty(24, 4 * hidden_size, device=device, dtype=torch.float32)
    hc_scale = torch.ones(3, device=device, dtype=torch.float32)
    hc_base = torch.zeros(24, device=device, dtype=torch.float32)

    compiled = torch.compile(mhc.mhc_fused_post_pre, fullgraph=True)
    res_out, post_out, comb_out, layer_out = compiled(
        x, residual, post, comb, fn, hc_scale, hc_base, 1e-6, 1e-6, 1e-6, 2.0, 20
    )
    assert res_out.shape == (0, 4, hidden_size)
    assert post_out.shape == (0, 4, 1)
    assert comb_out.shape == (0, 4, 4)
    assert layer_out.shape == (0, hidden_size)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
