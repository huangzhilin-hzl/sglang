"""CUDA-graph microbenchmark for KDA input-projection alt_stream overlap.

Measures per-layer serial vs overlapped ``forward_qkvbfg`` latency under
cold-L2 CUDA Graph replay across token counts and asserts bitwise parity.

Usage:
    PYTHONPATH=python python3 benchmark/bench_linear_attention/bench_kda_alt_stream_overlap.py
    PYTHONPATH=python python3 benchmark/bench_linear_attention/bench_kda_alt_stream_overlap.py \
        --hidden-size 4096 --local-heads 16 --unfused --tokens 1 6 12 48 96 192
"""

import argparse
import statistics
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.utils import (
    KDA_ALT_STREAM_MAX_TOKENS,
    DualStreamProjectionOverlap,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models.glm5_next import Glm5NextLinearAttention
from sglang.srt.models.kimi_linear import KimiDeltaAttention


def _measure_graph_us(
    fn,
    *,
    warmup: int = 5,
    iters: int = 40,
    cold_l2_mb: int = 128,
    verify_fn=None,
) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_out = fn()
    if verify_fn is not None:
        verify_fn(graph, captured_out)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()

    l2_flush = (
        torch.empty(cold_l2_mb * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
        if cold_l2_mb > 0
        else None
    )
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        if l2_flush is not None:
            l2_flush.zero_()
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)
    graph.reset()
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("glm5", "kimi_linear"), default="glm5")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--local-heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--unfused", action="store_true")
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 6, 12, 24, 48, 96, 192]
    )
    parser.add_argument("--iters", type=int, default=40)
    parser.add_argument("--cold-l2-mb", type=int, default=128)
    args = parser.parse_args()

    h, heads, d = args.hidden_size, args.local_heads, args.head_dim
    proj_dim = heads * d
    fuse_bfg = (args.model == "glm5") and not args.unfused
    torch.manual_seed(0)

    w_qkv = torch.randn(3 * proj_dim, h, device="cuda", dtype=torch.bfloat16) * 0.02
    w_b = torch.randn(heads, h, device="cuda", dtype=torch.bfloat16) * 0.02
    w_fa = torch.randn(d, h, device="cuda", dtype=torch.bfloat16) * 0.02
    w_ga = torch.randn(d, h, device="cuda", dtype=torch.bfloat16) * 0.02
    w_fb = torch.randn(proj_dim, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w_gb = torch.randn(proj_dim, d, device="cuda", dtype=torch.bfloat16) * 0.02
    w_bfg_a = torch.cat([w_b, w_fa, w_ga], dim=0).contiguous()
    w_fg_b = torch.stack([w_fb, w_gb], dim=0).contiguous()

    def fused_fg_b_proj(t):
        out = torch.bmm(t, w_fg_b.transpose(1, 2))
        return out[0], out[1]

    def make_owner(stream):
        owner = SimpleNamespace(
            fuse_bfg=fuse_bfg,
            head_dim=d,
            bfg_split_sizes=[heads, 2 * d],
            qkv_proj=lambda x: (F.linear(x, w_qkv), None),
            fused_bfg_a_proj=lambda x: F.linear(x, w_bfg_a),
            fused_fg_b_proj=fused_fg_b_proj,
            b_proj=lambda x: (F.linear(x, w_b), None),
            f_a_proj=lambda x: (F.linear(x, w_fa), None),
            f_b_proj=lambda x: (F.linear(x, w_fb), None),
            g_a_proj=lambda x: (F.linear(x, w_ga), None),
            g_b_proj=lambda x: (F.linear(x, w_gb), None),
            _proj_overlap=DualStreamProjectionOverlap(
                stream, max_tokens=KDA_ALT_STREAM_MAX_TOKENS
            ),
        )
        if args.model == "glm5":
            owner._forward_bfg = lambda x: Glm5NextLinearAttention._forward_bfg(
                owner, x
            )
        else:
            owner._forward_bfg = lambda x: KimiDeltaAttention._forward_bfg(owner, x)
        return owner

    alt = torch.cuda.Stream()
    fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    owner_ser = make_owner(None)
    owner_ovl = make_owner(alt)
    fwd = (
        Glm5NextLinearAttention.forward_qkvbfg
        if args.model == "glm5"
        else KimiDeltaAttention.forward_qkvbfg
    )

    print(
        f"model={args.model} H={h} local_heads={heads} D={d} "
        f"fuse_bfg={fuse_bfg} max_tokens={KDA_ALT_STREAM_MAX_TOKENS}"
    )
    print(
        f"{'M':>5} {'Mode':>9} {'Serial(us)':>12} {'Overlap(us)':>12} "
        f"{'Delta(us)':>11} {'Speedup':>9}"
    )
    for m in args.tokens:
        x = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
        active = owner_ovl._proj_overlap.can_overlap(x, fb)
        ref = fwd(owner_ser, x, fb)
        got = fwd(owner_ovl, x, fb)
        torch.cuda.synchronize()
        assert all(torch.equal(g, r) for g, r in zip(got, ref)), f"eager mismatch at M={m}"

        def verify_replay(graph, captured_out, _x=x, _m=m):
            _x.normal_(std=0.05)
            ref_replay = fwd(owner_ser, _x, fb)
            graph.replay()
            torch.cuda.synchronize()
            assert all(
                torch.equal(g, r) for g, r in zip(captured_out, ref_replay)
            ), f"graph replay mismatch at M={_m}"

        us_ser = _measure_graph_us(
            lambda: fwd(owner_ser, x, fb), iters=args.iters, cold_l2_mb=args.cold_l2_mb
        )
        us_ovl = _measure_graph_us(
            lambda: fwd(owner_ovl, x, fb),
            iters=args.iters,
            cold_l2_mb=args.cold_l2_mb,
            verify_fn=verify_replay,
        )
        mode_str = "overlap" if active else "fallback"
        print(
            f"{m:>5} {mode_str:>9} {us_ser:12.2f} {us_ovl:12.2f} "
            f"{us_ovl - us_ser:+11.2f} {us_ser / us_ovl:8.2f}x"
        )


if __name__ == "__main__":
    main()
