"""KDA alt_stream input-projection overlap parity and safety tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.linear.utils import DualStreamProjectionOverlap
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models.glm5_next import Glm5NextLinearAttention
from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention
from sglang.srt.models.kimi_linear import KimiDeltaAttention
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _make_batch(mode: ForwardMode):
    return SimpleNamespace(forward_mode=mode)


def _randn(gen, *shape):
    return (
        torch.randn(*shape, generator=gen, device="cuda", dtype=torch.float32)
        .mul(0.05)
        .to(torch.bfloat16)
    )


def _make_glm5_owner(
    *,
    fuse_bfg: bool,
    alt_stream,
    hidden_size: int = 512,
    heads: int = 8,
    head_dim: int = 128,
):
    gen = torch.Generator(device="cuda").manual_seed(17)
    proj_dim = heads * head_dim
    w_qkv = _randn(gen, 3 * proj_dim, hidden_size)
    w_b = _randn(gen, heads, hidden_size)
    w_fa = _randn(gen, head_dim, hidden_size)
    w_ga = _randn(gen, head_dim, hidden_size)
    w_fb = _randn(gen, proj_dim, head_dim)
    w_gb = _randn(gen, proj_dim, head_dim)
    w_bfg_a = torch.cat([w_b, w_fa, w_ga], dim=0).contiguous()
    w_fg_b = torch.stack([w_fb, w_gb], dim=0).contiguous()

    def fused_fg_b_proj(x):
        return (
            F.linear(x[0], w_fg_b[0]),
            F.linear(x[1], w_fg_b[1]),
        )

    return SimpleNamespace(
        fuse_bfg=fuse_bfg,
        head_dim=head_dim,
        bfg_split_sizes=[heads, 2 * head_dim],
        qkv_proj=lambda x: (F.linear(x, w_qkv), None),
        fused_bfg_a_proj=lambda x: F.linear(x, w_bfg_a),
        fused_fg_b_proj=fused_fg_b_proj,
        b_proj=lambda x: (F.linear(x, w_b), None),
        f_a_proj=lambda x: (F.linear(x, w_fa), None),
        f_b_proj=lambda x: (F.linear(x, w_fb), None),
        g_a_proj=lambda x: (F.linear(x, w_ga), None),
        g_b_proj=lambda x: (F.linear(x, w_gb), None),
        _proj_overlap=DualStreamProjectionOverlap(alt_stream),
    )


def _bind_glm5_owner(*, fuse_bfg: bool, alt_stream):
    owner = _make_glm5_owner(fuse_bfg=fuse_bfg, alt_stream=alt_stream)
    owner._forward_bfg = lambda x: Glm5NextLinearAttention._forward_bfg(owner, x)
    return owner


def _bind_kimi_linear_owner(*, no_kda_lora: bool, alt_stream):
    gen = torch.Generator(device="cuda").manual_seed(29)
    hidden_size, heads, head_dim = 512, 8, 128
    proj_dim = heads * head_dim
    w_qkv = _randn(gen, 3 * proj_dim, hidden_size)
    w_b = _randn(gen, heads, hidden_size)
    w_fa = _randn(gen, head_dim, hidden_size)
    w_ga = _randn(gen, head_dim, hidden_size)
    w_fb = _randn(gen, proj_dim, head_dim)
    w_gb = _randn(gen, proj_dim, head_dim)
    w_fused_no_lora = _randn(gen, 5 * proj_dim, hidden_size)

    owner = SimpleNamespace(
        no_kda_lora=no_kda_lora,
        fuse_no_lora_beta=False,
        split_sizes=[3 * proj_dim, proj_dim, proj_dim],
        qkv_proj=lambda x: (F.linear(x, w_qkv), None),
        fused_qkvbfg_proj=lambda x: (F.linear(x, w_fused_no_lora), None),
        _fused_qkvbfg_with_beta=lambda x: None,
        b_proj=lambda x: (F.linear(x, w_b), None),
        f_a_proj=lambda x: (F.linear(x, w_fa), None),
        f_b_proj=lambda x: (F.linear(x, w_fb), None),
        g_a_proj=lambda x: (F.linear(x, w_ga), None),
        g_b_proj=lambda x: (F.linear(x, w_gb), None),
        _proj_overlap=DualStreamProjectionOverlap(alt_stream),
    )
    owner._forward_bfg = lambda x: KimiDeltaAttention._forward_bfg(owner, x)
    return owner


class TestKDAAltStreamOverlap(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not is_cuda():
            raise unittest.SkipTest("NVIDIA CUDA is not available")

    def test_glm5_next_qkvbfg_overlap_eager_and_graph_matches_serial(self):
        shared_alt = torch.cuda.Stream()
        # Simulate reusing the same alt_stream later in the decoder layer (e.g., MoE).
        moe_w = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16) * 0.05

        for fuse_bfg in (True, False):
            for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
                for num_tokens in (1, 6, 18, 48):
                    with self.subTest(
                        fuse_bfg=fuse_bfg, mode=mode, num_tokens=num_tokens
                    ):
                        fb = _make_batch(mode)
                        serial_owner = _bind_glm5_owner(
                            fuse_bfg=fuse_bfg, alt_stream=None
                        )
                        overlap_owner = _bind_glm5_owner(
                            fuse_bfg=fuse_bfg, alt_stream=shared_alt
                        )
                        x = torch.randn(
                            num_tokens, 512, device="cuda", dtype=torch.bfloat16
                        )

                        # Verify side branch actually runs on shared_alt (not silently serial).
                        seen_streams = []
                        orig_bfg = overlap_owner._forward_bfg

                        def tracked_bfg(inp, _orig=orig_bfg, _seen=seen_streams):
                            _seen.append(torch.cuda.current_stream())
                            return _orig(inp)

                        overlap_owner._forward_bfg = tracked_bfg

                        # Eager parity
                        ref = Glm5NextLinearAttention.forward_qkvbfg(
                            serial_owner, x, fb
                        )
                        got = Glm5NextLinearAttention.forward_qkvbfg(
                            overlap_owner, x, fb
                        )
                        torch.cuda.synchronize()
                        self.assertEqual(seen_streams, [shared_alt])
                        for g_t, r_t in zip(got, ref):
                            self.assertTrue(torch.equal(g_t, r_t))

                        # CUDA Graph capture + changed-input replay + real cross-stream
                        # consumption before releasing side tensors and reusing shared_alt.
                        def run_step(owner):
                            qkv, beta, fg, g = Glm5NextLinearAttention.forward_qkvbfg(
                                owner, x, fb
                            )
                            # Consume all side outputs on the main stream before releasing them.
                            cur = torch.cuda.current_stream()
                            combined = (
                                qkv[:, : fg.shape[1]]
                                + fg
                                + g
                                + beta.sum(dim=-1, keepdim=True)
                            )
                            del qkv, beta, fg, g
                            # Reuse shared_alt for subsequent work (as MoE does) to catch aliasing.
                            shared_alt.wait_stream(cur)
                            with torch.cuda.stream(shared_alt):
                                aux = F.linear(x, moe_w)
                            cur.wait_stream(shared_alt)
                            return combined, aux

                        seen_streams.clear()
                        run_step(overlap_owner)
                        self.assertEqual(seen_streams, [shared_alt])
                        seen_streams.clear()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            captured = run_step(overlap_owner)
                        self.assertEqual(seen_streams, [shared_alt])
                        for _ in range(3):
                            x.normal_(std=0.05)
                            r_qkv, r_beta, r_fg, r_g = (
                                Glm5NextLinearAttention.forward_qkvbfg(
                                    serial_owner, x, fb
                                )
                            )
                            ref_combined = (
                                r_qkv[:, : r_fg.shape[1]]
                                + r_fg
                                + r_g
                                + r_beta.sum(dim=-1, keepdim=True)
                            )
                            ref_aux = F.linear(x, moe_w)
                            graph.replay()
                            torch.cuda.synchronize()
                            self.assertTrue(torch.equal(captured[0], ref_combined))
                            self.assertTrue(torch.equal(captured[1], ref_aux))

    def test_kimi_linear_and_bailing_kda_overlap_matches_serial(self):
        alt = torch.cuda.Stream()
        fb = _make_batch(ForwardMode.TARGET_VERIFY)
        for no_kda_lora in (False, True):
            with self.subTest(no_kda_lora=no_kda_lora):
                serial_owner = _bind_kimi_linear_owner(
                    no_kda_lora=no_kda_lora, alt_stream=None
                )
                overlap_owner = _bind_kimi_linear_owner(
                    no_kda_lora=no_kda_lora, alt_stream=alt
                )
                fn = (
                    KimiDeltaAttention.forward_qkvbfg_fused
                    if no_kda_lora
                    else KimiDeltaAttention.forward_qkvbfg
                )
                x = torch.randn(18, 512, device="cuda", dtype=torch.bfloat16)

                # Eager (also assert side projection actually runs on alt)
                seen_streams = []
                if no_kda_lora:
                    orig_side = overlap_owner.b_proj
                    overlap_owner.b_proj = (
                        lambda inp, _o=orig_side, _s=seen_streams: (
                            _s.append(torch.cuda.current_stream()),
                            _o(inp),
                        )[1]
                    )
                else:
                    orig_side = overlap_owner._forward_bfg
                    overlap_owner._forward_bfg = (
                        lambda inp, _o=orig_side, _s=seen_streams: (
                            _s.append(torch.cuda.current_stream()),
                            _o(inp),
                        )[1]
                    )
                ref = fn(serial_owner, x, fb)
                got = fn(overlap_owner, x, fb)
                torch.cuda.synchronize()
                self.assertEqual(seen_streams, [alt])
                for g_t, r_t in zip(got, ref):
                    self.assertTrue(torch.equal(g_t, r_t))

                # Graph capture + replay
                fn(overlap_owner, x, fb)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = fn(overlap_owner, x, fb)
                for _ in range(3):
                    x.normal_(std=0.05)
                    ref = fn(serial_owner, x, fb)
                    graph.replay()
                    torch.cuda.synchronize()
                    for g_t, r_t in zip(captured, ref):
                        self.assertTrue(torch.equal(g_t, r_t))

    def test_kimi_k3_unmerged_bfa_overlap_matches_serial(self):
        gen = torch.Generator(device="cuda").manual_seed(41)
        hidden, proj = 512, 1024
        w_qkvg = _randn(gen, 4 * proj, hidden)
        w_b = _randn(gen, 8, hidden)
        w_fa = _randn(gen, 128, hidden)
        w_fb = _randn(gen, proj, 128)

        def make_owner(alt_stream):
            return SimpleNamespace(
                use_full_rank_gate=True,
                _qkvg_gate_float_shard=False,
                _bfa_w=None,
                fused_qkvg_proj=lambda x: (F.linear(x, w_qkvg), None),
                split_sizes=[3 * proj, proj],
                b_proj=lambda x: (F.linear(x, w_b), None),
                f_a_proj=lambda x: (F.linear(x, w_fa), None),
                f_b_proj=lambda x: (F.linear(x, w_fb), None),
                _bfa_alt_stream=alt_stream,
                _bfa_bs_limit=128 if alt_stream is not None else 0,
            )

        alt = torch.cuda.Stream()
        serial_owner = make_owner(None)
        overlap_owner = make_owner(alt)
        seen_streams = []
        orig_b = overlap_owner.b_proj
        orig_fa = overlap_owner.f_a_proj
        overlap_owner.b_proj = lambda inp: (
            seen_streams.append(("b", torch.cuda.current_stream())),
            orig_b(inp),
        )[1]
        overlap_owner.f_a_proj = lambda inp: (
            seen_streams.append(("fa", torch.cuda.current_stream())),
            orig_fa(inp),
        )[1]

        x = torch.randn(12, hidden, device="cuda", dtype=torch.bfloat16)
        fb_verify = _make_batch(ForwardMode.TARGET_VERIFY)
        fb_extend = _make_batch(ForwardMode.EXTEND)
        with patch(
            "sglang.srt.models.kimi_k3.get_is_capture_mode", return_value=True
        ):
            # Breakable prefill capture (EXTEND) must stay on the main stream.
            main_stream = torch.cuda.current_stream()
            KimiK3DeltaAttention.forward_qkvbfg_fused(
                overlap_owner, x, forward_batch=fb_extend
            )
            self.assertEqual(seen_streams, [("b", main_stream), ("fa", main_stream)])

            # TARGET_VERIFY capture must dispatch side projections on _bfa_alt_stream.
            seen_streams.clear()
            KimiK3DeltaAttention.forward_qkvbfg_fused(
                overlap_owner, x, forward_batch=fb_verify
            )
            self.assertEqual(seen_streams, [("b", alt), ("fa", alt)])

            seen_streams.clear()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = KimiK3DeltaAttention.forward_qkvbfg_fused(
                    overlap_owner, x, forward_batch=fb_verify
                )
            self.assertEqual(seen_streams, [("b", alt), ("fa", alt)])
            for _ in range(3):
                x.normal_(std=0.05)
                ref = KimiK3DeltaAttention.forward_qkvbfg_fused(
                    serial_owner, x, forward_batch=fb_verify
                )
                graph.replay()
                torch.cuda.synchronize()
                for g_t, r_t in zip(captured, ref):
                    self.assertTrue(torch.equal(g_t, r_t))

    def test_overlap_guards_and_exception_safety(self):
        alt = torch.cuda.Stream()
        overlap = DualStreamProjectionOverlap(alt, max_tokens=16)
        x_small = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        x_large = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)

        # Prefill/extend, oversized batch, None forward_batch, or already on alt_stream -> False.
        self.assertFalse(
            overlap.can_overlap(x_small, _make_batch(ForwardMode.EXTEND))
        )
        self.assertFalse(
            overlap.can_overlap(x_large, _make_batch(ForwardMode.DECODE))
        )
        self.assertFalse(overlap.can_overlap(x_small, None))
        with torch.cuda.stream(alt):
            self.assertFalse(
                overlap.can_overlap(x_small, _make_batch(ForwardMode.DECODE))
            )

        # Decode and target_verify within limit -> True.
        fb_decode = _make_batch(ForwardMode.DECODE)
        self.assertTrue(overlap.can_overlap(x_small, fb_decode))
        self.assertTrue(
            overlap.can_overlap(x_small, _make_batch(ForwardMode.TARGET_VERIFY))
        )

        # Exception on side branch must still join alt_stream on cur before returning:
        # delay the side write so a missing join lets cur read 0 before alt writes 1.
        flag = torch.zeros(1, device="cuda", dtype=torch.int32)
        observed = torch.empty(1, device="cuda", dtype=torch.int32)

        def failing_side():
            torch.cuda._sleep(50_000_000)
            flag.fill_(1)
            raise RuntimeError("boom-side")

        with self.assertRaisesRegex(RuntimeError, "boom-side"):
            overlap.run(x_small, fb_decode, lambda: x_small + 1, failing_side)
        # Main-stream copy immediately after catching must observe the joined side write.
        observed.copy_(flag)
        torch.cuda.synchronize()
        self.assertEqual(int(observed.item()), 1)

        # Exception on primary branch must also join already-issued side work on cur.
        flag.zero_()
        torch.cuda.synchronize()

        def slow_side():
            torch.cuda._sleep(50_000_000)
            flag.fill_(2)
            return x_small * 3

        def failing_primary():
            raise RuntimeError("boom-primary")

        with self.assertRaisesRegex(RuntimeError, "boom-primary"):
            overlap.run(x_small, fb_decode, failing_primary, slow_side)
        observed.copy_(flag)
        torch.cuda.synchronize()
        self.assertEqual(int(observed.item()), 2)

        # Subsequent call works normally.
        p, s = overlap.run(x_small, fb_decode, lambda: x_small + 1, lambda: x_small * 3)
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(p, x_small + 1))
        self.assertTrue(torch.equal(s, x_small * 3))


if __name__ == "__main__":
    unittest.main()
