"""SM90 KDA target_verify launch config and bit-exact parity tests."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.linear import (
    fused_kda_conv_recurrent_verify as conv_verify_module,
    fused_sigmoid_gating_recurrent as recurrent_module,
)
from sglang.kernels.ops.attention.linear.fused_kda_conv_recurrent_verify import (
    _select_conv_verify_block_v,
    fused_kda_conv_gating_verify,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    _select_recurrent_launch_config,
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.kernels.ops.mamba.causal_conv1d_triton import causal_conv1d_update
from sglang.srt.utils import is_sm90_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _make_inputs(
    n: int,
    t: int,
    h: int,
    hv: int,
    k: int = 128,
    v: int = 128,
    *,
    slots: int = 16,
    lower_bound: float | None = -5.0,
    seed: int = 2026,
    extra_pad_tokens: int = 0,
) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = n * t + extra_pad_tokens
    cu = torch.arange(0, n + 1, device="cuda", dtype=torch.int32) * t
    return dict(
        A_log=torch.randn(hv, generator=gen, device="cuda", dtype=torch.float32) * 0.1,
        a=torch.randn(
            1, tokens, hv * k, generator=gen, device="cuda", dtype=torch.bfloat16
        )
        * 0.5,
        dt_bias=torch.randn(hv * k, generator=gen, device="cuda", dtype=torch.float32)
        * 0.1,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        q=torch.randn(
            1, tokens, h, k, generator=gen, device="cuda", dtype=torch.bfloat16
        )
        * 0.5,
        k=torch.randn(
            1, tokens, h, k, generator=gen, device="cuda", dtype=torch.bfloat16
        )
        * 0.5,
        v=torch.randn(
            1, tokens, hv, v, generator=gen, device="cuda", dtype=torch.bfloat16
        )
        * 0.5,
        b=torch.randn(
            1, tokens, hv, generator=gen, device="cuda", dtype=torch.bfloat16
        ),
        initial_state_source=torch.randn(
            slots, hv, v, k, generator=gen, device="cuda", dtype=torch.float32
        )
        * 0.05,
        initial_state_indices=torch.randperm(
            slots, generator=gen, device="cuda", dtype=torch.int32
        )[:n],
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
        is_kda=True,
        lower_bound=lower_bound,
        disable_state_update=True,
        cache_steps=t,
    )


class TestKDARecurrentLaunchSM90(CustomTestCase):
    def test_sm90_kda_verify_launch_config_selection(self):
        with (
            patch.object(recurrent_module, "_is_hip", False),
            patch.object(recurrent_module, "_is_gfx95", False),
            patch.object(recurrent_module, "_is_sm90", True),
            patch.object(recurrent_module, "_is_sm103", False),
            patch.object(recurrent_module, "_is_sm107", False),
        ):
            # GLM-5.3 (HV=8, 16, 64), Kimi-K3 (HV=12, 96), Bailing-V3 (HV=8, 16, 32).
            for hv in (8, 12, 16, 32, 64, 96):
                for n in (1, 3, 8, 32, 64):
                    self.assertEqual(
                        _select_recurrent_launch_config(
                            n=n,
                            h=hv,
                            hv=hv,
                            k=128,
                            v=128,
                            is_kda=True,
                            target_verify=True,
                            cache_steps=6,
                        ),
                        (8, 1),
                    )
            # Beyond n=64 or non-verify decode falls back to BV=32.
            self.assertEqual(
                _select_recurrent_launch_config(
                    n=65, h=64, hv=64, k=128, v=128, is_kda=True, target_verify=True
                ),
                (32, 1),
            )
            self.assertEqual(
                _select_recurrent_launch_config(
                    n=3, h=64, hv=64, k=128, v=128, is_kda=True, target_verify=False
                ),
                (32, 1),
            )
            # GDN SM90 target_verify remains BV=4.
            self.assertEqual(
                _select_recurrent_launch_config(
                    n=4, h=4, hv=16, k=128, v=128, is_kda=False, target_verify=True
                ),
                (4, 1),
            )

    def test_sm90_conv_verify_block_v_selection(self):
        sm90_arch = SimpleNamespace(
            cuda=SimpleNamespace(is_sm=lambda maj, min_=None: (maj, min_) == (9, 0))
        )
        sm100_arch = SimpleNamespace(
            cuda=SimpleNamespace(is_sm=lambda maj, min_=None: (maj, min_) == (10, 0))
        )
        with (
            patch.object(conv_verify_module, "is_hip_runtime", return_value=False),
            patch.object(conv_verify_module, "current_arch", return_value=sm90_arch),
        ):
            # Dense verify on SM90 selects BV=16 across batch/head regimes.
            self.assertEqual(
                _select_conv_verify_block_v(1, 16, 16, 128, 128, 6, 4, False, torch.bfloat16),
                16,
            )
            self.assertEqual(
                _select_conv_verify_block_v(16, 16, 16, 128, 128, 6, 4, False, torch.bfloat16),
                16,
            )
            # ReplaySSM ring selects BV=16 below B*HV=64 and BV=32 at B*HV>=64.
            self.assertEqual(
                _select_conv_verify_block_v(2, 16, 16, 128, 128, 6, 4, True, torch.bfloat16),
                16,
            )
            self.assertEqual(
                _select_conv_verify_block_v(4, 16, 16, 128, 128, 6, 4, True, torch.bfloat16),
                32,
            )
        with (
            patch.object(conv_verify_module, "is_hip_runtime", return_value=False),
            patch.object(conv_verify_module, "current_arch", return_value=sm100_arch),
        ):
            # Non-SM90 (e.g. B200) keeps KDA_VERIFY_BLOCK_V (4).
            self.assertEqual(
                _select_conv_verify_block_v(4, 16, 16, 128, 128, 6, 4, False, torch.bfloat16),
                4,
            )
            self.assertEqual(
                _select_conv_verify_block_v(4, 16, 16, 128, 128, 6, 4, True, torch.bfloat16),
                4,
            )

    def _require_sm90(self):
        if not (torch.cuda.is_available() and is_sm90_supported()):
            self.skipTest("requires SM90 CUDA GPU")

    def test_sm90_kda_verify_dense_bit_exact(self):
        self._require_sm90()
        cases = [
            (1, 6, 8, 8, -5.0),
            (3, 6, 64, 64, -5.0),
            (4, 8, 12, 12, -5.0),
            (2, 4, 16, 16, None),
            (8, 6, 16, 16, -5.0),
        ]
        for n, t, h, hv, lower_bound in cases:
            with self.subTest(n=n, t=t, h=h, hv=hv, lower_bound=lower_bound):
                inputs = _make_inputs(n, t, h, hv, lower_bound=lower_bound)
                inter_indices = torch.arange(n, device="cuda", dtype=torch.int32)
                inter_tuned = torch.full(
                    (n, t, hv, 128, 128), float("nan"), device="cuda", dtype=torch.float32
                )
                inter_ref = torch.full_like(inter_tuned, float("nan"))

                out_tuned = fused_sigmoid_gating_delta_rule_update(
                    **inputs,
                    intermediate_states_buffer=inter_tuned,
                    intermediate_state_indices=inter_indices,
                )
                with patch.object(
                    recurrent_module,
                    "_select_recurrent_launch_config",
                    return_value=(32, 1),
                ):
                    out_ref = fused_sigmoid_gating_delta_rule_update(
                        **inputs,
                        intermediate_states_buffer=inter_ref,
                        intermediate_state_indices=inter_indices,
                    )

                self.assertTrue(
                    torch.equal(out_tuned.view(torch.int16), out_ref.view(torch.int16))
                )
                self.assertTrue(
                    torch.equal(
                        inter_tuned.view(torch.int32), inter_ref.view(torch.int32)
                    )
                )

    def test_sm90_kda_verify_edge_cases_bit_exact(self):
        self._require_sm90()
        n, t, h, hv = 4, 6, 16, 16
        inputs = _make_inputs(n, t, h, hv, slots=12, extra_pad_tokens=4)
        # Non-minimal envelope-strided pools, negative source/dest slots, empty row,
        # and trailing graph-pad tokens.
        init_env = torch.randn(12, 2, hv, 128, 128, device="cuda", dtype=torch.float32)[
            :, 0
        ]
        inputs["initial_state_source"] = init_env
        inputs["initial_state_indices"][1] = -1
        # Row 2 has T=0 (empty), row 3 has T=3 (short) -> trailing pad tokens exist.
        inputs["cu_seqlens"] = torch.tensor(
            [0, 6, 12, 12, 15], device="cuda", dtype=torch.int32
        )
        inter_indices = torch.tensor([0, -1, 2, 3], device="cuda", dtype=torch.int32)

        inter_full_tuned = torch.full(
            (n, t + 1, hv, 128, 128), float("nan"), device="cuda", dtype=torch.float32
        )
        inter_full_ref = torch.full_like(inter_full_tuned, float("nan"))

        out_tuned = fused_sigmoid_gating_delta_rule_update(
            **inputs,
            intermediate_states_buffer=inter_full_tuned[:, :t],
            intermediate_state_indices=inter_indices,
        )
        with patch.object(
            recurrent_module, "_select_recurrent_launch_config", return_value=(32, 1)
        ):
            out_ref = fused_sigmoid_gating_delta_rule_update(
                **inputs,
                intermediate_states_buffer=inter_full_ref[:, :t],
                intermediate_state_indices=inter_indices,
            )

        self.assertTrue(torch.isfinite(out_tuned).all())
        self.assertFalse(out_tuned[:, 15:].any())
        self.assertTrue(
            torch.equal(out_tuned.view(torch.int16), out_ref.view(torch.int16))
        )
        self.assertTrue(
            torch.equal(
                inter_full_tuned.view(torch.int32), inter_full_ref.view(torch.int32)
            )
        )

    def test_sm90_kda_verify_tree_and_ring_bit_exact(self):
        self._require_sm90()
        n, t, h, hv, slots, ring_len = 3, 6, 12, 12, 12, 16
        inputs = _make_inputs(n, t, h, hv, slots=slots)

        # ReplaySSM ring verify path
        rings_base = dict(
            replayssm_rawv=torch.randn(
                slots, hv, ring_len, 128, device="cuda", dtype=torch.bfloat16
            ),
            replayssm_rawk=torch.randn(
                slots, h, ring_len, 128, device="cuda", dtype=torch.bfloat16
            ),
            replayssm_g=torch.randn(
                slots, hv, ring_len, 128, device="cuda", dtype=torch.float32
            ),
            replayssm_beta=torch.randn(
                slots, hv, ring_len, device="cuda", dtype=torch.float32
            ),
        )
        rings_tuned = {k: v.clone() for k, v in rings_base.items()}
        rings_ref = {k: v.clone() for k, v in rings_base.items()}

        out_tuned = fused_sigmoid_gating_delta_rule_update(
            **inputs, cache_ring=True, **rings_tuned
        )
        with patch.object(
            recurrent_module, "_select_recurrent_launch_config", return_value=(32, 1)
        ):
            out_ref = fused_sigmoid_gating_delta_rule_update(
                **inputs, cache_ring=True, **rings_ref
            )

        self.assertTrue(
            torch.equal(out_tuned.view(torch.int16), out_ref.view(torch.int16))
        )
        for name in rings_base:
            self.assertTrue(torch.equal(rings_tuned[name], rings_ref[name]), name)

        # Tree verify path (uses intermediate_states_buffer reads inside loop -> non-streaming)
        parent = torch.tensor(
            [[0, 0, 1, 1, 2, 3]] * n, device="cuda", dtype=torch.int32
        )
        inter_indices = torch.arange(n, device="cuda", dtype=torch.int32)
        inter_tuned = torch.zeros(
            (n, t, hv, 128, 128), device="cuda", dtype=torch.float32
        )
        inter_ref = torch.zeros_like(inter_tuned)
        out_tree_tuned = fused_sigmoid_gating_delta_rule_update(
            **inputs,
            intermediate_states_buffer=inter_tuned,
            intermediate_state_indices=inter_indices,
            retrieve_parent_token=parent,
        )
        with patch.object(
            recurrent_module, "_select_recurrent_launch_config", return_value=(32, 1)
        ):
            out_tree_ref = fused_sigmoid_gating_delta_rule_update(
                **inputs,
                intermediate_states_buffer=inter_ref,
                intermediate_state_indices=inter_indices,
                retrieve_parent_token=parent,
            )
        self.assertTrue(
            torch.equal(
                out_tree_tuned.view(torch.int16), out_tree_ref.view(torch.int16)
            )
        )
        self.assertTrue(
            torch.equal(inter_tuned.view(torch.int32), inter_ref.view(torch.int32))
        )

    def test_sm90_kda_verify_cuda_graph_replay(self):
        self._require_sm90()
        n, t, h, hv = 3, 6, 64, 64
        inputs = _make_inputs(n, t, h, hv)
        inter_indices = torch.arange(n, device="cuda", dtype=torch.int32)
        inter_graph = torch.empty(
            (n, t, hv, 128, 128), device="cuda", dtype=torch.float32
        )
        inter_ref = torch.empty_like(inter_graph)

        # Warmup outside capture.
        fused_sigmoid_gating_delta_rule_update(
            **inputs,
            intermediate_states_buffer=inter_graph,
            intermediate_state_indices=inter_indices,
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_graph = fused_sigmoid_gating_delta_rule_update(
                **inputs,
                intermediate_states_buffer=inter_graph,
                intermediate_state_indices=inter_indices,
            )

        for _ in range(3):
            inputs["q"].normal_(std=0.5)
            inputs["k"].normal_(std=0.5)
            inputs["v"].normal_(std=0.5)
            graph.replay()
            with patch.object(
                recurrent_module, "_select_recurrent_launch_config", return_value=(32, 1)
            ):
                out_ref = fused_sigmoid_gating_delta_rule_update(
                    **inputs,
                    intermediate_states_buffer=inter_ref,
                    intermediate_state_indices=inter_indices,
                )
            torch.cuda.synchronize()
            self.assertTrue(
                torch.equal(out_graph.view(torch.int16), out_ref.view(torch.int16))
            )
            self.assertTrue(
                torch.equal(inter_graph.view(torch.int32), inter_ref.view(torch.int32))
            )

    def test_fused_kda_conv_verify_sm90_matches_unfused_reference(self):
        self._require_sm90()
        torch.manual_seed(7)
        b, t, h, hv, k, v, w = 3, 6, 16, 16, 128, 128, 4
        dim = 2 * h * k + hv * v
        seq_len = b * t
        mixed = torch.randn(seq_len, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        conv_w = torch.randn(dim, w, device="cuda", dtype=torch.float32) * 0.3
        a = torch.randn(seq_len, hv * k, device="cuda", dtype=torch.bfloat16) * 0.5
        b_gate = torch.randn(seq_len, hv, device="cuda", dtype=torch.bfloat16)
        A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.5
        dt_bias = torch.randn(hv * k, device="cuda", dtype=torch.float32) * 0.5
        conv_pool = torch.randn(8, w - 1, dim, device="cuda", dtype=torch.bfloat16)
        ssm = torch.randn(8, hv, v, k, device="cuda", dtype=torch.float32) * 0.2
        win_ref = torch.zeros(8, t, w - 1, dim, device="cuda", dtype=torch.bfloat16)
        inter_ref = torch.zeros(8, t, hv, v, k, device="cuda", dtype=torch.float32)
        cache_indices = torch.arange(b, device="cuda", dtype=torch.int32)
        inter_indices = torch.arange(b, device="cuda", dtype=torch.int32)

        x3 = mixed.reshape(b, t, dim).transpose(1, 2)
        conv_out = causal_conv1d_update(
            x3,
            conv_pool.clone().transpose(-1, -2),
            conv_w,
            None,
            activation="silu",
            conv_state_indices=cache_indices,
            intermediate_conv_window=win_ref.transpose(-1, -2),
            intermediate_state_indices=inter_indices,
        )
        q, k_t, v_t = (
            conv_out.transpose(1, 2)
            .reshape(seq_len, dim)
            .split([h * k, h * k, hv * v], dim=-1)
        )
        cu = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * t
        o_ref = fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q.unflatten(-1, (h, k)).unsqueeze(0),
            k=k_t.unflatten(-1, (h, k)).unsqueeze(0),
            v=v_t.unflatten(-1, (hv, v)).unsqueeze(0),
            b=b_gate,
            initial_state_source=ssm.clone(),
            initial_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu,
            is_kda=True,
            disable_state_update=True,
            intermediate_states_buffer=inter_ref,
            intermediate_state_indices=inter_indices,
            cache_steps=t,
            lower_bound=-5.0,
        )

        # At num_warps=1, fused conv+gating+verify (SM90 BV=16) is bit-exact with unfused.
        win_fused = torch.zeros(8, t, w - 1, dim, device="cuda", dtype=torch.bfloat16)
        inter_fused = torch.zeros(8, t, hv, v, k, device="cuda", dtype=torch.float32)
        o_fused_w1 = fused_kda_conv_gating_verify(
            mixed_qkv=mixed,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state=conv_pool.clone().transpose(-1, -2),
            conv_state_indices=cache_indices,
            intermediate_conv_window=win_fused.transpose(-1, -2),
            intermediate_state_indices=inter_indices,
            a=a,
            b=b_gate,
            A_log=A_log,
            dt_bias=dt_bias,
            ssm_states=ssm.clone(),
            cache_indices=cache_indices,
            intermediate_states_buffer=inter_fused,
            scale=k**-0.5,
            T=t,
            num_q_heads=h,
            num_v_heads=hv,
            head_k_dim=k,
            head_v_dim=v,
            lower_bound=-5.0,
            num_warps=1,
        )
        self.assertTrue(torch.equal(o_fused_w1, o_ref))
        self.assertTrue(torch.equal(win_fused, win_ref))
        self.assertTrue(torch.equal(inter_fused, inter_ref))

        # At default num_warps (4), SM90 BV=16 must be bit-exact with baseline BV=4.
        win_bv16 = torch.zeros(8, t, w - 1, dim, device="cuda", dtype=torch.bfloat16)
        inter_bv16 = torch.zeros(8, t, hv, v, k, device="cuda", dtype=torch.float32)
        win_bv4 = torch.zeros_like(win_bv16)
        inter_bv4 = torch.zeros_like(inter_bv16)
        fused_dense_kwargs = dict(
            mixed_qkv=mixed,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state_indices=cache_indices,
            intermediate_state_indices=inter_indices,
            a=a,
            b=b_gate,
            A_log=A_log,
            dt_bias=dt_bias,
            cache_indices=cache_indices,
            scale=k**-0.5,
            T=t,
            num_q_heads=h,
            num_v_heads=hv,
            head_k_dim=k,
            head_v_dim=v,
            lower_bound=-5.0,
        )
        o_bv16 = fused_kda_conv_gating_verify(
            **fused_dense_kwargs,
            conv_state=conv_pool.clone().transpose(-1, -2),
            intermediate_conv_window=win_bv16.transpose(-1, -2),
            ssm_states=ssm.clone(),
            intermediate_states_buffer=inter_bv16,
        )
        with patch.object(
            conv_verify_module, "_select_conv_verify_block_v", return_value=4
        ):
            o_bv4 = fused_kda_conv_gating_verify(
                **fused_dense_kwargs,
                conv_state=conv_pool.clone().transpose(-1, -2),
                intermediate_conv_window=win_bv4.transpose(-1, -2),
                ssm_states=ssm.clone(),
                intermediate_states_buffer=inter_bv4,
            )
        self.assertTrue(torch.equal(o_bv16, o_bv4))
        self.assertTrue(torch.equal(win_bv16, win_bv4))
        self.assertTrue(torch.equal(inter_bv16, inter_bv4))

        # ReplaySSM ring path at B=4, HV=16 (B*HV=64 -> SM90 BV=32): bit-exact vs
        # baseline BV=4 at default num_warps, and ring bytes bit-exact vs unfused.
        b_ring = 4
        seq_ring = b_ring * t
        mixed_r = torch.randn(seq_ring, dim, device="cuda", dtype=torch.bfloat16) * 0.5
        a_r = torch.randn(seq_ring, hv * k, device="cuda", dtype=torch.bfloat16) * 0.5
        b_r = torch.randn(seq_ring, hv, device="cuda", dtype=torch.bfloat16)
        idx_r = torch.arange(b_ring, device="cuda", dtype=torch.int32)
        ring_len = 16
        rings_f = dict(
            replayssm_rawv=torch.zeros(8, hv, ring_len, v, device="cuda", dtype=torch.bfloat16),
            replayssm_rawk=torch.zeros(8, h, ring_len, k, device="cuda", dtype=torch.bfloat16),
            replayssm_g=torch.zeros(8, hv, ring_len, k, device="cuda", dtype=torch.float32),
            replayssm_beta=torch.zeros(8, hv, ring_len, device="cuda", dtype=torch.float32),
        )
        rings_bv4 = {name: val.clone() for name, val in rings_f.items()}
        rings_u = {name: val.clone() for name, val in rings_f.items()}
        win_rf = torch.zeros(8, t, w - 1, dim, device="cuda", dtype=torch.bfloat16)
        win_rbv4 = torch.zeros_like(win_rf)
        win_ru = torch.zeros_like(win_rf)
        ring_fused_kwargs = dict(
            mixed_qkv=mixed_r,
            conv_weight=conv_w,
            conv_bias=None,
            conv_state_indices=idx_r,
            intermediate_state_indices=idx_r,
            a=a_r,
            b=b_r,
            A_log=A_log,
            dt_bias=dt_bias,
            cache_indices=idx_r,
            intermediate_states_buffer=None,
            scale=k**-0.5,
            T=t,
            num_q_heads=h,
            num_v_heads=hv,
            head_k_dim=k,
            head_v_dim=v,
            lower_bound=-5.0,
            cache_ring=True,
        )
        o_rf = fused_kda_conv_gating_verify(
            **ring_fused_kwargs,
            conv_state=conv_pool.clone().transpose(-1, -2),
            intermediate_conv_window=win_rf.transpose(-1, -2),
            ssm_states=ssm.clone(),
            **rings_f,
        )
        with patch.object(
            conv_verify_module, "_select_conv_verify_block_v", return_value=4
        ):
            o_rbv4 = fused_kda_conv_gating_verify(
                **ring_fused_kwargs,
                conv_state=conv_pool.clone().transpose(-1, -2),
                intermediate_conv_window=win_rbv4.transpose(-1, -2),
                ssm_states=ssm.clone(),
                **rings_bv4,
            )
        self.assertTrue(torch.equal(o_rf, o_rbv4))
        self.assertTrue(torch.equal(win_rf, win_rbv4))
        for name in rings_f:
            self.assertTrue(torch.equal(rings_f[name], rings_bv4[name]), name)

        conv_out_r = causal_conv1d_update(
            mixed_r.reshape(b_ring, t, dim).transpose(1, 2),
            conv_pool.clone().transpose(-1, -2),
            conv_w,
            None,
            activation="silu",
            conv_state_indices=idx_r,
            intermediate_conv_window=win_ru.transpose(-1, -2),
            intermediate_state_indices=idx_r,
        )
        qr, kr, vr = (
            conv_out_r.transpose(1, 2)
            .reshape(seq_ring, dim)
            .split([h * k, h * k, hv * v], dim=-1)
        )
        cu_r = torch.arange(0, b_ring + 1, device="cuda", dtype=torch.int32) * t
        fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            a=a_r,
            dt_bias=dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=qr.unflatten(-1, (h, k)).unsqueeze(0),
            k=kr.unflatten(-1, (h, k)).unsqueeze(0),
            v=vr.unflatten(-1, (hv, v)).unsqueeze(0),
            b=b_r,
            initial_state_source=ssm.clone(),
            initial_state_indices=idx_r,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_r,
            is_kda=True,
            disable_state_update=True,
            cache_steps=t,
            lower_bound=-5.0,
            cache_ring=True,
            **rings_u,
        )
        self.assertTrue(torch.equal(win_rf, win_ru))
        for name in rings_f:
            self.assertTrue(torch.equal(rings_f[name], rings_u[name]), name)


if __name__ == "__main__":
    unittest.main()
