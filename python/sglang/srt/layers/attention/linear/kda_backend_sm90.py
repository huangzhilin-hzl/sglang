"""KDA chain spec-verify on SM90 in one CUDA JIT kernel (kda_verify_sm90)."""

from __future__ import annotations

from typing import Optional, Union

import torch

from sglang.kernels.ops.attention.linear.kda_verify_sm90 import (
    KdaVerifyOutputMode,
    kda_verify_sm90,
    supports_kda_verify_sm90,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.utils import print_info_once


def kda_chain_verify_sm90(
    layer: RadixLinearAttention,
    *,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    draft_token_num: int,
    conv_states: torch.Tensor,
    conv_state_indices: torch.Tensor,
    ssm_states: torch.Tensor,
    intermediate_state_cache: Optional[torch.Tensor],
    intermediate_conv_window_cache: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    retrieve_next_token: Optional[torch.Tensor],
    retrieve_next_sibling: Optional[torch.Tensor],
    retrieve_parent_token: Optional[torch.Tensor],
    ring_kwargs: dict,
) -> Optional[Union[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]]:
    """Return SM90 fused chain-verify output, or None if unsupported.

    When the model offers an output-norm handoff on ``layer``
    (``_k3_onorm_gate`` + ``_kda_verify_onorm_weight`` or
    ``_k3_fused_decode_args``), folds sigmoid-gated RMSNorm -- and optionally
    block-128 FP8 quantization when ``_kda_verify_fp8_scale_layout`` is set --
    into the same kernel and marks ``_k3_onorm_consumed`` (and
    ``_kda_verify_fp8_consumed``) on ``layer``.
    """
    if (
        retrieve_next_token is not None
        or retrieve_next_sibling is not None
        or retrieve_parent_token is not None
        or not isinstance(layer.conv_weights, torch.Tensor)
        or not isinstance(layer.A_log, torch.Tensor)
        or not isinstance(layer.dt_bias, torch.Tensor)
    ):
        return None

    conv_state_view = conv_states.transpose(-1, -2)
    inter_conv_view = (
        intermediate_conv_window_cache.transpose(-1, -2)
        if intermediate_conv_window_cache is not None
        else None
    )

    onorm_gate = getattr(layer, "_k3_onorm_gate", None)
    onorm_weight = getattr(layer, "_kda_verify_onorm_weight", None)
    onorm_eps = getattr(layer, "_kda_verify_onorm_eps", None)
    if onorm_gate is not None and onorm_weight is None:
        fused_static = getattr(layer, "_k3_fused_decode_args", None)
        if fused_static is not None:
            onorm_weight = fused_static[5]
            onorm_eps = fused_static[6]

    fp8_layout = getattr(layer, "_kda_verify_fp8_scale_layout", None)
    if onorm_gate is not None and onorm_weight is not None and onorm_eps is not None:
        if fp8_layout in ("row_major", "col_major_tma"):
            output_mode = KdaVerifyOutputMode.GATED_RMSNORM_FP8
        else:
            output_mode = KdaVerifyOutputMode.GATED_RMSNORM_BF16
    else:
        output_mode = KdaVerifyOutputMode.RAW_BF16
        onorm_gate = None
        onorm_weight = None
        onorm_eps = 1e-5

    cache_ring = bool(ring_kwargs.get("cache_ring", False))
    replayssm_rawv = ring_kwargs.get("replayssm_rawv")
    replayssm_rawk = ring_kwargs.get("replayssm_rawk")
    replayssm_g = ring_kwargs.get("replayssm_g")
    replayssm_beta = ring_kwargs.get("replayssm_beta")
    ring_indices = ring_kwargs.get("ring_indices")

    if not supports_kda_verify_sm90(
        mixed_qkv=mixed_qkv,
        conv_weight=layer.conv_weights,
        conv_bias=layer.bias,
        conv_state=conv_state_view,
        conv_state_indices=conv_state_indices,
        intermediate_conv_window=inter_conv_view,
        intermediate_state_indices=intermediate_state_indices,
        a=a,
        b=b,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        ssm_states=ssm_states,
        cache_indices=conv_state_indices,
        intermediate_states_buffer=intermediate_state_cache,
        T=draft_token_num,
        num_q_heads=layer.num_q_heads,
        num_v_heads=layer.num_v_heads,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        use_qk_l2norm_in_kernel=True,
        cache_ring=cache_ring,
        replayssm_rawv=replayssm_rawv,
        replayssm_rawk=replayssm_rawk,
        replayssm_g=replayssm_g,
        replayssm_beta=replayssm_beta,
        ring_indices=ring_indices,
        norm_gate=onorm_gate,
        o_norm_weight=onorm_weight,
        output_mode=output_mode,
    ):
        return None

    print_info_once(
        f"KDA chain verify: SM90 CUDA JIT kernel, T={draft_token_num}, "
        f"mode={output_mode.name}"
    )
    out = kda_verify_sm90(
        mixed_qkv=mixed_qkv,
        conv_weight=layer.conv_weights,
        conv_bias=layer.bias,
        conv_state=conv_state_view,
        conv_state_indices=conv_state_indices,
        intermediate_conv_window=inter_conv_view,
        intermediate_state_indices=intermediate_state_indices,
        a=a,
        b=b,
        A_log=layer.A_log,
        dt_bias=layer.dt_bias,
        ssm_states=ssm_states,
        cache_indices=conv_state_indices,
        intermediate_states_buffer=intermediate_state_cache,
        scale=layer.head_k_dim**-0.5,
        T=draft_token_num,
        num_q_heads=layer.num_q_heads,
        num_v_heads=layer.num_v_heads,
        head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim,
        lower_bound=layer.lower_bound,
        cache_ring=cache_ring,
        replayssm_rawv=replayssm_rawv,
        replayssm_rawk=replayssm_rawk,
        replayssm_g=replayssm_g,
        replayssm_beta=replayssm_beta,
        ring_indices=ring_indices,
        norm_gate=onorm_gate,
        o_norm_weight=onorm_weight,
        o_norm_eps=float(onorm_eps),
        output_mode=output_mode,
        scale_column_major_tma_aligned=(fp8_layout == "col_major_tma"),
    )
    if output_mode != KdaVerifyOutputMode.RAW_BF16:
        layer._k3_onorm_consumed = True
    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8:
        layer._kda_verify_fp8_consumed = True
    return out
