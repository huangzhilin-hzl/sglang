"""Fused SM90 CUDA JIT KDA chain spec-verify kernel.

Fuses in a single launch on Hopper (SM90):
  1. causal_conv1d_update (width 4, optional bias, read-only conv_state,
     streaming intermediate_conv_window write)
  2. Q/K L2 norm + gated delta-rule T-step recurrence (safe-gate lower_bound
     or standard softplus) with permuted 8-row warp register reduction
  3. optional ReplaySSM ring writes or per-step intermediate SSM snapshots
     via streaming (.cs) global stores
  4. optional in-register sigmoid-gated RMSNorm (+ block-128 FP8 E4M3 quant)
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_KDA_HEAD_DIM = 128
_KDA_CONV_WIDTH = 4


class KdaVerifyStateMode(Enum):
    """Mirrors ``sglang::KdaVerifyStateMode`` in ``attention/kda_verify_sm90.cuh``."""

    NONE = "NONE"
    SNAPSHOT = "SNAPSHOT"
    RING = "RING"


class KdaVerifyOutputMode(Enum):
    """Mirrors ``sglang::KdaVerifyOutputMode`` in ``attention/kda_verify_sm90.cuh``."""

    RAW_BF16 = "RAW_BF16"
    GATED_RMSNORM_BF16 = "GATED_RMSNORM_BF16"
    GATED_RMSNORM_FP8 = "GATED_RMSNORM_FP8"


def _view_2d_no_copy(t: torch.Tensor, rows: int, cols: int) -> Optional[torch.Tensor]:
    try:
        return t.view(rows, cols)
    except RuntimeError:
        return None


@lru_cache(maxsize=None)
def _sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


def _select_num_warps(batch_size: int, num_v_heads: int, device: torch.device) -> int:
    """Choose CTA warp count (8 or 16) for SM90 KDA verify.

    When the grid fits in a single wave (B * HV <= SM count, e.g. B=1 on
    GLM-5.3 TP8 or small TP4 batches), 16 warps cover all 128 V rows in one
    pass without reloading s_q/s_k/s_eg. At multi-wave CTA counts, 8 warps
    run at 3 CTAs/SM (768 threads/SM vs 512 threads/SM for 16 warps).
    """
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    return 16 if batch_size * num_v_heads <= _sm_count(dev_idx) else 8


@cache_once
def _jit_module(
    t: int,
    num_warps: int,
    conv_w_dtype: torch.dtype,
    use_lower_bound: bool,
    state_mode: KdaVerifyStateMode,
    output_mode: KdaVerifyOutputMode,
    use_pdl: bool,
) -> Module:
    if not 2 <= t <= 8:
        raise ValueError(f"kda_verify_sm90 supports 2 <= T <= 8, got {t}")
    if num_warps not in (8, 16):
        raise ValueError(
            f"kda_verify_sm90 supports num_warps in (8, 16), got {num_warps}"
        )
    if conv_w_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            f"kda_verify_sm90 supports float32/bfloat16 conv weights, got {conv_w_dtype}"
        )
    args = make_cpp_args(
        t,
        num_warps,
        conv_w_dtype,
        use_lower_bound,
        state_mode.name,
        output_mode.name,
        use_pdl,
    )
    return load_jit(
        "kda_verify_sm90",
        *args,
        cuda_files=["attention/kda_verify_sm90.cuh"],
        cuda_wrappers=[("run", f"KdaVerifySm90Kernel<{args}>::run")],
    )


def supports_kda_verify_sm90(
    *,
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
    T: int,
    num_q_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    use_qk_l2norm_in_kernel: bool = True,
    cache_ring: bool = False,
    replayssm_rawv: Optional[torch.Tensor] = None,
    replayssm_rawk: Optional[torch.Tensor] = None,
    replayssm_g: Optional[torch.Tensor] = None,
    replayssm_beta: Optional[torch.Tensor] = None,
    ring_indices: Optional[torch.Tensor] = None,
    norm_gate: Optional[torch.Tensor] = None,
    o_norm_weight: Optional[torch.Tensor] = None,
    output_mode: KdaVerifyOutputMode = KdaVerifyOutputMode.RAW_BF16,
) -> bool:
    """Return whether the SM90 JIT KDA verify kernel covers this call."""
    if not mixed_qkv.is_cuda or not current_arch().is_sm(9):
        return False
    if not use_qk_l2norm_in_kernel:
        return False
    if head_k_dim != _KDA_HEAD_DIM or head_v_dim != _KDA_HEAD_DIM:
        return False
    if num_q_heads <= 0 or num_v_heads <= 0 or (num_v_heads % num_q_heads != 0):
        return False
    if not 2 <= T <= 8:
        return False
    if mixed_qkv.ndim != 2 or mixed_qkv.shape[0] % T != 0:
        return False
    seq_len, dim = mixed_qkv.shape
    batch_size = seq_len // T
    expected_dim = (2 * num_q_heads + num_v_heads) * _KDA_HEAD_DIM
    if dim != expected_dim:
        return False
    if (
        mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.stride(-1) != 1
        or mixed_qkv.stride(0) % 4 != 0
        or mixed_qkv.data_ptr() % 8 != 0
    ):
        return False
    if (
        conv_weight.ndim != 2
        or conv_weight.shape != (dim, _KDA_CONV_WIDTH)
        or conv_weight.stride(1) != 1
        or conv_weight.stride(0) % 4 != 0
        or conv_weight.dtype not in (torch.float32, torch.bfloat16)
        or conv_weight.data_ptr() % (conv_weight.element_size() * 4) != 0
    ):
        return False
    if conv_bias is not None and (
        conv_bias.ndim != 1
        or conv_bias.shape[0] != dim
        or not conv_bias.is_contiguous()
        or conv_bias.dtype != conv_weight.dtype
        or conv_bias.data_ptr() % (conv_bias.element_size() * 4) != 0
    ):
        return False
    if (
        conv_state.ndim != 3
        or conv_state.shape[1:] != (dim, _KDA_CONV_WIDTH - 1)
        or conv_state.dtype != torch.bfloat16
        or conv_state.stride(1) != 1
        or conv_state.stride(0) % 4 != 0
        or conv_state.stride(2) % 4 != 0
        or conv_state.data_ptr() % 8 != 0
    ):
        return False
    if (
        conv_state_indices.shape != (batch_size,)
        or conv_state_indices.dtype != torch.int32
        or not conv_state_indices.is_contiguous()
        or cache_indices.shape != (batch_size,)
        or cache_indices.dtype != torch.int32
        or not cache_indices.is_contiguous()
    ):
        return False
    if intermediate_conv_window is not None:
        if (
            intermediate_state_indices is None
            or intermediate_conv_window.ndim != 4
            or intermediate_conv_window.shape[1] < T
            or intermediate_conv_window.shape[2:] != (dim, _KDA_CONV_WIDTH - 1)
            or intermediate_conv_window.dtype != torch.bfloat16
            or intermediate_conv_window.stride(2) != 1
            or intermediate_conv_window.stride(0) % 4 != 0
            or intermediate_conv_window.stride(1) % 4 != 0
            or intermediate_conv_window.stride(3) % 4 != 0
            or intermediate_conv_window.data_ptr() % 8 != 0
        ):
            return False
    if intermediate_state_indices is not None and (
        intermediate_state_indices.shape != (batch_size,)
        or intermediate_state_indices.dtype != torch.int32
        or not intermediate_state_indices.is_contiguous()
    ):
        return False
    a2 = _view_2d_no_copy(a, seq_len, num_v_heads * _KDA_HEAD_DIM)
    b2 = _view_2d_no_copy(b, seq_len, num_v_heads)
    if a2 is None or b2 is None:
        return False
    if (
        a2.dtype != torch.bfloat16
        or a2.stride(-1) != 1
        or a2.stride(0) % 4 != 0
        or a2.data_ptr() % 8 != 0
        or b2.dtype != torch.bfloat16
        or b2.stride(-1) != 1
    ):
        return False
    a_log_flat = _view_2d_no_copy(A_log, 1, num_v_heads)
    dt_bias_flat = _view_2d_no_copy(dt_bias, 1, num_v_heads * _KDA_HEAD_DIM)
    if a_log_flat is None or dt_bias_flat is None:
        return False
    a_log_flat = a_log_flat.squeeze(0)
    dt_bias_flat = dt_bias_flat.squeeze(0)
    if (
        a_log_flat.dtype != torch.float32
        or not a_log_flat.is_contiguous()
        or dt_bias_flat.dtype != torch.float32
        or not dt_bias_flat.is_contiguous()
        or dt_bias_flat.data_ptr() % 16 != 0
    ):
        return False
    if (
        ssm_states.ndim != 4
        or ssm_states.shape[1:] != (num_v_heads, _KDA_HEAD_DIM, _KDA_HEAD_DIM)
        or ssm_states.dtype != torch.float32
        or ssm_states.stride()[1:] != (_KDA_HEAD_DIM * _KDA_HEAD_DIM, _KDA_HEAD_DIM, 1)
        or ssm_states.stride(0) % 4 != 0
        or ssm_states.data_ptr() % 16 != 0
    ):
        return False
    if cache_ring and intermediate_states_buffer is not None:
        return False
    if intermediate_states_buffer is not None:
        if (
            intermediate_state_indices is None
            or intermediate_states_buffer.ndim != 5
            or intermediate_states_buffer.shape[1] < T
            or intermediate_states_buffer.shape[2:]
            != (num_v_heads, _KDA_HEAD_DIM, _KDA_HEAD_DIM)
            or intermediate_states_buffer.dtype != torch.float32
            or intermediate_states_buffer.stride()[2:]
            != (_KDA_HEAD_DIM * _KDA_HEAD_DIM, _KDA_HEAD_DIM, 1)
            or intermediate_states_buffer.stride(0) % 4 != 0
            or intermediate_states_buffer.stride(1) % 4 != 0
            or intermediate_states_buffer.data_ptr() % 16 != 0
        ):
            return False
    if cache_ring:
        if (
            replayssm_rawv is None
            or replayssm_rawk is None
            or replayssm_g is None
            or replayssm_beta is None
        ):
            return False
        ring_len = replayssm_rawv.shape[-2]
        if (
            ring_len < T
            or replayssm_rawv.ndim != 4
            or replayssm_rawk.ndim != 4
            or replayssm_g.ndim != 4
            or replayssm_beta.ndim != 3
            or replayssm_rawv.shape[1:] != (num_v_heads, ring_len, _KDA_HEAD_DIM)
            or replayssm_rawk.shape[1:] != (num_q_heads, ring_len, _KDA_HEAD_DIM)
            or replayssm_g.shape[1:] != (num_v_heads, ring_len, _KDA_HEAD_DIM)
            or replayssm_beta.shape[1:] != (num_v_heads, ring_len)
            or replayssm_rawv.dtype != torch.bfloat16
            or replayssm_rawk.dtype != torch.bfloat16
            or replayssm_g.dtype != torch.float32
            or replayssm_beta.dtype != torch.float32
            or replayssm_rawv.stride()[1:]
            != (ring_len * _KDA_HEAD_DIM, _KDA_HEAD_DIM, 1)
            or replayssm_rawk.stride()[1:]
            != (ring_len * _KDA_HEAD_DIM, _KDA_HEAD_DIM, 1)
            or replayssm_g.stride()[1:] != (ring_len * _KDA_HEAD_DIM, _KDA_HEAD_DIM, 1)
            or replayssm_beta.stride()[1:] != (ring_len, 1)
            or replayssm_rawv.stride(0) % 4 != 0
            or replayssm_rawk.stride(0) % 4 != 0
            or replayssm_g.stride(0) % 4 != 0
            or replayssm_rawv.data_ptr() % 8 != 0
            or replayssm_rawk.data_ptr() % 8 != 0
            or replayssm_g.data_ptr() % 16 != 0
        ):
            return False
        if ring_indices is not None and (
            ring_indices.shape != (batch_size,)
            or ring_indices.dtype != torch.int32
            or not ring_indices.is_contiguous()
        ):
            return False
    if output_mode != KdaVerifyOutputMode.RAW_BF16:
        if norm_gate is None or o_norm_weight is None:
            return False
        if norm_gate.ndim == 2:
            if (
                norm_gate.shape != (seq_len, num_v_heads * _KDA_HEAD_DIM)
                or norm_gate.stride(-1) != 1
            ):
                return False
            gate_3d = norm_gate.view(seq_len, num_v_heads, _KDA_HEAD_DIM)
        elif norm_gate.ndim == 3:
            if norm_gate.shape != (seq_len, num_v_heads, _KDA_HEAD_DIM):
                return False
            gate_3d = norm_gate
        else:
            return False
        if (
            gate_3d.dtype != torch.bfloat16
            or gate_3d.stride(-1) != 1
            or gate_3d.stride(0) % 4 != 0
            or gate_3d.stride(1) % 4 != 0
            or gate_3d.data_ptr() % 8 != 0
        ):
            return False
        if (
            o_norm_weight.shape != (_KDA_HEAD_DIM,)
            or not o_norm_weight.is_contiguous()
            or o_norm_weight.dtype not in (torch.bfloat16, torch.float32)
            or o_norm_weight.data_ptr() % (o_norm_weight.element_size() * 4) != 0
        ):
            return False
    dev = mixed_qkv.device
    for tensor in (
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        intermediate_states_buffer,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ring_indices,
        norm_gate,
        o_norm_weight,
    ):
        if tensor is not None and tensor.device != dev:
            return False
    return True


def kda_verify_sm90(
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
    """Run the fused SM90 KDA chain-verify CUDA kernel.

    Returns:
        - ``[1, seq_len, HV, V]`` BF16 tensor for ``RAW_BF16`` and
          ``GATED_RMSNORM_BF16``.
        - ``(out_q, out_scale)`` with ``out_q`` of shape ``[seq_len, HV * V]``
          (``float8_e4m3fn``) and ``out_scale`` of shape ``[seq_len, HV]``
          (``float32``) for ``GATED_RMSNORM_FP8``.
    """
    if not use_qk_l2norm_in_kernel:
        raise ValueError("kda_verify_sm90 requires use_qk_l2norm_in_kernel=True")
    if head_k_dim != _KDA_HEAD_DIM or head_v_dim != _KDA_HEAD_DIM:
        raise ValueError(
            f"kda_verify_sm90 requires K=V=128, got K={head_k_dim}, V={head_v_dim}"
        )

    seq_len = mixed_qkv.shape[0]
    batch_size = seq_len // T
    if cache_ring:
        if intermediate_states_buffer is not None:
            raise ValueError(
                "kda_verify_sm90: cache_ring=True cannot be combined with "
                "intermediate_states_buffer"
            )
        if replayssm_rawv is None or replayssm_rawv.shape[-2] < T:
            raise ValueError(f"kda_verify_sm90: ReplaySSM ring length must be >= T={T}")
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
    a2 = a.reshape(seq_len, num_v_heads * _KDA_HEAD_DIM)
    b2 = b.reshape(seq_len, num_v_heads)
    a_log_flat = A_log.reshape(-1)
    dt_bias_flat = dt_bias.reshape(-1)

    gate_3d: Optional[torch.Tensor] = None
    if output_mode != KdaVerifyOutputMode.RAW_BF16:
        assert norm_gate is not None and o_norm_weight is not None
        gate_3d = (
            norm_gate.view(seq_len, num_v_heads, _KDA_HEAD_DIM)
            if norm_gate.ndim == 2
            else norm_gate
        )

    o: Optional[torch.Tensor] = None
    out_q: Optional[torch.Tensor] = None
    out_scale: Optional[torch.Tensor] = None
    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8:
        out_q = torch.empty(
            (seq_len, num_v_heads * _KDA_HEAD_DIM),
            dtype=torch.float8_e4m3fn,
            device=mixed_qkv.device,
        )
        if scale_column_major_tma_aligned:
            aligned_m = (seq_len + 3) // 4 * 4
            out_scale = torch.empty(
                (num_v_heads, aligned_m),
                dtype=torch.float32,
                device=mixed_qkv.device,
            ).transpose(-1, -2)[:seq_len, :]
        else:
            out_scale = torch.empty(
                (seq_len, num_v_heads),
                dtype=torch.float32,
                device=mixed_qkv.device,
            )
    else:
        o = torch.empty(
            (seq_len, num_v_heads, _KDA_HEAD_DIM),
            dtype=torch.bfloat16,
            device=mixed_qkv.device,
        )

    module = _jit_module(
        T,
        warps,
        conv_weight.dtype,
        lower_bound is not None,
        state_mode,
        output_mode,
        is_arch_support_pdl(),
    )
    module.run(
        mixed_qkv,
        conv_weight,
        conv_bias,
        conv_state,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        a2,
        b2,
        a_log_flat,
        dt_bias_flat,
        ssm_states,
        cache_indices,
        intermediate_states_buffer,
        replayssm_rawv,
        replayssm_rawk,
        replayssm_g,
        replayssm_beta,
        ring_indices,
        gate_3d,
        o_norm_weight,
        o,
        out_q,
        out_scale,
        num_q_heads,
        num_v_heads,
        float(scale),
        float(lower_bound) if lower_bound is not None else 0.0,
        float(softplus_beta),
        float(softplus_threshold),
        float(o_norm_eps),
    )
    if output_mode == KdaVerifyOutputMode.GATED_RMSNORM_FP8:
        assert out_q is not None and out_scale is not None
        return out_q, out_scale
    assert o is not None
    return o.view(1, seq_len, num_v_heads, _KDA_HEAD_DIM)
