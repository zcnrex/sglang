"""Runtime workspace ownership for Blackwell (SM100/SM103) QSA FP8 sparse decode."""

from __future__ import annotations

from typing import Optional

import torch

from sglang.kernels.ops.attention.qsa_fp8_decode_sm100 import max_partials_for_rows


def _normalize_device(device: torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class QSAFP8DecodeWorkspace:
    """CUDA-graph-safe static workspace for Blackwell FP8-KV sparse decode."""

    def __init__(
        self,
        max_rows: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_slot_cols: int,
        device: torch.device,
    ) -> None:
        self.max_rows = max(1, max_rows)
        self.max_slot_cols = max_slot_cols
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        max_partials = max_partials_for_rows(self.max_rows, num_kv_heads, max_slot_cols)
        self.slots = torch.empty(
            (self.max_rows, max_slot_cols), dtype=torch.int32, device=device
        )
        self.valid_counts = torch.empty(
            (self.max_rows,), dtype=torch.int32, device=device
        )
        self.partial_output: Optional[torch.Tensor] = (
            torch.empty(
                (max_partials, num_q_heads, head_dim),
                dtype=torch.float32,
                device=device,
            )
            if max_partials > 0
            else None
        )
        self.partial_lse: Optional[torch.Tensor] = (
            torch.empty((max_partials, num_q_heads), dtype=torch.float32, device=device)
            if max_partials > 0
            else None
        )

    def fits(
        self,
        num_rows: int,
        slot_cols: int,
        num_splits: int,
        *,
        num_q_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> bool:
        if num_q_heads is not None and num_q_heads != self.num_q_heads:
            return False
        if head_dim is not None and head_dim != self.head_dim:
            return False
        if device is not None and _normalize_device(device) != self.slots.device:
            return False
        partials_ok = num_splits <= 1 or (
            self.partial_lse is not None
            and num_rows * num_splits <= self.partial_lse.shape[0]
        )
        return (
            num_rows <= self.max_rows
            and slot_cols <= self.max_slot_cols
            and partials_ok
        )


__all__ = ["QSAFP8DecodeWorkspace"]
