# SPDX-License-Identifier: Apache-2.0
"""Direct vocabulary gathers for the static Ergo DSpark graphs."""

from __future__ import annotations

import logging

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec

logger = logging.getLogger(__name__)


class ErgoGraphLogitsGather:
    """One stable buffer per graph producer, borrowed until its next invocation."""

    @classmethod
    def create(cls, *, draft: bool) -> ErgoGraphLogitsGather | None:
        parallel = get_parallel()
        spec = get_spec()
        if (
            spec.speculative_algorithm != "DSPARK"
            or spec.speculative_num_draft_tokens != 9
            or envs.SGLANG_RAGGED_VERIFY_MODE.get() != "static"
            or parallel.tp_size != 8
            or parallel.pp_size != 1
            or parallel.attn_dp_enabled
            or parallel.attn_tp_size != 8
            or parallel.lm_head_vp_size > 1
            or parallel.nnodes != 1
            or torch.version.hip
        ):
            return None
        return cls(draft=draft)

    def __init__(self, *, draft: bool):
        self.dtype = torch.bfloat16 if draft else torch.float32
        self.width = 8 if draft else 9
        self.max_rows = 64 * self.width
        self.gatherer = None
        self.initialized = False

    @torch.inference_mode(False)
    def _prepare(self, local: torch.Tensor) -> None:
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            is_multicast_supported,
        )

        self.initialized = True
        # The decode buckets are finalized by the time graph warmup runs.
        config = get_exec().graph.cuda_graph_config
        if config is None or config.decode.backend != Backend.FULL:
            return
        buckets = config.decode.bs or ()
        self.max_rows = self.width * max((bs for bs in buckets if bs <= 64), default=0)
        if not self.max_rows:
            return
        group = get_parallel().tp_group

        def agree(ready):
            vote = torch.tensor(int(ready), device="cpu", dtype=torch.int32)
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
            return bool(vote.item())

        if not agree(current_arch().is_sm(10, 3)) or not is_multicast_supported(
            group.cpu_group, local.device
        ):
            return
        gatherer = MultimemAllGatherer(max_tokens=self.max_rows, skip_entry_sync=False)
        ready = gatherer.prebuild(
            hidden_size=local.shape[1] * (local.element_size() // 2),
            dtype=torch.bfloat16,
        )
        # A successful probe does not guarantee that the larger mapping works
        # on every rank. Pick the fallback collectively before recording a graph.
        if agree(ready):
            self.gatherer = gatherer
            self.group = group
            if group.rank_in_group == 0:
                logger.info(
                    "Ergo DSpark %s multicast logits enabled for up to %d rows",
                    "draft" if self.dtype == torch.bfloat16 else "target",
                    self.max_rows,
                )

    def try_gather(self, local: torch.Tensor) -> torch.Tensor | None:
        if (
            not local.is_cuda
            or local.dtype != self.dtype
            or local.ndim != 2
            or local.shape[1] != 32768
            or not 0 < local.shape[0] <= self.max_rows
            or local.shape[0] % self.width
            or torch.compiler.is_compiling()
            or not get_is_capture_mode()
        ):
            return None
        if not self.initialized:
            if torch.cuda.is_current_stream_capturing():
                return None
            self._prepare(local)
        if (
            self.gatherer is None
            or local.shape[0] > self.max_rows
            or get_parallel().tp_group is not self.group
        ):
            return None
        return self._gather_words(local)

    def _gather_words(self, local):
        # Normalize layout locally so all peers launch the same collective.
        if not local.is_contiguous() or local.data_ptr() % 16:
            local = local.clone(memory_format=torch.contiguous_format)
        # The kernel copies whole 128-bit vectors. View FP32 as pairs of
        # 16-bit words, preserving every bit including nonfinite payloads.
        return self.gatherer(local.view(torch.bfloat16)).view(self.dtype)
