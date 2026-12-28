# SPDX-License-Identifier: Apache-2.0
"""Shard the static Ergo Markov walk while keeping dense verification."""

from __future__ import annotations

import logging
from copy import copy

import torch

from sglang.kernels.ops.speculative.dspark.markov_sample import _BLOCK
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
)
from sglang.srt.distributed.device_communicators.vocab_gather import VocabGather
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.dspark import DSparkDraftMixin, VanillaMarkov, VocabShard
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

logger = logging.getLogger(__name__)

_TP = 8
_WIDTH = 32768
_VOCAB = _TP * _WIDTH
_GAMMA = 8
# Only use shapes checked against the dense walk. Intersect this list with
# the actual graph sizes on every rank before allocating shared buffers.
_BUCKETS = (*range(1, 9), *range(10, 33, 2), *range(40, 65, 4))
_PARTS = 32


class _ProposalGather(VocabGather):
    def __init__(self, full, partial):
        self.full = full
        self.partial = partial

    def __call__(self, local: torch.Tensor) -> torch.Tensor:
        return self.full(local)

    def gather_stacked(self, local: torch.Tensor) -> torch.Tensor:
        # Each partial is an FP32 score and a global token ID carried as raw
        # bits. Flattening the whole rank into one row keeps rank-major order.
        rows, width = local.shape
        assert width == 2 * _PARTS and local.dtype == torch.float32
        words = local.view(torch.bfloat16).view(1, -1)
        return self.partial(words).view(torch.float32).view(_TP * rows, width)


def _compatible(sampler, group):
    model = sampler.model
    head = model.markov_head
    lm = model.lm_head
    start = group.rank_in_group * _WIDTH
    return (
        getattr(type(model), "compute_base_logits", None)
        is DSparkDraftMixin.compute_base_logits
        and sampler.gamma == _GAMMA
        and sampler.sample_from_anchor
        and not sampler.greedy_draft
        and not sampler.sharded_accept
        and sampler._markov_walker is None
        and not sampler._tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT)
        and get_spec().speculative_use_block_verification
        and get_spec().speculative_dspark_lm_head_dtype is None
        and _BLOCK * _PARTS == _WIDTH
        and type(head) is VanillaMarkov
        and head.vocab_shard is None
        and head._w2_rows is None
        and head.bias_quant_dtype is None
        and head.step_logits_activation is None
        and head.step_softcap is None
        and head.step_vocab_limit is None
        and head.markov_rank == 256
        and head.vocab_size == _VOCAB
        and lm.tp_size == group.world_size == _TP
        and lm.tp_group is group
        and not lm.use_attn_tp_group
        and lm.org_vocab_size == lm.num_embeddings_padded == _VOCAB
        and lm.num_embeddings_per_partition == _WIDTH
        and lm.shard_indices.org_vocab_start_index == start
        and lm.shard_indices.org_vocab_end_index == start + _WIDTH
        and lm.weight.shape[0] == _WIDTH
        and lm.weight.is_cuda
        and lm.weight.dtype == torch.bfloat16
        and not should_apply_lm_head_quant_method(lm, lm.quant_method)
        and all(
            w.shape == (_VOCAB, 256)
            and w.device == lm.weight.device
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            for w in (head.markov_w1.weight, head.markov_w2.weight)
        )
    )


class ErgoShardedProposal:
    """The sampler owns the shard view and scratch. The model stays unsharded."""

    @classmethod
    @torch.inference_mode(False)
    def create(cls, sampler):
        # The model constructs this only for static, single-node Ergo TP8.
        # Resolve everything during sampler setup, before graph capture.
        model = sampler.model
        full = model._ergo_draft_gather
        group = get_parallel().tp_group
        config = get_exec().graph.cuda_graph_config

        def agree(ready):
            vote = torch.tensor(ready, dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
            )
            return vote

        sizes = ()
        if config is not None and config.decode.backend == Backend.FULL:
            sizes = config.decode.bs or ()
        # All ranks must agree on both the partial workspace and whether the
        # full mapping still needs collective setup.
        # Each shard must use the same Philox key. Reduce the key and its
        # negative together to check both extremes without another collective.
        key = sampler._noise.key
        ready, cold, warm, min_key, neg_max_key, *supported = agree(
            [
                _compatible(sampler, group),
                not full.initialized,
                full.initialized,
                key,
                -key,
                *(bs in sizes and bs <= sampler.max_bs for bs in _BUCKETS),
            ]
        ).tolist()
        buckets = tuple(bs for bs, ok in zip(_BUCKETS, supported) if ok)
        if not ready or not (cold or warm) or min_key != -neg_max_key or not buckets:
            return None
        weight = model.lm_head.weight
        if cold:
            full._prepare(weight.new_empty((0, _WIDTH)))
        if not agree(
            full.gatherer is not None
            and full.group is group
            and full.max_rows >= max(buckets) * _GAMMA
        ):
            return None
        # A different symmetric buffer protects partial winners from the
        # full-logit collective. Both have entry barriers on every reuse.
        partial = MultimemAllGatherer(max_tokens=1, skip_entry_sync=False)
        if not agree(
            partial.prebuild(
                hidden_size=max(buckets) * _PARTS * 4, dtype=torch.bfloat16
            )
        ):
            return None
        if group.rank_in_group == 0:
            logger.info(
                "Ergo DSpark sharded proposal enabled for graph batches %s", buckets
            )
        return cls(
            model.markov_head, group, buckets, _ProposalGather(full.gatherer, partial)
        )

    def __init__(self, head, group, buckets, gather):
        self.group = group
        self.buckets = buckets
        self.gather = gather
        width = head.vocab_size // _TP
        self.scratch = head.markov_w2.weight.new_empty((max(buckets), _GAMMA, width))
        # Share the actual W1 and W2 modules, including in-place weight updates.
        self.head = copy(head)
        start = group.rank_in_group * width
        self.head._w2_rows = slice(start, start + width)
        self.head.vocab_shard = VocabShard(start=start, width=width, gather=gather)

    def supports(self, bs):
        return (
            bs in self.buckets
            and not torch.compiler.is_compiling()
            and get_is_capture_mode()
            and get_parallel().tp_group is self.group
        )

    def finish(self, step_logits):
        # Verification can outlive the borrowed multicast output. Keep the
        # original (possibly already captured) dense buffer and write into it.
        local = self.scratch[: len(step_logits)].flatten(0, 1)
        step_logits.copy_(self.gather(local).view_as(step_logits))
