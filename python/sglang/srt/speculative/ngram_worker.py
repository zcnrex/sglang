import logging
from typing import List, Optional

import numpy as np
import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.reconstruct_tree import (
    reconstruct_indices_from_tree_mask_func,
)
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.req_time_stats import set_time_batch
from sglang.srt.runtime_context import (
    get_device,
    get_schedule,
    get_spec,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker, EagleDraftWorkerBase
from sglang.srt.speculative.cpp_ngram.ngram_corpus import NgramCorpus
from sglang.srt.speculative.eagle_worker_common import (
    accept_draft_tree,
    bind_eagle_runtime_hooks,
)
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.srt.speculative.spec_utils import (
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    prepare_mamba_track_for_verify,
    record_stream_for_v2_verify,
)
from sglang.srt.utils import is_cpu, is_npu

_is_cpu = is_cpu()
_is_npu = is_npu()

logger = logging.getLogger(__name__)


# Tail of each request's context inserted into the trie once its prefill ends.
NGRAM_EXTEND_PROMPT_WINDOW = 1024


def _derive_tree_links(
    mask: np.ndarray, bs: int, draft_token_num: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-side (retrive_next_token, retrive_next_sibling), matching what
    reconstruct_indices_from_tree_mask produces on device.

    ``mask[b, i, j]`` marks node j as an ancestor of node i, so i's immediate parent
    is the largest such j < i, and both links follow from the parents alone.
    """
    tree = mask.reshape(bs, draft_token_num, draft_token_num)
    node_order = np.arange(draft_token_num)
    ancestors = tree & (node_order < node_order[:, None])
    parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)

    next_token = np.full((bs, draft_token_num), -1, dtype=np.int64)
    next_sibling = np.full((bs, draft_token_num), -1, dtype=np.int64)
    for b in range(bs):
        # Descending scan, so every k > i is already recorded when i is reached.
        earliest_child_of = {}
        for i in reversed(range(draft_token_num)):
            next_token[b, i] = earliest_child_of.get(i, -1)
            parent = int(parents[b, i])
            if parent >= 0:
                next_sibling[b, i] = earliest_child_of.get(parent, -1)
                earliest_child_of[parent] = i
    return torch.from_numpy(next_token), torch.from_numpy(next_sibling)


class NGRAMWorker(BaseSpecWorker):
    _speculative_runtime_hooks = STOCK_SPECULATIVE_RUNTIME_HOOKS

    def alloc_memory_pool(self, **kwargs):
        # The target memory pool does not exist yet when __init__ runs.
        self.req_to_token_pool, self.token_to_kv_pool_allocator, _ = (
            self._target_worker.get_memory_pool()
        )
        self.max_batch_size = self.model_runner.max_running_requests
        self._init_preallocated_tensors()

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()

        self.server_args = server_args
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.page_size = get_schedule().page_size
        self.draft_token_num: int = get_spec().speculative_num_draft_tokens
        self.max_trie_depth: int = get_spec().speculative_ngram_max_trie_depth
        self.max_bfs_breadth: int = get_spec().speculative_ngram_max_bfs_breadth
        self.speculative_num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.topk = get_spec().speculative_eagle_topk
        self.speculative_num_steps = get_spec().speculative_num_steps
        # req_to_token_pool / token_to_kv_pool_allocator are set in
        # alloc_memory_pool(), after the target pools are allocated.
        self.device = get_device().device

        # rids of the last decode batch; used to erase corpus match state for
        # requests that left the batch (see forward_batch_generation).
        self._prev_decode_rids: set = set()
        self.staged_tree_parts: Optional[tuple] = None
        # Per-request bounded deduped guess pool (insertion-ordered dict: LRU/FIFO).
        self._guess_pools: dict[str, dict[int, None]] = {}
        self._guess_pool_max_size: int = max(self.draft_token_num * 4, 32)
        # Deferred verify tensors consumed alongside the next step's accept sync.
        self._pending_verify_capture: Optional[tuple] = None

        self.ngram_corpus = NgramCorpus(
            min_bfs_breadth=get_spec().speculative_ngram_min_bfs_breadth,
            max_bfs_breadth=get_spec().speculative_ngram_max_bfs_breadth,
            match_type=get_spec().speculative_ngram_match_type,
            capacity=get_spec().speculative_ngram_capacity,
            max_trie_depth=get_spec().speculative_ngram_max_trie_depth,
            draft_token_num=get_spec().speculative_num_draft_tokens,
            external_sam_budget=get_spec().speculative_ngram_external_sam_budget,
            external_corpus_max_tokens=get_spec().speculative_ngram_external_corpus_max_tokens,
        )
        if get_spec().speculative_ngram_external_corpus_path is not None:
            from sglang.srt.speculative.cpp_ngram.external_corpus import (
                iter_external_corpus_chunks,
            )

            corpus_path = get_spec().speculative_ngram_external_corpus_path
            chunks = list(
                iter_external_corpus_chunks(
                    corpus_path,
                    target_worker.tokenizer,
                    get_spec().speculative_ngram_external_corpus_max_tokens,
                )
            )
            loaded = self.add_external_corpus(corpus_path, chunks)
            self.commit_corpus_load(corpus_path, loaded)
            logger.info(
                "Loaded external ngram corpus '%s' (%d tokens).",
                corpus_path,
                loaded,
            )

    @property
    def draft_worker(self) -> Optional[EagleDraftWorkerBase]:
        # NGRAM has no draft model; drafts come from the CPU-side corpus.
        return None

    def clear_cache_pool(self):
        # Drain queued inserts first, or they land after the reset.
        self.ngram_corpus.synchronize()
        self.ngram_corpus.reset()
        self._prev_decode_rids = set()
        self._guess_pools.clear()
        self._pending_verify_capture = None

    def init_attention_backends(self):
        super().init_attention_backends()
        self._speculative_runtime_hooks = bind_eagle_runtime_hooks(
            self.target_worker, supports_sharded_verify=False
        )

    def add_external_corpus(self, corpus_id: str, token_chunks: list[list[int]]) -> int:
        return self.ngram_corpus.load_external_corpus_named(corpus_id, token_chunks)

    def commit_corpus_load(self, corpus_id: str, loaded_token_count: int) -> None:
        self.ngram_corpus.commit_external_corpus_load(corpus_id, loaded_token_count)

    def remove_external_corpus(self, corpus_id: str) -> None:
        self.ngram_corpus.remove_external_corpus(corpus_id)

    def list_external_corpora(self) -> dict[str, int]:
        return self.ngram_corpus.list_external_corpora()

    def _efficient_concat_last_n(self, seq1: List[int], seq2: List[int], n: int):
        seq2_len = len(seq2)
        if seq2_len >= n:
            return seq2[-n:]

        need_from_seq1 = n - seq2_len
        return seq1[-need_from_seq1:] + seq2

    def _init_preallocated_tensors(self):
        max_total_drafts = self.max_batch_size * self.draft_token_num
        max_total_mask_size = (
            self.max_batch_size * self.draft_token_num * self.draft_token_num
        )

        self.draft_tokens = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.retrieve_indexes = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrieve_next_token = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.retrieve_next_sibling = torch.empty(
            (self.max_batch_size, self.draft_token_num),
            dtype=torch.int64,
            device=self.device,
        )
        self.positions = torch.empty(
            (max_total_drafts,), dtype=torch.int64, device=self.device
        )
        self.tree_mask = torch.empty(
            (max_total_mask_size,), dtype=torch.bool, device=self.device
        )

        self.draft_tokens_batch = []
        self.tree_mask_batch = []
        self.retrieve_indexes_batch = []
        self.retrieve_next_token_batch = []
        self.retrieve_next_sibling_batch = []
        self.positions_batch = []

        for bs in range(0, self.max_batch_size + 1):
            self.retrieve_indexes_batch.append(self.retrieve_indexes[:bs, :])
            self.retrieve_next_token_batch.append(self.retrieve_next_token[:bs, :])
            self.retrieve_next_sibling_batch.append(self.retrieve_next_sibling[:bs, :])
            self.positions_batch.append(self.positions[: bs * self.draft_token_num])
            self.draft_tokens_batch.append(
                self.draft_tokens[: bs * self.draft_token_num]
            )
            self.tree_mask_batch.append(
                self.tree_mask[: bs * self.draft_token_num * self.draft_token_num]
            )

    def _push_guess_pool(self, rid: str, token_id: int) -> None:
        if token_id < 0:
            return
        pool = self._guess_pools.get(rid)
        if pool is None:
            pool = {}
            self._guess_pools[rid] = pool
        pool.pop(token_id, None)
        pool[token_id] = None
        while len(pool) > self._guess_pool_max_size:
            pool.pop(next(iter(pool)))

    def _update_guess_pools(self, active_rids: set) -> None:
        capture = self._pending_verify_capture
        self._pending_verify_capture = None
        if capture is None:
            return
        prev_rids, prev_real_counts, preds_host, acc_idx_host, copy_event = capture
        if copy_event is not None and not copy_event.query():
            # Avoid blocking the host/stream when the async D2H copy is still in flight.
            return
        prev_bs = len(prev_rids)
        if prev_bs == 0:
            return
        preds_2d = preds_host.reshape(prev_bs, -1).tolist()
        accept_idx_2d = acc_idx_host.reshape(prev_bs, -1).tolist()
        stride = self.draft_token_num
        is_global_idx = (
            acc_idx_host.numel() > 0 and int(acc_idx_host.max().item()) >= stride
        )

        for i, rid in enumerate(prev_rids):
            if rid not in active_rids:
                self._guess_pools.pop(rid, None)
                continue
            selected_slots: set[int] = set()
            for raw_idx in accept_idx_2d[i]:
                idx = int(raw_idx)
                if idx < 0:
                    continue
                local_slot = idx - i * stride if is_global_idx else idx
                if 0 <= local_slot < stride:
                    selected_slots.add(local_slot)
            # Harvest target predictions on unselected genuine tree nodes using
            # explicit real node counts from fillResult (handles token 0 leaves).
            real_count = min(int(prev_real_counts[i]), stride)
            row_preds = preds_2d[i]
            for s in range(1, real_count):
                if s not in selected_slots and s < len(row_preds):
                    self._push_guess_pool(rid, int(row_preds[s]))

    def _refill_short_trees_from_guess_pool(
        self,
        req_ids: list,
        req_drafts: np.ndarray,
        mask: np.ndarray,
        real_counts: np.ndarray,
        bs: int,
    ) -> np.ndarray:
        # Preserve linear-chain verify when max_bfs_breadth == 1 (FA/TRT-LLM MHA).
        if self.max_bfs_breadth <= 1:
            return req_drafts
        stride = self.draft_token_num
        if stride <= 1 or bs == 0 or real_counts.size != bs:
            return req_drafts
        if (real_counts >= stride).all():
            return req_drafts
        drafts_2d = req_drafts.reshape(bs, stride)
        tree_3d = mask.reshape(bs, stride, stride).astype(bool, copy=False)
        node_order = np.arange(stride)
        ancestors = tree_3d & (node_order < node_order[:, None])
        parents = np.where(ancestors.any(-1), (ancestors * node_order).argmax(-1), -1)
        for i, rid in enumerate(req_ids):
            real_count = int(real_counts[i])
            if real_count >= stride:
                continue
            pool = self._guess_pools.get(rid)
            if not pool:
                continue
            # Avoid duplicating existing depth-1 children under root slot 0.
            existing_root_children = {
                int(drafts_2d[i, s]) for s in range(1, real_count) if parents[i, s] == 0
            }
            slot = real_count
            for cand_tok in reversed(pool):
                if slot >= stride:
                    break
                if cand_tok in existing_root_children:
                    continue
                drafts_2d[i, slot] = cand_tok
                existing_root_children.add(cand_tok)
                slot += 1
        return req_drafts

    def _prepare_draft_tokens(
        self, batch: ScheduleBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        bs = len(batch.reqs)
        stride = self.draft_token_num

        # Splice the last round's accepted tokens until its result is processed;
        # this launch is counted, so a count above one means it is not yet.
        pending = [req.inflight_steps > 1 for req in batch.reqs]

        # Accept-independent prep, hoisted above the blocking .cpu() below.
        req_ids = [req.rid for req in batch.reqs]
        # Only the last max_trie_depth tokens can match; the ids are
        # array.array, so list() the tails for list concat below.
        # multimodal cache padding contains identities, not vocabulary token IDs
        input_tails = [
            list(req.origin_input_ids_unpadded[-self.max_trie_depth :])
            for req in batch.reqs
        ]
        output_tails = [
            list(req.output_ids[-self.max_trie_depth :]) for req in batch.reqs
        ]
        base_lens = [
            len(req.origin_input_ids_unpadded) + len(req.output_ids)
            for req in batch.reqs
        ]

        if any(pending):
            prev_token_ids, prev_accept_lens = (
                batch.spec_info.accept_tokens,
                batch.spec_info.accept_lens,
            )
            if not prev_token_ids.is_cpu:
                prev_token_ids = prev_token_ids.cpu()
                prev_accept_lens = prev_accept_lens.cpu()
            # Worker-level staging: written here at draft prep, consumed by
            # _update_ngram_corpus after verify within the same forward call.
            self.prev_token_ids = prev_token_ids.tolist()
            self.prev_accept_lens = [
                n if p else 0 for n, p in zip(prev_accept_lens.tolist(), pending)
            ]
            assert bs == len(self.prev_accept_lens)
        else:
            # _update_ngram_corpus still reads the staging; fill it empty.
            self.prev_token_ids = []
            self.prev_accept_lens = [0] * bs

        self.ngram_corpus.synchronize()
        active_rids = set(req_ids)
        if self.max_bfs_breadth > 1:
            self._update_guess_pools(active_rids)
            for i, rid in enumerate(req_ids):
                for tok in output_tails[i]:
                    self._push_guess_pool(rid, int(tok))
                prev_n = self.prev_accept_lens[i]
                if prev_n > 0:
                    for tok in self.prev_token_ids[i * stride : i * stride + prev_n]:
                        self._push_guess_pool(rid, int(tok))
        batch_tokens = []
        total_lens = []
        for i in range(bs):
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            check_token = self._efficient_concat_last_n(
                input_tails[i],
                output_tails[i] + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(check_token)
            total_lens.append(base_lens[i] + len(prev_tokens))
        req_drafts, mask = self.ngram_corpus.batch_get(
            req_ids, batch_tokens, total_lens
        )
        req_drafts = self._refill_short_trees_from_guess_pool(
            req_ids, req_drafts, mask, self.ngram_corpus.last_real_node_counts, bs
        )
        total_draft_token_num = len(req_drafts)

        # Check if speculative decoding is needed; here we always enforce it
        assert total_draft_token_num == bs * self.draft_token_num, (
            f"{total_draft_token_num=}, {bs=}, {self.draft_token_num=}"
        )
        return req_drafts, mask

    def _prepare_for_speculative_decoding(self, batch: ScheduleBatch):
        # Decode-only: extend goes through the plain target forward, and an
        # IDLE batch must keep its forward_mode instead of being rewritten to
        # TARGET_VERIFY below (relevant once DP attention support lands).
        if not batch.forward_mode.is_decode():
            return

        bs = len(batch.reqs)

        retrieve_index = self.retrieve_indexes_batch[bs]
        retrieve_next_token = self.retrieve_next_token_batch[bs]
        retrieve_next_sibling = self.retrieve_next_sibling_batch[bs]
        positions = self.positions_batch[bs]
        tree_mask = self.tree_mask_batch[bs]
        draft_tokens = self.draft_tokens_batch[bs]

        # Pre-sync: only needs seq_lens_cpu, so build before the blocking
        # accept sync inside _prepare_draft_tokens.
        ones_masks = None
        if not (_is_cpu or _is_npu):
            ones_masks = [
                torch.ones(
                    (self.draft_token_num, batch.seq_lens_cpu[i]), device=self.device
                )
                for i in range(bs)
            ]

        req_drafts, mask = self._prepare_draft_tokens(batch)
        tree_mask.copy_(torch.from_numpy(mask), non_blocking=True)
        draft_tokens.copy_(torch.from_numpy(req_drafts), non_blocking=True)

        # Staged for the grammar bitmask and the uncommitted output ids, derived
        # after the verify launch below.
        self.staged_tree_parts = (mask, req_drafts)

        # generate positions and some indices using tree_mask
        reconstruct_indices_from_tree_mask_func(
            tree_mask,
            batch.seq_lens,
            positions,  # mutable
            retrieve_index,  # mutable
            retrieve_next_token,  # mutable
            retrieve_next_sibling,  # mutable
            bs,
            self.draft_token_num,
        )

        # NOTE: QLEN_MASK is faster than FULL_MASK, but requires corresponding changes in flashinfer.
        # Testing shows about 8% performance improvement (the effect is roughly proportional to batch size).
        if ones_masks is not None:
            tree_mask = []
            mask = mask.reshape(bs, self.draft_token_num, self.draft_token_num)
            # TODO(siyuan): the for loop here leads to significant overhead in large batch size. Can be written into a kernel.
            for i in range(bs):
                req_mask = torch.cat(
                    (
                        ones_masks[i],
                        torch.from_numpy(mask[i]).to(
                            device=self.device, non_blocking=True
                        ),
                    ),
                    dim=1,
                ).to(torch.bool)
                tree_mask.append(req_mask.flatten())
            tree_mask = torch.cat(tree_mask, dim=0)

        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.input_ids = draft_tokens
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=batch.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + self.draft_token_num,
            batch_size=bs,
            draft_token_num=self.draft_token_num,
            device=self.device,
        )

        prepare_mamba_track_for_verify(batch)

        batch.spec_info = NgramVerifyInput(
            draft_token=draft_tokens,
            custom_mask=tree_mask,
            positions=positions,
            retrieve_index=retrieve_index,
            retrieve_next_token=retrieve_next_token,
            retrieve_next_sibling=retrieve_next_sibling,
            draft_token_num=self.draft_token_num,
        )

    def insert_prompt_tails(self, batch: ScheduleBatch) -> None:
        """Seed the trie with each request's context once its prefill finishes.

        Also called by PD decode on a prebuilt batch, which never runs an extend.
        """
        batch_tokens = []
        for req in batch.reqs:
            # A middle chunk would re-insert the same tail on every chunk.
            if req is batch.chunked_req:
                continue
            # Unpadded: multimodal pad values are cache identities, not tokens.
            tail = list(req.output_ids[-NGRAM_EXTEND_PROMPT_WINDOW:])
            need = NGRAM_EXTEND_PROMPT_WINDOW - len(tail)
            if need > 0:
                tail = list(req.origin_input_ids_unpadded[-need:]) + tail
            if tail:
                batch_tokens.append(tail)
        if batch_tokens:
            self.ngram_corpus.batch_put(batch_tokens)

    def _update_ngram_corpus(self, batch: ScheduleBatch):
        # Prompt context is inserted by insert_prompt_tails.
        batch_tokens = []
        i, stride = 0, self.draft_token_num
        for req in batch.reqs:
            prev_tokens = self.prev_token_ids[
                i * stride : i * stride + self.prev_accept_lens[i]
            ]
            put_ids = self._efficient_concat_last_n(
                list(req.origin_input_ids_unpadded[-self.max_trie_depth :]),
                list(req.output_ids[-self.max_trie_depth :]) + prev_tokens,
                self.max_trie_depth,
            )
            batch_tokens.append(put_ids)
            i += 1
        self.ngram_corpus.batch_put(batch_tokens)

    def forward_batch_generation(
        self, batch: ScheduleBatch, on_publish=None, pp_proxy_tensors=None
    ) -> GenerationBatchResult:
        fwd_stream = torch.get_device_module(self.device).current_stream()
        record_stream_for_v2_verify(batch, None, fwd_stream)
        bs = len(batch.reqs)

        set_time_batch(batch.reqs, "set_spec_draft_start_time", trace_only=True)
        self._prepare_for_speculative_decoding(batch)
        set_time_batch(batch.reqs, "set_spec_draft_end_time", trace_only=True)

        verify_input: NgramVerifyInput = batch.spec_info
        accept_lens = torch.ones(bs, dtype=torch.int32, device=self.device)

        if batch.forward_mode.is_target_verify():
            # NGRAM watermark contexts use the full-mask layout.
            verify = self.model_runner.sampling_pipeline.bind_verify(
                batch, VerifyRows.tree(verify_input, full_mask=True)
            )
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors, is_verify=True
            )

            logits_output, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.can_run_cuda_graph,
            )

            host_tree = None
            if verify.needs_host_tree:
                # From the host tree rather than the device output: no readback to
                # wait on, and deriving here keeps it under the verify forward.
                mask, req_drafts = self.staged_tree_parts
                retrieve_next_token_cpu, retrieve_next_sibling_cpu = _derive_tree_links(
                    mask, bs, self.draft_token_num
                )
                host_tree = HostVerifyTree.from_host(
                    retrieve_next_token_cpu,
                    retrieve_next_sibling_cpu,
                    torch.from_numpy(req_drafts).to(torch.int64).view(bs, -1),
                )
            logits, sampling_info = verify.adjust(
                logits_output,
                host_tree=host_tree,
                # Host corpus lookup, so NGRAM stays synchronous: nothing pending.
                barrier=None,
            )
            target_pred_sink: list[torch.Tensor] = []
            accept = accept_draft_tree(
                batch,
                logits,
                sampling_info,
                watermark=verify.watermark is not None,
                verify_input=verify_input,
                logits_output=logits_output,
                speculative_runtime_hooks=self._speculative_runtime_hooks,
                out_target_predict=(
                    target_pred_sink if self.max_bfs_breadth > 1 else None
                ),
            )
            accept = verify.commit(accept, logits_output=logits_output)
            predict, accept_lens, accept_index = (
                accept.tokens,
                accept.accept_lens,
                accept.accept_index,
            )
            new_seq_lens = batch.seq_lens + accept_lens
            commit_mamba_states_after_verify(
                self.target_worker,
                batch,
                accept_lens,
                accept_index,
                self.draft_token_num,
            )
            accept_tokens = predict[accept_index].flatten()
            next_token_ids = accept_tokens

            # The KV mover expects drafts-only counts. NGRAM's
            # accept_lens includes the bonus token, matching scheduler output.
            num_correct_drafts_per_req = accept_lens - 1
            move_accept_tokens_to_target_kvcache(
                batch,
                accept_index,
                num_correct_drafts_per_req,
                self.token_to_kv_pool_allocator,
            )
            if on_publish is not None:
                on_publish(new_seq_lens)

            self._update_ngram_corpus(batch)
            # Erase match state and guess pools of requests that left the decode batch.
            # req.finished() is unusable here: under overlap it flips at result
            # processing, one iteration after the request left the batch.
            # The last batch's entries persist while idle (bounded, small).
            cur_rid_list = [req.rid for req in batch.reqs]
            cur_rids = set(cur_rid_list)
            departed_rids = self._prev_decode_rids - cur_rids
            if departed_rids:
                self.ngram_corpus.erase_match_state(list(departed_rids))
                for rid in departed_rids:
                    self._guess_pools.pop(rid, None)
            self._prev_decode_rids = cur_rids
            # Schedule non-blocking pinned D2H of actual per-node target predictions
            # so unselected genuine branch guesses update without a blocking sync.
            if self.max_bfs_breadth > 1 and target_pred_sink:
                node_preds = target_pred_sink[0].detach()
                real_counts = self.ngram_corpus.last_real_node_counts
                if real_counts.size == len(cur_rid_list):
                    if node_preds.is_cuda:
                        preds_host = torch.empty(
                            node_preds.shape, dtype=node_preds.dtype, pin_memory=True
                        )
                        preds_host.copy_(node_preds, non_blocking=True)
                        acc_idx_host = torch.empty(
                            accept_index.shape,
                            dtype=accept_index.dtype,
                            pin_memory=True,
                        )
                        acc_idx_host.copy_(accept_index, non_blocking=True)
                        copy_event = torch.cuda.Event()
                        copy_event.record()
                    else:
                        preds_host = node_preds
                        acc_idx_host = accept_index
                        copy_event = None
                    self._pending_verify_capture = (
                        cur_rid_list,
                        real_counts.copy(),
                        preds_host,
                        acc_idx_host,
                        copy_event,
                    )
            batch.forward_mode = ForwardMode.DECODE

        else:
            batch_result = self.target_worker.forward_batch_generation(
                batch, pp_proxy_tensors=pp_proxy_tensors
            )
            if batch.forward_mode.is_extend():
                self.insert_prompt_tails(batch)
            logits_output, predict, can_run_cuda_graph = (
                batch_result.logits_output,
                batch_result.next_token_ids,
                batch_result.can_run_cuda_graph,
            )
            new_seq_lens = batch.seq_lens.clone()

            accept_tokens = torch.zeros(
                bs, self.draft_token_num, dtype=torch.int32, device=self.device
            )
            accept_tokens[:, 0] = predict
            accept_tokens = accept_tokens.flatten()
            next_token_ids = predict

            if on_publish is not None:
                on_publish(new_seq_lens)

        # Construct the next draft input
        next_draft_input = NgramVerifyInput(
            draft_token_num=self.draft_token_num,
            new_seq_lens=new_seq_lens,
            accept_tokens=accept_tokens,
            accept_lens=accept_lens,
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            can_run_cuda_graph=can_run_cuda_graph,
            accept_lens=accept_lens,
            # Consumed by the non-overlap V2 scheduler branch to advance
            # batch.seq_lens after the isolation restore; overlap mode relays
            # it via on_publish instead.
            new_seq_lens=new_seq_lens,
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.speculative_num_draft_tokens,
        )
