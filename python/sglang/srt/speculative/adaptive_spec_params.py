"""Adaptive speculative decoding parameters.

Adjusts speculative_num_steps at runtime based on observed acceptance lengths.
"""

from __future__ import annotations

import bisect
import json
import logging
import math
import statistics
from collections.abc import Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING

import msgspec

from sglang.srt.arg_groups.model_override_base import resolved_view, resolving_view
from sglang.srt.runtime_context import attn_dp_enabled_of
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.utils import log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

DEFAULT_ADAPTIVE_CONFIG: dict[str, dict] = {
    "1": {
        "candidate_steps": [1, 3, 5, 7],
        "up_hysteresis": 0.0,
        "down_hysteresis": -0.25,
        "ceiling_coeff": 0,
    },
    "8": {
        "candidate_steps": [0, 1, 3],
        "up_hysteresis": 0.0,
        "down_hysteresis": 0.0,
        "ceiling_coeff": 0,
    },
    "32": {
        "candidate_steps": [0, 1],
        "up_hysteresis": 0.0,
        "down_hysteresis": 0.0,
        "ceiling_coeff": 0,
    },
    "64": {
        "candidate_steps": [0],
        "up_hysteresis": 0.0,
        "down_hysteresis": 0.0,
        "ceiling_coeff": 0,
    },
}


def adaptive_unsupported_reason(server_args: ServerArgs) -> str | None:
    """Return why adaptive spec cannot run under the given server args, or None if supported."""

    cfg = resolving_view(server_args)

    if cfg.speculative_algorithm not in ("EAGLE", "EAGLE3"):
        return (
            f"speculative_algorithm={cfg.speculative_algorithm} "
            "(only EAGLE/EAGLE3 are supported)"
        )
    platform_worker_cls = SpeculativeAlgorithm.from_string(
        cfg.speculative_algorithm
    ).get_platform_worker_cls()
    if platform_worker_cls is not None:
        return (
            f"the platform serves {cfg.speculative_algorithm} with "
            f"{platform_worker_cls.__name__} (only the built-in worker "
            "implements adaptive)"
        )
    if cfg.speculative_eagle_topk is not None and cfg.speculative_eagle_topk != 1:
        return (
            f"speculative_eagle_topk={cfg.speculative_eagle_topk} "
            "(only topk=1 is supported)"
        )
    if attn_dp_enabled_of(resolved_view(server_args)):
        return (
            "attention DP is not supported "
            "(adaptive tier decisions are not synchronized across DP ranks)"
        )
    if resolved_view(server_args).enable_multi_layer_eagle:
        return (
            "enable_multi_layer_eagle=True is not supported "
            "(MultiLayerEagleWorkerV2 does not implement adaptive)"
        )
    if cfg.enable_two_batch_overlap:
        return (
            "enable_two_batch_overlap=True is not supported "
            "(adaptive state swap would discard the TboAttnBackend wrapper)"
        )
    return None


def _load_adaptive_config(
    cfg_path: str | None,
) -> tuple[dict, dict[int, dict]]:
    """Load and validate adaptive config.

    Uses ``DEFAULT_ADAPTIVE_CONFIG`` when *cfg_path* is ``None``.
    """
    if cfg_path is not None:
        with open(cfg_path) as f:
            cfg = json.load(f)
    else:
        cfg = DEFAULT_ADAPTIVE_CONFIG

    bs_entries: dict[int, dict] = {}
    for key, entry in cfg.items():
        if not key.isdigit():
            continue

        steps = entry.get("candidate_steps")
        if (
            not isinstance(steps, list)
            or not steps
            or not all(isinstance(s, int) and s >= 0 for s in steps)
        ):
            raise ValueError(
                f"BS {key}: candidate_steps must be a list of non-negative ints, "
                f"got {steps!r}"
            )
        bs_entries[int(key)] = entry

    if not bs_entries:
        raise ValueError(
            "speculative_adaptive_config must contain at least one integer-string "
            'BS key, e.g. {"1": {"candidate_steps": [1,3,7]}}. '
            f"Got keys: {list(cfg.keys())}"
        )
    return cfg, bs_entries


def resolve_candidate_steps_from_config(
    cfg_path: str | None = None,
) -> list[int]:
    """Union of every BS slot's candidate steps; sizes the runtime buffers."""
    _, bs_entries = _load_adaptive_config(cfg_path)
    all_steps: set[int] = set()
    for entry in bs_entries.values():
        all_steps.update(entry["candidate_steps"])
    return sorted(all_steps)


class VerifyCostSample(msgspec.Struct, frozen=True):
    """One profiled target-verify timing sample separating tokens from KV reads."""

    num_tokens: int
    num_kv_tokens: int
    step_ms: float


class VerifyCostModel(msgspec.Struct, frozen=True):
    """Target verify cost model: ``dense_ms[num_tokens] + kv_ms_per_token * kv_tokens``.

    Pricing KV reads separately from query tokens lets adaptive verification
    treat the batch's KV read as a fixed step cost shared across draft tokens
    rather than charging each extra draft as if it introduced a full request's
    KV cache read.
    """

    dense_ms: dict[int, float]
    kv_ms_per_token: float
    sorted_token_counts: tuple[int, ...]

    def token_cost_ms(self, num_tokens: int) -> float:
        """Linearly interpolated dense forward cost (excluding KV reads)."""
        knots = self.sorted_token_counts
        if not knots:
            return 0.0
        if num_tokens <= knots[0]:
            return self.dense_ms[knots[0]]
        if num_tokens >= knots[-1]:
            return self.dense_ms[knots[-1]]
        idx = bisect.bisect_left(knots, num_tokens)
        hi = knots[idx]
        if hi == num_tokens:
            return self.dense_ms[hi]
        lo = knots[idx - 1]
        alpha = (num_tokens - lo) / (hi - lo)
        return self.dense_ms[lo] + alpha * (self.dense_ms[hi] - self.dense_ms[lo])

    def predict_ms(self, num_tokens: int, num_kv_tokens: int) -> float:
        return self.token_cost_ms(num_tokens) + self.kv_ms_per_token * max(
            0, num_kv_tokens
        )


def fit_verify_cost_model(samples: Sequence[VerifyCostSample]) -> VerifyCostModel:
    """Fit ``dense_ms[num_tokens] + kv_ms_per_token * num_kv_tokens`` from pairs.

    Requires at least two distinct ``num_kv_tokens`` values for at least one
    ``num_tokens`` bucket to estimate ``kv_ms_per_token``; falls back to
    ``0.0`` when only a single context length was profiled.
    """
    if not samples:
        raise ValueError("fit_verify_cost_model requires at least one sample")
    by_tokens: dict[int, list[VerifyCostSample]] = {}
    for sample in samples:
        if (
            sample.num_tokens <= 0
            or sample.num_kv_tokens < 0
            or not math.isfinite(sample.step_ms)
            or sample.step_ms < 0.0
        ):
            raise ValueError(f"Invalid VerifyCostSample: {sample!r}")
        by_tokens.setdefault(sample.num_tokens, []).append(sample)

    kv_slopes: list[float] = []
    for bucket in by_tokens.values():
        ordered = sorted(bucket, key=lambda s: s.num_kv_tokens)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                dkv = ordered[j].num_kv_tokens - ordered[i].num_kv_tokens
                if dkv > 0:
                    kv_slopes.append((ordered[j].step_ms - ordered[i].step_ms) / dkv)

    kv_ms_per_token = (
        max(0.0, float(statistics.median(kv_slopes))) if kv_slopes else 0.0
    )
    dense_ms: dict[int, float] = {}
    for num_tokens, bucket in by_tokens.items():
        residuals = [
            max(0.0, s.step_ms - kv_ms_per_token * s.num_kv_tokens) for s in bucket
        ]
        dense_ms[num_tokens] = float(statistics.median(residuals))
    return VerifyCostModel(
        dense_ms=dense_ms,
        kv_ms_per_token=kv_ms_per_token,
        sorted_token_counts=tuple(sorted(dense_ms)),
    )


def select_optimal_verify_steps(
    cost_model: VerifyCostModel,
    candidate_steps: Sequence[int],
    batch_size: int,
    total_kv_tokens: int,
    expected_num_accept_tokens_by_step: Mapping[int, float],
    draft_step_ms: float = 0.0,
    draft_extend_ms: float = 0.0,
    skip_zero_step_draft_extend: bool = False,
) -> int:
    """Pick the candidate step count maximizing expected accepted tokens per ms.

    KV read cost is identical across every candidate step for the current batch
    and is therefore amortized across verified drafts instead of penalizing
    longer draft counts. EAGLE draft workers execute ``max(0, steps - 1)`` inner
    draft forwards (``steps == 1`` only samples) plus one draft extend, which
    is skipped at ``steps == 0`` when ``skip_zero_step_draft_extend`` is true
    (matching ``SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND``).
    """
    valid_candidates = sorted({s for s in candidate_steps if s >= 0})
    if not valid_candidates:
        raise ValueError("candidate_steps must contain at least one non-negative entry")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    kv_cost_ms = cost_model.kv_ms_per_token * max(0, total_kv_tokens)
    draft_fwd_ms = max(0.0, draft_step_ms)
    extend_ms = max(0.0, draft_extend_ms)
    best_steps = valid_candidates[0]
    best_key: tuple[float, float] = (-1.0, -1.0)
    for steps in valid_candidates:
        expected_num_accept_tokens = expected_num_accept_tokens_by_step.get(steps, 1.0)
        verify_tokens = batch_size * (steps + 1)
        inner_draft_forwards = max(0, steps - 1)
        row_extend_ms = (
            0.0 if (steps == 0 and skip_zero_step_draft_extend) else extend_ms
        )
        step_ms = (
            cost_model.token_cost_ms(verify_tokens)
            + kv_cost_ms
            + inner_draft_forwards * draft_fwd_ms
            + row_extend_ms
        )
        # Keep zero-cost candidates comparable in throughput units (infinite
        # tokens/ms, tie-broken by expected accepted tokens) instead of mixing
        # raw tokens with tokens/ms.
        key = (
            (expected_num_accept_tokens / step_ms, expected_num_accept_tokens)
            if step_ms > 0.0
            else (math.inf, expected_num_accept_tokens)
        )
        if key > best_key:
            best_key = key
            best_steps = steps
    return best_steps


class AdaptiveStepSlot:
    """Tracks acceptance rate via EMA and adapts num_steps accordingly.

    The core idea: if drafts are consistently accepted, try more steps;
    if drafts are consistently rejected early, reduce steps to avoid waste.

    Formula: target_steps = clamp(round(ema_accept_len) + 1, min_steps, max_steps)
    - Probes one step beyond observed acceptance
    - EMA smoothing prevents oscillation
    - Only updates every `update_interval` batches for stability
    - num_steps can be selected from different candidate sets on different batch_sizes
    """

    def __init__(self, initial_steps: int, cfg: dict):
        candidates = sorted(set(cfg["candidate_steps"]))
        assert len(candidates) >= 1, "candidate_steps must have at least 1 value"
        self.candidate_steps = candidates

        self.ema_alpha = cfg.get("ema_alpha", 0.2)
        self.update_interval = cfg.get("update_interval", 5)
        self.warmup_batches = cfg.get("warmup_batches", 10)
        self.down_hysteresis = cfg.get("down_hysteresis", -0.25)
        self.up_hysteresis = cfg.get("up_hysteresis", 0.0)
        self.ceiling_coeff = cfg.get("ceiling_coeff", 0)

        if initial_steps in self.candidate_steps:
            self.current_steps = initial_steps
        else:
            self.current_steps = self.candidate_steps[len(self.candidate_steps) // 2]

        # Initialize EMA at current steps - 1 (neutral starting point)
        self.ema_accept_len = float(self.current_steps - 1)
        self._batch_count = 0
        self._verify_cost_model: VerifyCostModel | None = None

    def set_verify_cost_model(self, cost_model: VerifyCostModel | None) -> None:
        self._verify_cost_model = cost_model

    def select_steps_for_kv_read(
        self,
        batch_size: int,
        total_kv_tokens: int,
        expected_num_accept_tokens_by_step: Mapping[int, float],
        draft_step_ms: float = 0.0,
        draft_extend_ms: float = 0.0,
        skip_zero_step_draft_extend: bool = False,
    ) -> int:
        """Select optimal draft steps using the split token/KV verify cost model."""
        if self._verify_cost_model is None:
            return self.current_steps
        return select_optimal_verify_steps(
            cost_model=self._verify_cost_model,
            candidate_steps=self.candidate_steps,
            batch_size=batch_size,
            total_kv_tokens=total_kv_tokens,
            expected_num_accept_tokens_by_step=expected_num_accept_tokens_by_step,
            draft_step_ms=draft_step_ms,
            draft_extend_ms=draft_extend_ms,
            skip_zero_step_draft_extend=skip_zero_step_draft_extend,
        )

    def update(self, num_correct_drafts_per_req: list[int]) -> bool:
        """Update EMA with observed accept lengths. Returns True if params changed.

        Args:
            num_correct_drafts_per_req: Per-request accepted draft token counts from last verify.
        """
        if not num_correct_drafts_per_req:
            return False

        if self.current_steps > 0:
            batch_avg = sum(num_correct_drafts_per_req) / len(
                num_correct_drafts_per_req
            )
            self.ema_accept_len = (
                1 - self.ema_alpha
            ) * self.ema_accept_len + self.ema_alpha * batch_avg

        self._batch_count += 1
        if self._batch_count <= self.warmup_batches:
            return False

        if (self._batch_count - self.warmup_batches) % self.update_interval != 0:
            return False

        return self._recompute_params()

    def _recompute_params(self) -> bool:
        """Recompute steps from EMA. Returns True if params changed."""
        old_steps = self.current_steps
        current_idx = self.candidate_steps.index(old_steps)
        old_idx = current_idx

        # Probe the smallest positive step after a zero-step nospec interval.
        if old_steps == 0:
            current_idx = min(current_idx + 1, len(self.candidate_steps) - 1)
            target = self.candidate_steps[current_idx]
            if target > 0 and self.ema_accept_len < 0:
                # A slot initialized at steps=0 has no draft acceptance history;
                # start the first positive-step probe from that step's neutral EMA.
                self.ema_accept_len = float(target - 1)
            return self._apply_target_steps(old_steps, target)

        # TODO: Consider limiting step changes to avoid overshooting.
        while current_idx > 0:
            prev_step = self.candidate_steps[current_idx - 1]
            # A zero-step candidate disables drafting. Treat zero accepted drafts
            # as low enough to reach it when it is the floor candidate.
            drop_threshold = 0.5 if prev_step == 0 else prev_step - 0.5
            drop_threshold += self.down_hysteresis
            if self.ema_accept_len <= drop_threshold:
                current_idx -= 1
            else:
                break

        moved_down = current_idx < old_idx
        if not moved_down:
            while current_idx < len(self.candidate_steps) - 1:
                current_step = self.candidate_steps[current_idx]
                rise_threshold = current_step - 0.5 + self.up_hysteresis
                if self.ema_accept_len > rise_threshold:
                    current_idx += 1
                else:
                    break

        target = self.candidate_steps[current_idx]
        # EMA ceiling: only caps downward — never blocks step-ups, so the
        # system can explore higher steps and let the EMA catch up.
        if self.ceiling_coeff > 0:
            ceiling = max(1, math.ceil(self.ema_accept_len * self.ceiling_coeff))
            if target > ceiling and target <= old_steps:
                while current_idx > 0 and self.candidate_steps[current_idx] > ceiling:
                    current_idx -= 1
                target = self.candidate_steps[current_idx]

        return self._apply_target_steps(old_steps, target)

    def _apply_target_steps(self, old_steps: int, target: int) -> bool:
        if target != old_steps:
            self.current_steps = target
            log_info_on_rank0(
                logger,
                f"Adaptive spec params updated: steps {old_steps} -> {target} "
                f"(ema_accept_len={self.ema_accept_len:.2f})",
            )
            return True
        return False


class AdaptiveSpeculativeParams:
    """Routes ``batch_size`` to the correct per-BS slot.

    A slot is a per-BS configuration of adaptive step selection.
    """

    def __init__(
        self,
        initial_steps: int,
        cfg_path: str | None = None,
    ):
        cfg, bs_entries = _load_adaptive_config(cfg_path)
        self._bs_list: list[int] = sorted(bs_entries)
        self._slots: dict[int, AdaptiveStepSlot] = {}
        self._cuda_graph_bs: list[int] | None = None

        for bs, entry in sorted(bs_entries.items()):
            self._slots[bs] = AdaptiveStepSlot(
                initial_steps=initial_steps,
                cfg={**cfg, **entry},
            )

        first_slot = self._slots[self._bs_list[0]]
        log_info_on_rank0(
            logger,
            f"AdaptiveSpeculativeParams initialized: "
            f"steps={first_slot.current_steps}, "
            f"candidate_steps={first_slot.candidate_steps}",
        )

    @cached_property
    def candidate_steps(self) -> list[int]:
        """Union of all BS slots' candidate steps."""
        return sorted({s for p in self._slots.values() for s in p.candidate_steps})

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        self._cuda_graph_bs = sorted(cuda_graph_bs) if cuda_graph_bs else None

    def get_steps_for_batch(self, batch_size: int) -> int:
        return self._route(batch_size).current_steps

    def on_verify_complete(
        self, num_correct_drafts_per_req: list[int], batch_size: int
    ) -> int | None:
        """Feed verify results to the matching BS slot's EMA.

        Returns the new step if a switch is warranted, else ``None``.
        """
        params = self._route(batch_size)
        if params.update(num_correct_drafts_per_req):
            return params.current_steps
        return None

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None:
        """Return cuda_graph_bs values that can reach *step* at runtime.

        Returns ``None`` when CUDA graphs are disabled (``set_cuda_graph_bs``
        was never called or was called with ``None``).
        """
        if self._cuda_graph_bs is None:
            return None
        return [
            v
            for v in self._cuda_graph_bs
            if step in self._slots[self._find_closest_bs(v)].candidate_steps
        ]

    def _route(self, batch_size: int) -> AdaptiveStepSlot:
        """Map *batch_size* → pad to CUDA-graph BS → closest slot."""
        return self._slots[
            self._find_closest_bs(self._pad_to_cuda_graph_bs(batch_size))
        ]

    def _pad_to_cuda_graph_bs(self, batch_size: int) -> int:
        if self._cuda_graph_bs is None:
            return batch_size
        idx = bisect.bisect_left(self._cuda_graph_bs, batch_size)
        return (
            self._cuda_graph_bs[idx] if idx < len(self._cuda_graph_bs) else batch_size
        )

    def _find_closest_bs(self, target: int) -> int:
        idx = bisect.bisect_right(self._bs_list, target) - 1
        return self._bs_list[max(0, idx)]
