# SPDX-License-Identifier: Apache-2.0
"""Step-level denoising batching for single-GPU same-resolution pure-T2I Qwen-Image.

Batches multiple active requests across individual denoising steps while keeping
each request's scheduler state, timestep schedule, guidance scale (CFG on/off),
prompt conditioning length, and initial RNG latents completely independent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import msgspec
import torch

from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req


class StepBatchSlot(msgspec.Struct, kw_only=True):
    """Per-request state for step-level denoising batching."""

    request_index: int
    latents: torch.Tensor  # [1, img_seq, C]
    cond_embeds: torch.Tensor  # [1, txt_len, D]
    cond_txt_len: int
    scheduler: Any
    timesteps_cpu: torch.Tensor  # [num_steps]
    timesteps_device: torch.Tensor  # [num_steps]
    img_shape: tuple[int, int, int]
    guidance_scale: float = 1.0
    do_cfg: bool = False
    use_true_cfg_norm: bool = True
    uncond_embeds: torch.Tensor | None = None  # [1, neg_txt_len, D]
    uncond_txt_len: int = 0
    extra_step_kwargs: dict[str, Any] = msgspec.field(default_factory=dict)
    step_index: int = 0
    trajectory: list[torch.Tensor] = msgspec.field(default_factory=list)


class StepBatchResult(msgspec.Struct, kw_only=True):
    """Final output for one completed step-batch request."""

    request_index: int
    latents: torch.Tensor
    trajectory: list[torch.Tensor]
    steps_run: int


def can_step_batch_reqs(reqs: Sequence[Req], server_args: Any) -> bool:
    """Strict eligibility gate for single-GPU same-res pure-T2I Qwen-Image step batching."""
    if len(reqs) < 2:
        return False
    dp_size = max(1, int(server_args.dp_size))
    gpus_per_replica = max(1, int(server_args.num_gpus) // dp_size)
    if (
        gpus_per_replica != 1
        or int(server_args.tp_size) != 1
        or server_args.enable_cfg_parallel
        or server_args.comfyui_mode
    ):
        return False
    if type(server_args.pipeline_config).__name__ != "QwenImagePipelineConfig":
        return False

    first = reqs[0]
    target_hw = (first.height, first.width)
    if target_hw[0] is None or target_hw[1] is None:
        return False

    for req in reqs:
        if req.is_warmup:
            return False
        if not isinstance(req.prompt, str):
            return False
        if max(1, int(req.num_outputs_per_prompt or 1)) != 1:
            return False
        if (req.height, req.width) != target_hw:
            return False
        if req.image_latent is not None or req.image_path is not None:
            return False
        if req.condition_image is not None or req.lora is not None:
            return False
    return True


def apply_qwen_cfg(
    noise_pred_cond: torch.Tensor,
    noise_pred_uncond: torch.Tensor,
    guidance_scale: float,
    *,
    use_true_cfg_norm: bool = True,
) -> torch.Tensor:
    """Apply Qwen-Image CFG combination with optional per-token norm rescaling."""
    combined = noise_pred_uncond + guidance_scale * (
        noise_pred_cond - noise_pred_uncond
    )
    if not use_true_cfg_norm or guidance_scale <= 1.0:
        return combined
    cond_norm = torch.norm(noise_pred_cond, dim=-1, keepdim=True)
    noise_norm = torch.norm(combined, dim=-1, keepdim=True).clamp_min(1e-12)
    return combined * (cond_norm / noise_norm)


def _pack_step_inputs(
    active: list[StepBatchSlot],
    device: torch.device,
    target_dtype: torch.dtype,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    list[tuple[int, int]],
]:
    """Pack active slots into one padded DiT forward batch.

    Returns (hidden_states, enc_hidden, enc_mask, timestep, txt_seq_lens, row_spans).
    """
    hidden_rows: list[torch.Tensor] = []
    txt_rows: list[torch.Tensor] = []
    txt_seq_lens: list[int] = []
    timestep_vals: list[torch.Tensor] = []
    row_spans: list[tuple[int, int]] = []

    cursor = 0
    for slot in active:
        t_cur = slot.timesteps_device[slot.step_index].reshape(1)
        x_cur = slot.latents.to(dtype=target_dtype)
        hidden_rows.append(x_cur)
        txt_rows.append(slot.cond_embeds[:, : slot.cond_txt_len].to(dtype=target_dtype))
        txt_seq_lens.append(slot.cond_txt_len)
        timestep_vals.append(t_cur)
        if slot.do_cfg:
            if slot.uncond_embeds is None:
                raise ValueError(
                    f"Slot {slot.request_index} enables CFG without uncond_embeds"
                )
            hidden_rows.append(x_cur)
            txt_rows.append(
                slot.uncond_embeds[:, : slot.uncond_txt_len].to(dtype=target_dtype)
            )
            txt_seq_lens.append(slot.uncond_txt_len)
            timestep_vals.append(t_cur)
            row_spans.append((cursor, cursor + 2))
            cursor += 2
        else:
            row_spans.append((cursor, cursor + 1))
            cursor += 1

    max_txt_len = max(txt_seq_lens)
    embed_dim = txt_rows[0].shape[-1]
    num_rows = len(hidden_rows)

    hidden_states = torch.cat(hidden_rows, dim=0)
    timestep = torch.cat(timestep_vals, dim=0)

    enc_hidden = torch.zeros(
        (num_rows, max_txt_len, embed_dim), dtype=target_dtype, device=device
    )
    enc_mask = torch.zeros((num_rows, max_txt_len), dtype=torch.bool, device=device)
    for row_idx, (txt_row, txt_len) in enumerate(zip(txt_rows, txt_seq_lens)):
        enc_hidden[row_idx, :txt_len].copy_(txt_row[0, :txt_len])
        enc_mask[row_idx, :txt_len] = True

    return hidden_states, enc_hidden, enc_mask, timestep, txt_seq_lens, row_spans


def run_step_batched_denoising(
    initial_slots: Sequence[StepBatchSlot],
    transformer: torch.nn.Module,
    *,
    on_arrive: Callable[[], Sequence[StepBatchSlot]] | None = None,
    record_trajectory: bool = False,
    max_batch_rows: int | None = None,
    dit_dtype: torch.dtype | None = None,
) -> list[StepBatchResult]:
    """Run denoising step-by-step across compatible requests with independent state.

    Each request retains its own scheduler, step schedule, guidance scale, text
    conditioning length, and RNG latents. Newly arriving slots from ``on_arrive``
    are admitted cleanly at step boundaries. Results are returned ordered by
    ``request_index``.
    """
    from sglang.multimodal_gen.configs.pipeline_configs.qwen_image import (
        QwenImagePipelineConfig,
    )

    if dit_dtype is None:
        first_param = next(transformer.parameters(), None)
        if first_param is None:
            raise ValueError(
                "dit_dtype must be provided when transformer has no parameters"
            )
        dit_dtype = first_param.dtype

    active: list[StepBatchSlot] = []
    pending: list[StepBatchSlot] = list(initial_slots)
    completed: dict[int, StepBatchResult] = {}

    def _admit() -> None:
        if on_arrive is not None:
            pending.extend(on_arrive())
        if not pending:
            return
        cur_rows = sum(2 if s.do_cfg else 1 for s in active)
        remaining: list[StepBatchSlot] = []
        for slot in pending:
            need = 2 if slot.do_cfg else 1
            if max_batch_rows is not None and need > max_batch_rows:
                raise ValueError(
                    f"Slot {slot.request_index} requires {need} rows, "
                    f"exceeding max_batch_rows={max_batch_rows}"
                )
            if max_batch_rows is not None and cur_rows + need > max_batch_rows:
                remaining.append(slot)
                continue
            active.append(slot)
            cur_rows += need
        pending.clear()
        pending.extend(remaining)

    step_iter = 0
    _admit()
    while active or pending:
        if not active:
            _admit()
            if not active:
                break

        first = active[0]
        device = first.latents.device
        target_dtype = dit_dtype
        img_shape = first.img_shape

        hidden_states, enc_hidden, enc_mask, timestep, txt_seq_lens, row_spans = (
            _pack_step_inputs(active, device, target_dtype)
        )
        # Same resolution across all active slots; build RoPE once per active step.
        img_shapes = [[img_shape] for _ in range(hidden_states.shape[0])]
        freqs_cis, freqs_complex = QwenImagePipelineConfig.get_freqs_cis(
            img_shapes,
            txt_seq_lens,
            transformer.pos_embed,
            device,
            target_dtype,
        )
        with set_forward_context(current_timestep=step_iter, attn_metadata=None):
            noise_all = transformer(
                hidden_states=hidden_states,
                encoder_hidden_states=enc_hidden,
                encoder_hidden_states_mask=enc_mask,
                timestep=timestep,
                img_shapes=img_shapes,
                txt_seq_lens=txt_seq_lens,
                freqs_cis=freqs_cis,
                freqs_complex=freqs_complex,
                return_dict=False,
            )
        step_iter += 1
        if isinstance(noise_all, tuple):
            noise_all = noise_all[0]

        next_active: list[StepBatchSlot] = []
        for slot, (lo, hi) in zip(active, row_spans):
            if slot.do_cfg:
                pred_cond = noise_all[lo : lo + 1]
                pred_uncond = noise_all[lo + 1 : hi]
                noise_pred = apply_qwen_cfg(
                    pred_cond,
                    pred_uncond,
                    slot.guidance_scale,
                    use_true_cfg_norm=slot.use_true_cfg_norm,
                )
            else:
                noise_pred = noise_all[lo:hi]

            t_dev = slot.timesteps_device[slot.step_index]
            slot.latents = slot.scheduler.step(
                model_output=noise_pred,
                timestep=t_dev,
                sample=slot.latents,
                **slot.extra_step_kwargs,
                return_dict=False,
            )[0]
            if record_trajectory:
                slot.trajectory.append(slot.latents.detach().clone())
            slot.step_index += 1
            if slot.step_index >= slot.timesteps_cpu.shape[0]:
                completed[slot.request_index] = StepBatchResult(
                    request_index=slot.request_index,
                    latents=slot.latents,
                    trajectory=slot.trajectory,
                    steps_run=slot.step_index,
                )
            else:
                next_active.append(slot)

        active = next_active
        _admit()

    return [completed[idx] for idx in sorted(completed)]
