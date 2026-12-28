# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.layernorm.ergo_norm_residual import (
    ergo_moe_out_norm_residual_norm,
    ergo_norm_residual_norm,
)
from sglang.kernels.ops.layernorm.fused_rmsnorm import (
    fused_qk_rmsnorm_from_qkv,
    fused_qk_rmsnorm_rope_kv_from_qkv,
    fused_rmsnorm,
)
from sglang.kernels.ops.moe import ep_moe_kernels as _ep
from sglang.kernels.ops.moe.ergo import finalize_local_routes, pack_shared_routed
from sglang.kernels.ops.moe.prims_ts_routes import expert_rmsnorm_permuted_routes
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.configs.model_execution import draft_model_scope
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import layernorm_sp
from sglang.srt.layers import linear as _lin
from sglang.srt.layers import vocab_parallel_embedding as _vpe
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates, pack_aux_hidden_states
from sglang.srt.layers.dp_attention import (
    can_use_dp_reduce_scatter,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_global_dp_buffer,
    get_local_dp_buffer,
    is_dp_attention_enabled,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe.ergo_mega_moe import (
    allocate_ergo_mega_moe_buffer,
    check_ergo_mega_moe_parallelism,
    forward_ergo_mega_moe,
    get_ergo_mega_moe_buffer,
    use_ergo_mega_moe,
)
from sglang.srt.layers.moe.ergo_persistent_experts import (
    DEFAULT_WINDOWS,
    ErgoPersistentExpertsWeights,
    forward_ergo_persistent_experts,
    init_ergo_persistent_experts_runtime,
    is_deterministic_inference_enabled,
    resolve_ergo_persistent_experts_enabled,
    resolve_ergo_persistent_experts_runtime,
)
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.host_backed_experts import (
    is_ergo_host_backed_layer,
    resolve_ergo_host_backed_plan,
    validate_host_memory_for_experts,
)
from sglang.srt.layers.moe.mega_moe import (
    MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2,
    mega_moe_uses_fp8_combine,
)
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    PermutedRoutes,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import (
    TopK,
    TopKOutputFormat,
    select_experts_hooks_enabled,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptMixedPrecisionConfig,
    ModelOptNvFp4FusedMoEMethod,
)
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4MoEMethod,
    Mxfp4OnlineMoEMethod,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedLinearMethod,
    precompile_splitk_tactics,
    register_sm107_bf16_splitk_tactics,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding, get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    BreakableCUDAGraphCapture,
    eager_on_graph,
    get_breakable_capture_recorder,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph.context_manager import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_buffer, get_forward, get_parallel, get_stream
from sglang.srt.utils import is_gfx95_supported

_is_gfx95 = is_gfx95_supported()

logger = logging.getLogger(__name__)

_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS = 2048
_MULTICAST_MAX_ROWS = 8192
_MULTICAST_WIDTH = 8192
_PULL_RS_MAX_ROWS = 4096
_PULL_RS_BLOCKS = 96

# Changing the FC row count can change its BF16 reduction order. Only use
# verified global/local pairs, even if neighboring lengths share a TP bucket.
_LOCAL_AUX_ROWS = {2048: 512, 4096: 512, 6144: 768, 8192: 1024}
_local_aux: ContextVar[Optional[_LocalAuxProjection]] = ContextVar(
    "ergo_local_aux", default=None
)


class _PrefillMulticastBuffer:
    """Symmetric scratch owned by one eager prefill operation and TP group."""

    capacity = _MULTICAST_MAX_ROWS

    @torch.inference_mode(False)
    def __init__(self, tp_group, device):
        import torch.distributed._symmetric_memory as symm_mem

        from sglang.srt.distributed.device_communicators.symm_workspace import (
            is_multicast_supported,
        )

        self.handle = None
        if not is_multicast_supported(tp_group.cpu_group, device):
            return
        group = tp_group.device_group
        storage = symm_mem.empty(
            (self.capacity, _MULTICAST_WIDTH), dtype=torch.bfloat16, device=device
        )
        handle = symm_mem.rendezvous(storage, group)
        # A probe mapping can succeed while this larger allocation fails.
        # All peers must agree before switching away from the normal collective.
        available = torch.tensor(
            int(handle is not None and bool(handle.multicast_ptr)),
            dtype=torch.int32,
            device=device,
        )
        torch.distributed.all_reduce(
            available, op=torch.distributed.ReduceOp.MIN, group=group
        )
        if available.item():
            self.storage = storage
            self.handle = handle
            self.stream = torch.cuda.current_stream(device)
            self.group_name = group.group_name

    def _acquire(self, rows):
        # Order local stream changes, then fence all peers' outstanding
        # reads before any rank starts overwriting this buffer.
        stream = torch.cuda.current_stream(self.storage.device)
        if stream != self.stream:
            stream.wait_stream(self.stream)
            self.stream = stream
        self.handle.barrier(channel=0)
        return self.storage[:rows]


class _MulticastGather(_PrefillMulticastBuffer):
    def borrow(self, local, rows):
        if self.handle is None:
            return None
        output = self._acquire(rows)
        torch.ops.symm_mem.multimem_all_gather_out(
            local.contiguous(), self.group_name, output
        )
        return output


class _PullReduceScatter(_PrefillMulticastBuffer):
    # Reserve the last row for private 128-byte CTA semaphores. The gathered
    # input can still be live during the shared expert's down projection.
    capacity = _PULL_RS_MAX_ROWS + 1

    @torch.inference_mode(False)
    def __init__(self, tp_group, device):
        super().__init__(tp_group, device)
        if self.handle is None:
            return
        from sglang.kernels.ops.communication import sp_collective
        from sglang.kernels.ops.communication.all_reduce import Communicator, PullPlane

        self.storage[-1].zero_()
        offset = self.storage[:-1].nbytes
        self.world_size = tp_group.world_size
        self.mc_ptr = int(self.handle.multicast_ptr)
        semaphores = [
            self.handle.get_buffer(rank, [self.storage.nbytes], torch.uint8)[
                offset:
            ].view(-1, 128)
            for rank in range(tp_group.world_size)
        ]
        self.comm = Communicator(
            pull=PullPlane(
                tp_group.rank_in_group,
                tp_group.world_size,
                semaphores=semaphores,
                mc_semaphore=self.mc_ptr + offset,
                default_blocks=_PULL_RS_BLOCKS,
            )
        )
        # Bind our own communicator without changing the process-wide SP
        # registry or sharing barriers with overlapping routed experts.
        self.reduce = sp_collective._jit_module(tp_group.world_size).reduce_scatter_pull

    def project(self, x, weight):
        assert x.shape[0] <= _PULL_RS_MAX_ROWS
        partial = self._acquire(x.shape[0])
        torch.mm(x, weight.T, out=partial)
        output = x.new_empty((x.shape[0] // self.world_size, _MULTICAST_WIDTH))
        # This pull kernel uses multimem.ld_reduce.add.acc::f32 for BF16.
        self.reduce(
            self.comm,
            partial.view(-1),
            output.view(-1),
            None,
            False,
            self.mc_ptr,
            _PULL_RS_BLOCKS,
            1024,
        )
        return output


class _SeqShard:
    def __init__(self, num_tokens: int, group) -> None:
        self.group = group
        self.num_tokens = num_tokens
        self.rows = -(-num_tokens // group.world_size)
        self.padded_tokens = self.rows * group.world_size
        self.first_row = group.rank_in_group * self.rows
        self.num_real_rows = min(max(num_tokens - self.first_row, 0), self.rows)
        self._multicast = (
            envs.SGLANG_OPT_ERGO_MULTICAST_GATHER.get()
            and group.world_size == 8
            and _ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS
            <= num_tokens
            <= _MULTICAST_MAX_ROWS
            and current_arch().is_sm(10, 3)
            and not is_deterministic_inference_enabled()
            and hasattr(torch.ops.symm_mem, "multimem_all_gather_out")
        )
        self._pull_rs = (
            envs.SGLANG_OPT_ERGO_PULL_RS.get()
            and group.world_size == 8
            and _ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS <= num_tokens <= _PULL_RS_MAX_ROWS
            and current_arch().is_sm(10, 3)
            and not is_deterministic_inference_enabled()
        )
        # The fused kernel pads inside each shard, preserving ownership of
        # real rows. Reuse descriptors by padded size to amortize setup.
        self._cache_rs = envs.SGLANG_OPT_ERGO_CACHE_RS_DESCRIPTORS.get()
        aligned = self.rows >= 768 and self.rows % 128 == 0
        cached = self._cache_rs and (
            self.rows == 512
            or (512 < self.rows <= 1024 and envs.SGLANG_OPT_ERGO_PADDED_GEMM_RS.get())
        )
        self._fuse_gemm_rs = (
            envs.SGLANG_OPT_ERGO_GEMM_RS.get()
            and group.world_size == 8
            and (aligned or cached)
            and current_arch().is_sm(10, 3)
            and not is_deterministic_inference_enabled()
        )

    def shard(self, full: torch.Tensor) -> torch.Tensor:
        return self.pad_rows(full[self.first_row : self.first_row + self.num_real_rows])

    def pad_rows(self, local: torch.Tensor) -> torch.Tensor:
        if local.shape[0] == self.rows:
            return local
        padded = local.new_zeros((self.rows, *local.shape[1:]))
        padded[: local.shape[0]] = local
        return padded

    def pad(self, full: torch.Tensor) -> torch.Tensor:
        if full.shape[0] == self.padded_tokens:
            return full
        padded = full.new_empty((self.padded_tokens, *full.shape[1:]))
        padded[: full.shape[0]] = full
        padded[full.shape[0] :].zero_()
        return padded

    def borrow_layer_input(self, local: torch.Tensor) -> torch.Tensor:
        """Consume on this stream before the next layer input is gathered.

        The exit gathers in gather_outputs must retain independent storage.
        """
        if (
            self._multicast
            and local.is_cuda
            and local.dtype == torch.bfloat16
            and local.shape == (self.rows, _MULTICAST_WIDTH)
        ):
            group = self.group.device_group
            workspaces = get_buffer("ergo_multicast_gathers", dict)
            key = (group, local.device)
            if key not in workspaces:
                workspaces[key] = _MulticastGather(self.group, local.device)
            gathered = workspaces[key].borrow(local, self.padded_tokens)
            if gathered is not None:
                return gathered
        return layernorm_sp.all_gather_token_rows(local, group=self.group)

    def row_parallel(
        self, linear: _lin.RowParallelLinear, x: torch.Tensor
    ) -> torch.Tensor:
        x = self.pad(x)
        if (
            (self._fuse_gemm_rs or self._pull_rs)
            and x.shape == (self.padded_tokens, 1024)
            and x.dtype == torch.bfloat16
            and type(linear) is _lin.RowParallelLinear
            and type(linear.quant_method) is UnquantizedLinearMethod
            and linear.input_is_parallel
            and linear.bias is None
            and linear.tp_group is self.group
            and linear.weight.shape == (8192, 1024)
            and linear.weight.dtype == x.dtype
            and linear.weight.is_contiguous()
        ):
            if self._fuse_gemm_rs:
                from sglang.kernels.ops.communication.sp_collective_gemm import (
                    matmul_reduce_scatter,
                )
                from sglang.srt.layers.communication.sp_collective_gemm_workspace import (
                    sp_collective_gemm_workspace,
                )

                return matmul_reduce_scatter(
                    x,
                    linear.weight,
                    self.group.device_group,
                    workspace=sp_collective_gemm_workspace,
                    cache_workspace_descriptors=self._cache_rs,
                )
            if (
                x.is_cuda
                and x.device == linear.weight.device
                and not torch.cuda.is_current_stream_capturing()
            ):
                workspaces = get_buffer("ergo_pull_rs", dict)
                key = (self.group.device_group, x.device)
                if key not in workspaces:
                    workspaces[key] = _PullReduceScatter(self.group, x.device)
                workspace = workspaces[key]
                if workspace.handle is not None:
                    return workspace.project(x, linear.weight)
        output, _ = linear(x, skip_all_reduce=True)
        return self.reduce_scatter(output)

    def reduce_scatter(self, partial: torch.Tensor) -> torch.Tensor:
        if partial.shape[0] not in (self.num_tokens, self.padded_tokens):
            raise ValueError(
                f"Expected {self.num_tokens} or {self.padded_tokens} partial rows, "
                f"got {partial.shape[0]}"
            )
        return layernorm_sp.reduce_scatter_token_rows(
            self.pad(partial), group=self.group
        )

    def gather_outputs(
        self, hidden_states: torch.Tensor, aux_hidden_states: list[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        hidden_states = layernorm_sp.all_gather_token_rows(
            hidden_states, group=self.group
        )[: self.num_tokens]
        if not aux_hidden_states:
            return hidden_states, None
        packed = layernorm_sp.all_gather_token_rows(
            pack_aux_hidden_states(aux_hidden_states), group=self.group
        )
        return hidden_states, packed[: self.num_tokens]

    def gather_prefill_outputs(self, model, hidden, aux, batch):
        projection = _local_aux.get()
        if projection is not None and projection.model is model:
            return projection.gather(self, hidden, aux, batch)
        return self.gather_outputs(hidden, aux)


def _prefill_seq_shard(
    forward_batch: ForwardBatch,
    num_tokens: int,
    *,
    min_tokens: int = _ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS,
) -> Optional[_SeqShard]:
    if (
        torch.version.hip
        or not torch.cuda.is_available()
        or forward_batch.forward_mode != ForwardMode.EXTEND
        or num_tokens < min_tokens
        or get_parallel().attn_tp_size == 1
        or is_dp_attention_enabled()
        or torch.cuda.is_current_stream_capturing()
        or is_in_prefill_graph_scope()
        or is_in_breakable_cuda_graph()
        or is_in_tc_piecewise_cuda_graph()
    ):
        return None
    return _SeqShard(num_tokens, get_parallel().attn_tp_group)


@dataclass
class _LocalAuxProjection:
    """One eager target forward, with the draft's unpadded KV placement."""

    model: ErgoModel
    num_tokens: int
    project: Callable[[torch.Tensor], torch.Tensor]
    output: Optional[torch.Tensor] = None

    @contextmanager
    def scope(self):
        token = _local_aux.set(self)
        try:
            yield self
        finally:
            _local_aux.reset(token)

    def gather(self, shard: _SeqShard, hidden, aux, batch):
        rows = _LOCAL_AUX_ROWS.get(self.num_tokens)
        if (
            rows is None
            or shard.group.world_size != 8
            or shard.num_tokens != self.num_tokens
            or batch.extend_num_tokens != self.num_tokens
            or batch.forward_mode != ForwardMode.EXTEND
            or batch.capture_hidden_mode != CaptureHiddenMode.FULL
            or batch.return_hidden_states_before_norm
            or batch.return_pooled_hidden_states
            or batch.token_indices_to_pool is not None
            or batch.multi_item_delimiter_indices is not None
            or batch.defer_logits_to_eager
            or batch.full_prefill_cuda_graph_capture
            or batch.encoder_swa_replay
            or batch.encoder_swa_compress_rows is not None
            or len(aux) != 5
            or any(
                x.shape != (shard.rows, self.model.config.hidden_size)
                or x.dtype != torch.bfloat16
                for x in aux
            )
        ):
            return shard.gather_outputs(hidden, aux)

        if rows == shard.rows:
            packed = pack_aux_hidden_states(aux)
        else:
            packed = aux[0].new_empty((rows, len(aux) * aux[0].shape[1]))
            torch.cat(aux, dim=1, out=packed[: shard.rows])
            packed[shard.rows :].zero_()
        with draft_model_scope():
            projected = self.project(packed)
        # Remove only FC padding here. The gather trims the final TP tail.
        hidden, self.output = shard.gather_outputs(hidden, [projected[: shard.rows]])
        if shard.group.rank_in_group == 0 and not self.model._local_aux_logged:
            self.model._local_aux_logged = True
            logger.info("Ergo DSpark prefill projection active before TP gather.")
        return hidden, self.output

    def consume(self, logits_output) -> bool:
        # A runner may return a full-length view. Require the same storage,
        # offset, sizes and strides, never infer projection from feature width.
        output, self.output = self.output, None
        if output is None:
            return False
        if (
            logits_output.hidden_states_token_indices is not None
            or logits_output.hidden_states is None
            or not output.is_set_to(logits_output.hidden_states)
        ):
            raise RuntimeError("DSpark projected context changed before KV injection")
        return True


class ErgoModel(nn.Module):
    def __init__(self, c: ErgoConfig, qcfg=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        # FlashInfer NVFP4 keeps its packed weights on GPU. The host planner
        # would size this checkpoint as BF16 and incorrectly request offload.
        nvfp4 = isinstance(qcfg, ModelOptMixedPrecisionConfig) and (
            qcfg.has_nvfp4_routed_experts(
                {"quantized_layers": qcfg.quantized_layers}, qcfg.get_name()
            )
        )
        plan = (
            None
            if nvfp4
            else resolve_ergo_host_backed_plan(
                c, qcfg, compute_dtype=self.compute_dtype
            )
        )
        self.gpu_expert_layers = (
            max(0, c.num_hidden_layers - c.num_dense_blocks)
            if plan is None
            else plan.gpu_expert_layers
        )
        if plan is not None and plan.host_expert_layers > 0:
            first_host_layer = c.num_dense_blocks + plan.gpu_expert_layers
            _validate_host_backed_experts(qcfg, layer_id=first_host_layer)
            parallel = get_parallel()
            validate_host_memory_for_experts(plan, rank=parallel.moe_ep_rank)
            if parallel.tp_rank == 0:
                logger.info(
                    "Host-backed Ergo experts: %d/%d routed layers on GPU, "
                    "%d in pinned host memory (min_free=%.2f GiB, "
                    "per_layer=%.2f GiB, reserved=%.2f GiB).",
                    plan.gpu_expert_layers,
                    plan.num_routed_layers,
                    plan.host_expert_layers,
                    plan.min_free_gpu_bytes / (1 << 30),
                    plan.per_layer_weight_bytes / (1 << 30),
                    plan.reserved_gpu_bytes / (1 << 30),
                )
        enable_persistent_experts = (
            plan is not None
            and resolve_ergo_persistent_experts_enabled(
                config=c,
                quant_config=qcfg,
                compute_dtype=self.compute_dtype,
                plan=plan,
                windows=DEFAULT_WINDOWS,
            )
        )
        dp, pfx = is_dp_attention_enabled(), add_prefix("tok_embeddings", prefix)
        kw = {"params_dtype": torch.float32, "use_attn_tp_group": dp, "prefix": pfx}
        self.tok_embeddings = _vpe.VocabParallelEmbedding(
            c.vocab_size, c.hidden_size, **kw
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                c,
                i,
                qcfg,
                add_prefix(f"layers.{i}", prefix),
                host_backed_experts=is_ergo_host_backed_layer(
                    c, i, self.gpu_expert_layers
                ),
                enable_persistent_experts=enable_persistent_experts,
            )
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self._prefill_seq_parallel_logged = False
        self._local_aux_logged = False
        self.aux_capture_layer_ids: tuple[int, ...] = ()
        if use_ergo_mega_moe() and c.num_experts:
            self._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        res = (
            self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        ).float()
        seq_shard = _prefill_seq_shard(forward_batch, res.shape[0])
        if seq_shard is not None:
            if not self._prefill_seq_parallel_logged:
                self._prefill_seq_parallel_logged = True
                if seq_shard.group.rank_in_group == 0:
                    logger.info(
                        "Ergo prefill sequence parallelism on: %d tokens -> %d rows per "
                        "rank (min %d tokens)",
                        res.shape[0],
                        seq_shard.rows,
                        _ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS,
                    )
            res = seq_shard.shard(res)
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(
                res,
                hidden,
                next_norms[lid],
                positions,
                forward_batch,
                seq_shard=seq_shard,
            )
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        if seq_shard is not None:
            return seq_shard.gather_prefill_outputs(self, hidden, aux, forward_batch)
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(self, config: ErgoConfig, quant_config=None, prefix: str = "") -> None:
        super().__init__()
        self.config, self.model = config, ErgoModel(config, quant_config, prefix)
        dp_lm, pfx = get_parallel().enable_dp_lm_head, add_prefix("output", prefix)
        o_kw = {"prefix": pfx, "use_attn_tp_group": dp_lm}
        self.output = _vpe.ParallelLMHead(config.vocab_size, config.hidden_size, **o_kw)
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False
        self.vr_gemm_table = _register_vr_gemm_table()

    def precompile_kernels_after_loading(self) -> None:
        if self.vr_gemm_table and precompile_splitk_tactics(
            keys={**_VR_SPLITK_CLUSTER, **_VR_SPLITK_WARP}
        ):
            logger.info(
                "Ergo SM107 BF16 GEMM table on: %d split-K tactics precompiled",
                len(_VR_SPLITK_CLUSTER) + len(_VR_SPLITK_WARP),
            )

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        h, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        lp = self.logits_processor
        return lp(input_ids, h, self.output, forward_batch, aux_hidden_states=aux)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected, loaded, local_ex = _checkpoint_weight_names(self), set(), {}
        p = get_parallel()
        for ckpt_name, weight in weights:
            m = re.fullmatch(r"(.+)\[(\d+):\d+\]", ckpt_name)
            name, first_id = (m.group(1), int(m.group(2))) if m else (ckpt_name, 0)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(f"Unexpected Ergo weight: {ckpt_name} (r={p.tp_rank})")
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            is_ex = isinstance(mod, ErgoMoEFeedForward)
            param = _expert_stack_params(mod).get(leaf) if is_ex else None
            if param is not None:
                start, end = _expert_weight_range(mod, leaf)
                seen, _ = local_ex.setdefault(name, (set(), end - start))
                nw = weight.shape[0] if weight.ndim else 0
                lo = max(first_id, start)
                hi = min(first_id + nw, end)
                dup = () if self._weights_loaded else seen.intersection(range(lo, hi))
                if dup:
                    raise ValueError(
                        f"Duplicate Ergo experts {name}: {sorted(dup)[:8]}"
                    )
                pe = mod.persistent_experts
                if pe is not None:
                    pe.load_slab(
                        leaf_name=leaf,
                        experts=weight,
                        first_expert_id=first_id,
                    )
                seen.update(_load_experts(mod, leaf, param, weight, first_id))
            else:
                _load_checkpoint_weight(mod, leaf, weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, (cov, count) in local_ex.items():
                if len(cov) != count:
                    msg = f"Ergo {name}: {len(cov)}/{count} (ep={p.moe_ep_rank})"
                    raise ValueError(msg)
                loaded.add(name)
            if missing := sorted(expected - loaded):
                raise ValueError(
                    f"Missing Ergo weights (r={p.tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()

    def post_load_weights(self) -> None:
        persistent_layers = []
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()
            elif isinstance(module, ErgoMoEFeedForward):
                if getattr(module, "persistent_experts", None) is not None:
                    persistent_layers.append(module)
        if persistent_layers:
            if not any(
                module.persistent_experts.has_loaded_slabs()
                for module in persistent_layers
            ):
                if get_parallel().tp_rank == 0:
                    logger.warning(
                        "Disabling Ergo persistent experts: weights were loaded without "
                        "checkpoint slabs; falling back to standard all-reduce EP."
                    )
                for module in persistent_layers:
                    module.persistent_experts = None
            else:
                for module in persistent_layers:
                    module.persistent_experts.finalize(
                        output_norm_scale=module.expert_output_norm.scale.data
                    )
                if (
                    init_ergo_persistent_experts_runtime(
                        group=get_parallel().attn_tp_group,
                        ep_rank=get_parallel().moe_ep_rank,
                    )
                    is None
                ):
                    for module in persistent_layers:
                        module.persistent_experts = None
        self._weights_loaded = True

    get_input_embeddings = lambda self: self.model.tok_embeddings
    lm_head = property(lambda self: self.output)
    capture_aux_hidden_states = property(lambda s: bool(s.model.aux_capture_layer_ids))
    get_embed_and_head = lambda s: (s.model.tok_embeddings.weight, s.output.weight)
    get_attention_sliding_window_size = lambda s: s.config.local_attention_window - 1

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)

    def dspark_prefill_projection(self, draft, num_tokens):
        from sglang.srt.models.dspark import DSparkDraftModel

        p = get_parallel()
        if (
            num_tokens not in _LOCAL_AUX_ROWS
            or p.tp_size != 8
            or p.attn_tp_size != 8
            or p.moe_ep_size != 8
            or p.pp_size != 1
            or p.attn_dp_enabled
            or not current_arch().is_sm(10, 3)
            or is_deterministic_inference_enabled()
            or self.logits_processor.keep_last_hidden_states
            or self.logits_processor.expected_aux_hidden_states is not None
            or self.model.compute_dtype != torch.bfloat16
            or self.config.hidden_size != 8192
            or len(self.model.aux_capture_layer_ids) != 5
            or not draft.supports_pre_gather_target_hidden_projection
            or getattr(draft.project_target_hidden, "__func__", None)
            is not DSparkDraftModel.project_target_hidden
            or draft.num_context_features != 5
            or draft.fc_tp_columns is not None
            or draft._fc_is_quantized
            or type(draft.fc) is not nn.Linear
            or draft.fc.bias is not None
            or draft.fc.weight.shape != (8192, 5 * 8192)
            or draft.fc.weight.dtype != torch.bfloat16
            or not draft.fc.weight.is_contiguous()
        ):
            return None
        return _LocalAuxProjection(self.model, num_tokens, draft.project_target_hidden)


class ErgoBlock(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        lid: int,
        qcfg,
        prefix: str,
        *,
        host_backed_experts: bool = False,
        enable_persistent_experts: bool = False,
    ) -> None:
        super().__init__()
        h, eps = c.hidden_size, c.rms_norm_eps
        self.attention_norm, self.ffn_norm = ErgoRMSNorm(h, eps), ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(c, lid, add_prefix("attention", prefix))
        self.post_attention_norm = ErgoRMSNorm(h, eps)
        self.post_attention_residual = ErgoResidual(h)
        pfx = add_prefix("feed_forward", prefix)
        if not c.num_experts or lid < c.num_dense_blocks:
            self.feed_forward = ErgoDenseFeedForward(c, not c.num_experts, pfx)
        else:
            self.feed_forward = ErgoMoEFeedForward(
                c,
                lid,
                qcfg,
                pfx,
                host_backed_weights=host_backed_experts,
                enable_persistent_experts=enable_persistent_experts,
            )
        self.post_ffn_norm = ErgoRMSNorm(h, eps)
        self.post_ffn_residual = ErgoResidual(h)

    def forward(
        self,
        res: torch.Tensor,
        x: torch.Tensor,
        next_norm: ErgoRMSNorm,
        pos: torch.Tensor,
        fb: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = self.attention(x, pos, fb, seq_shard=seq_shard)
        res, ffn_in = _blend(
            a,
            res,
            self.post_attention_norm,
            self.post_attention_residual,
            self.ffn_norm,
        )
        if (
            ffn_in.is_cuda
            and not torch.version.hip
            and ffn_in.dtype in (torch.bfloat16, torch.float16)
            and seq_shard is None
            and isinstance(self.feed_forward, ErgoMoEFeedForward)
            and ffn_in.shape[0] > 0
        ):
            shared, routed = self.feed_forward.forward_parts(ffn_in, fb)
            if shared.dtype == routed.dtype == ffn_in.dtype:
                return ergo_moe_out_norm_residual_norm(
                    shared,
                    routed,
                    res,
                    shared_norm_weight=self.feed_forward.shared_expert_output_norm.scale,
                    branch_norm_weight=self.post_ffn_norm.weight,
                    branch_coefficient=self.post_ffn_residual.branch_coefficient,
                    residual_coefficient=self.post_ffn_residual.residual_coefficient,
                    next_norm_weight=next_norm.weight,
                    eps=self.post_ffn_norm.eps,
                )
            f = fused_rmsnorm(
                shared,
                self.feed_forward.shared_expert_output_norm.scale,
                self.feed_forward.rms_norm_eps,
                post_add=routed,
            ).to(ffn_in.dtype)
        else:
            f = self.feed_forward(ffn_in, fb, seq_shard=seq_shard)
        return _blend(f, res, self.post_ffn_norm, self.post_ffn_residual, next_norm)


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, layer_id: int, prefix: str) -> None:
        super().__init__()
        h, hd, eps = c.hidden_size, c.head_dim, c.rms_norm_eps
        nh, nkv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, hd
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        kw = {"bias": False, "parallel_group": "attn_tp"}
        wp, op = add_prefix("wqkv", prefix), add_prefix("wo", prefix)
        self.wqkv = _lin.QKVParallelLinear(h, hd, nh, nkv, prefix=wp, **kw)
        wo_kw = {"prefix": op, "use_dp_attention_reduce": True, **kw}
        self.wo = _lin.RowParallelLinear(nh * hd, h, **wo_kw)
        self.q_norm, self.k_norm = ErgoRMSNorm(hd, eps), ErgoRMSNorm(hd, eps)
        r_kw = {"rotary_dim": hd, "max_position": c.max_position_embeddings}
        r_kw |= {"base": c.rope_theta, "is_neox_style": False}
        self.rotary_emb = get_rope(hd, **r_kw) if is_local else None
        gs, win = c.global_attention_scale, c.local_attention_window - 1
        g_scale = gs if not is_local and gs is not None else 1.0
        q = self.wqkv
        a_kw = {"num_kv_heads": q.num_kv_heads, "layer_id": layer_id}
        a_kw |= {"sliding_window_size": win if is_local else -1}
        a_kw["prefix"] = add_prefix("attn", prefix)
        self.attn = RadixAttention(q.num_heads, hd, hd**-0.5 * g_scale, **a_kw)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.borrow_layer_input(hidden_states)[
                : seq_shard.num_tokens
            ]
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q_size = self.wqkv.q_proj_shard_size
        kv_size = self.wqkv.kv_proj_shard_size
        if self._can_fuse_qk(qkv):
            q = self._norm_rope_store_kv(qkv, positions, forward_batch)
            if q is not None:
                attention_output = self.attn(
                    q, None, None, forward_batch, save_kv_cache=False
                )
                if seq_shard is not None:
                    return seq_shard.row_parallel(self.wo, attention_output)
                output, _ = self.wo(attention_output)
                return output
            q, k = fused_qk_rmsnorm_from_qkv(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.q_norm.eps,
                q_size=q_size,
                k_size=kv_size,
                head_dim=self.head_dim,
            )
            v = qkv[:, q_size + kv_size :]
        else:
            q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = self._norm_heads(q, self.q_norm)
            k = self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        attention_output = self.attn(q, k, v, forward_batch)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.wo, attention_output)
        output, _ = self.wo(attention_output)
        return output

    def _can_fuse_qk(self, qkv: torch.Tensor) -> bool:
        return (
            qkv.is_cuda
            and not torch.version.hip
            and qkv.ndim == 2
            and qkv.stride(1) == 1
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and self.head_dim in (64, 128, 256)
            and qkv.shape[1]
            == self.wqkv.q_proj_shard_size + 2 * self.wqkv.kv_proj_shard_size
            and all(
                norm.weight.shape == (self.head_dim,)
                and norm.weight.is_contiguous()
                and norm.weight.device == qkv.device
                for norm in (self.q_norm, self.k_norm)
            )
            and self.q_norm.weight.dtype == self.k_norm.weight.dtype
        )

    def _norm_rope_store_kv(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        if torch.cuda.get_device_capability(qkv.device)[0] < 9:
            return None
        rope = self.rotary_emb
        if rope is not None and not (
            type(rope) is RotaryEmbedding
            and not rope.is_neox_style
            and not rope.use_fallback_kernel
            and rope.rotary_dim == self.head_dim
            and rope.cos_sin_cache.dtype == torch.float32
            and rope.cos_sin_cache.is_contiguous()
            and rope.cos_sin_cache.shape[1:] == (self.head_dim,)
            and rope.cos_sin_cache.device == qkv.device
            and positions.shape == (qkv.shape[0],)
            and positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            and positions.device == qkv.device
            and not rope._force_native
        ):
            return None
        fused_kv_write_target = getattr(
            get_attn_backend(), "fused_kv_write_target", None
        )
        target = (
            fused_kv_write_target(self.attn, forward_batch)
            if fused_kv_write_target is not None
            else None
        )
        if target is None or not (
            target.cache_loc.shape == (qkv.shape[0],)
            and target.cache_loc.is_contiguous()
            and target.cache_loc.dtype in (torch.int32, torch.int64)
            and all(
                t.device == qkv.device
                for t in (
                    target.k_cache,
                    target.v_cache,
                    target.cache_loc,
                    target.k_scale,
                    target.v_scale,
                )
            )
        ):
            return None
        return fused_qk_rmsnorm_rope_kv_from_qkv(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            self.q_norm.eps,
            q_size=self.wqkv.q_proj_shard_size,
            k_size=self.wqkv.kv_proj_shard_size,
            head_dim=self.head_dim,
            k_cache=target.k_cache,
            v_cache=target.v_cache,
            cache_loc=target.cache_loc,
            k_scale=target.k_scale,
            v_scale=target.v_scale,
            positions=positions if rope is not None else None,
            cos_sin_cache=rope.cos_sin_cache if rope is not None else None,
            quantize_q=target.quantize_q,
        )

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoDenseFeedForward(nn.Module):
    def __init__(self, c: ErgoConfig, gated: bool, prefix: str) -> None:
        super().__init__()
        h = c.hidden_size
        d = c.intermediate_size if gated else c.first_dense_intermediate_size
        kw = {"bias": False, "parallel_group": "attn_tp"}
        if gated:
            p_ug = add_prefix("up_gate", prefix)
            self.up_gate = _lin.MergedColumnParallelLinear(h, [d, d], prefix=p_ug, **kw)
        else:
            p_up = add_prefix("up", prefix)
            self.up = _lin.ColumnParallelLinear(h, d, prefix=p_up, **kw)
        dn = {"prefix": add_prefix("down", prefix), "use_dp_attention_reduce": True}
        self.down, self._gated = _lin.RowParallelLinear(d, h, **dn, **kw), gated

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            hidden_states = seq_shard.borrow_layer_input(hidden_states)
        if hidden_states.shape[0] == 0:
            return hidden_states
        if self._gated:
            up_gate, _ = self.up_gate(hidden_states)
            up, gate = up_gate.chunk(2, dim=-1)
            act = up * F.silu(gate)
        else:
            up, _ = self.up(hidden_states)
            act = relu2(up, fast_math=False)
        if seq_shard is not None:
            return seq_shard.row_parallel(self.down, act)
        output, _ = self.down(act)
        return output


_PREFILL_ROUTE_ROWS = frozenset(
    (
        128,
        256,
        384,
        512,
        768,
        1024,
        1536,
        1792,
        1920,
        2040,
        2176,
        2304,
        2560,
        2816,
        3200,
    )
)


def _route_capture_segment():
    # The breakable scope also covers warmup and eager replay callbacks.
    # Only a live CUDA segment can own the fork and join.
    capture = get_breakable_capture_recorder()
    if (
        isinstance(capture, BreakableCUDAGraphCapture)
        and getattr(capture, "_stream", None) == torch.cuda.current_stream()
    ):
        return getattr(capture, "_current_graph", None)
    return None


def _can_overlap_prefill_route(
    layer: ErgoMoEFeedForward, hidden: torch.Tensor, batch: ForwardBatch
) -> bool:
    if not (
        layer.use_mega_moe
        and layer.shard_shared_expert
        and hidden.is_cuda
        and hidden.is_contiguous()
        and hidden.dtype == torch.bfloat16
        and hidden.shape[0] in _PREFILL_ROUTE_ROWS
        and hidden.shape[1:] == (8192,)
        and current_arch().is_sm(10, 3)
        and is_in_prefill_graph_scope()
        and not is_in_full_prefill_graph()
        and torch.cuda.is_current_stream_capturing()
        and layer.route_stream.device == hidden.device
        and layer.route_stream != torch.cuda.current_stream()
        and not get_forward().sp_active
        and not batch.attn_tp_sequence_sharded
        and batch.attn_cp_metadata is None
        and has_forward_context()
    ):
        return False
    # Routing resolves the live padding bound on the side stream. Only the
    # runner's direct read of the static batch scalar is safe there.
    ctx = get_forward_context()
    bound = ctx.moe_num_token_non_padded
    if (
        ctx.tbo_parent_token_range is not None
        or getattr(bound, "__self__", None) is not batch
        or getattr(bound, "__func__", None) is not ForwardBatch.moe_num_token_non_padded
        or batch.num_token_non_padded is None
        or batch.num_token_non_padded.device != hidden.device
        or batch.num_token_non_padded.numel() != 1
    ):
        return False
    p = get_parallel()
    up, down, router = layer.shared_up_proj, layer.shared_down_proj, layer.topk_router
    if not (
        p.attn_tp_size == p.moe_ep_size == p.shared_experts_tp_size == 8
        and p.attn_tp_rank == p.moe_ep_rank
        and type(up) is _lin.ColumnParallelLinear
        and type(down) is _lin.RowParallelLinear
        and up.tp_group is down.tp_group is p.attn_tp_group
        and down.reduce_results
        and type(up.quant_method) is type(down.quant_method) is UnquantizedLinearMethod
        and up.weight.shape == (1024, 8192)
        and down.weight.shape == (8192, 1024)
        and up.weight.dtype == down.weight.dtype == hidden.dtype
        and type(router) is TopK
        and getattr(layer.compute_router_logits, "__func__", None)
        is ErgoMoEFeedForward.compute_router_logits
        and router.topk_config.top_k == 8
        and router.topk_config.custom_routing_function is None
        and router.topk_config._sigmoid_pad_mask_eligible
        and not select_experts_hooks_enabled(router.topk_config)
        and not mega_moe_uses_fp8_combine()
    ):
        return False
    if (
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or any(
            m._forward_hooks or m._forward_pre_hooks or "forward" in vars(m)
            for m in (up, down, router)
        )
    ):
        return False
    experts = layer.experts
    buf = get_ergo_mega_moe_buffer(layer)
    return (
        experts.num_experts == 256
        and experts.top_k == 8
        and experts.intermediate_size_per_partition == 4096
        and buf.mma_type == "fp8xfp4"
        and buf.gathered_y.dtype == hidden.dtype
        and buf.num_max_tokens_per_rank >= hidden.shape[0] // 8
    )


class ErgoMoEFeedForward(nn.Module):
    dp_allreduce_ep: bool = False
    use_mega_moe: bool = False

    def __init__(
        self,
        c: ErgoConfig,
        lid: int,
        qcfg,
        prefix: str,
        *,
        host_backed_weights: bool = False,
        enable_persistent_experts: bool = False,
    ) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        if p.dwdp_size > 1:
            raise ValueError(
                f"Ergo MoE does not support DWDP (got dwdp_size={p.dwdp_size})."
            )
        h, ne, self.rms_norm_eps = c.hidden_size, c.num_experts, c.rms_norm_eps
        self.attn_tp_size, self.attn_tp_rank = p.attn_tp_size, p.attn_tp_rank
        self.allreduce_ep = p.moe_ep_size > 1 and get_moe_a2a_backend().is_none()
        self.dp_allreduce_ep = self.allreduce_ep and is_dp_attention_enabled()
        if (
            self.allreduce_ep
            and not self.dp_allreduce_ep
            and self.attn_tp_size != p.moe_ep_size
        ):
            raise ValueError(
                "Ergo all-reduce EP (--moe-a2a-backend none) needs every EP rank "
                "to hold all tokens: use attention TP over the whole EP group "
                "or attention DP across the EP group."
            )
        if self.dp_allreduce_ep and (
            p.attn_cp_size != 1 or p.attn_tp_size * p.attn_dp_size != p.moe_ep_size
        ):
            raise ValueError(
                "Ergo all-reduce EP with attention DP requires "
                "attn_cp_size == 1 and attn_tp_size * attn_dp_size == ep_size "
                f"(got attn_cp_size={p.attn_cp_size}, "
                f"attn_tp_size={p.attn_tp_size}, attn_dp_size={p.attn_dp_size}, "
                f"ep_size={p.moe_ep_size})."
            )
        if self.dp_allreduce_ep and envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get():
            raise ValueError(
                "Ergo all-reduce EP with attention DP requires scheduler all-gather "
                "metadata (SGLANG_SCHEDULER_SKIP_ALL_GATHER is unsupported)."
            )
        self.use_mega_moe = use_ergo_mega_moe()
        if host_backed_weights:
            _validate_host_backed_experts(qcfg, layer_id=lid)
        if self.use_mega_moe:
            check_ergo_mega_moe_parallelism()
        n_loc = ne // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * n_loc
        self.end_local_expert_id = self.first_local_expert_id + n_loc
        self.gate_kernel = nn.Parameter(torch.empty(ne, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(ne, dtype=torch.float32))
        tk = {"top_k": c.num_experts_per_tok, "layer_id": lid, "renormalize": True}
        tk |= {"scoring_func": "sigmoid", "correction_bias": self.router_bias}
        tk |= {"routed_scaling_factor": c.moe_routed_scaling_factor}
        tk |= {"apply_routed_scaling_factor_on_output": True}
        self.topk_router = TopK(**tk, output_format=TopKOutputFormat.STANDARD)
        is_mxfp8 = isinstance(qcfg, Fp8Config) and qcfg.use_mxfp8
        runner_backend = get_moe_runner_backend()
        self.quantize_experts_on_load = (
            is_mxfp8
            and not qcfg.is_checkpoint_fp8_serialized
            and (
                runner_backend.is_deep_gemm() or runner_backend.is_flashinfer_prims_ts()
            )
        )
        ex_qcfg = copy.copy(qcfg) if self.quantize_experts_on_load else qcfg
        if self.quantize_experts_on_load:
            ex_qcfg.is_checkpoint_fp8_serialized = True
        pf = lambda n: add_prefix(n, prefix)
        ex = {"num_experts": ne, "top_k": c.num_experts_per_tok, "hidden_size": h}
        ex |= {"intermediate_size": c.moe_intermediate_size, "layer_id": lid}
        ex |= {"quant_config": ex_qcfg, "prefix": pf("experts")}
        ex |= {"activation": "relu2", "is_gated": False, "inplace": False}
        self.experts = FusedMoE(
            **ex,
            no_combine=True,
            no_combine_rows=True,
            host_backed_weights=host_backed_weights,
        )
        host_weights = getattr(self.experts, "_host_backed_weights", {})
        self.host_expert_weights: dict[str, torch.Tensor] = (
            {
                "up_proj": host_weights["w13_weight"],
                "down_proj": host_weights["w2_weight"],
            }
            if host_weights
            else {}
        )
        disp = self.experts.dispatcher
        self.keeps_global_expert_ids = p.moe_ep_size > 1 and (
            getattr(disp, "skip_local_expert_mapping", False)
            or getattr(disp, "use_aiter_moe_runner", False)
        )
        if self.experts.use_flashinfer_mxfp4_moe:
            self._derived_weight_cache_error = (
                "Online weight updates are not supported for Ergo MXFP4 experts "
                "with --moe-runner-backend flashinfer_mxfp4: FlashInfer repacks "
                "weights and converts uint8 scales to shuffled FP8 views. "
                "Use --moe-runner-backend deep_gemm for online weight updates."
            )
        if isinstance(self.experts.quant_method, ModelOptNvFp4FusedMoEMethod):
            if (
                not runner_backend.is_flashinfer_trtllm()
                or not get_moe_a2a_backend().is_none()
            ):
                raise ValueError(
                    "Ergo NVFP4 requires FlashInfer TRTLLM with all-reduce EP"
                )
            if self.dp_allreduce_ep:
                raise ValueError("Ergo NVFP4 does not support attention DP")
        self.expert_output_norm = ErgoNormScale((ne, h))
        sh_tp = (p.shared_experts_tp_size or 1) > 1
        self.shard_shared_expert = sh_tp
        self.route_stream = (
            get_stream("alt")
            if self.use_mega_moe
            and sh_tp
            and not host_backed_weights
            and envs.SGLANG_OPT_ERGO_MOE_OVERLAP.get()
            else None
        )
        si = c.shared_intermediate_size
        s_kw = {"bias": False, "parallel_group": "attn_tp" if sh_tp else "replicated"}
        self.routed_scaling_factor = c.moe_routed_scaling_factor
        self.persistent_experts: ErgoPersistentExpertsWeights | None = (
            ErgoPersistentExpertsWeights(
                rank=p.moe_ep_rank,
                windows=DEFAULT_WINDOWS,
            )
            if enable_persistent_experts and not host_backed_weights
            else None
        )
        self.shared_up_proj = _lin.ColumnParallelLinear(
            h, si, prefix=pf("shared_up_proj"), **s_kw
        )
        d_kw = {"prefix": pf("shared_down_proj"), "use_dp_attention_reduce": sh_tp}
        self.shared_down_proj = _lin.RowParallelLinear(si, h, **d_kw, **s_kw)
        self.shared_expert_output_norm = ErgoNormScale((h,))
        if (
            isinstance(self.experts.quant_method, Mxfp4MoEMethod)
            and self.experts.quant_method.use_marlin
        ):
            if h % 256 != 0 or c.moe_intermediate_size % 128 != 0:
                raise ValueError(
                    "Ergo MXFP4 with --moe-runner-backend marlin requires "
                    "hidden_size divisible by 256 and moe_intermediate_size "
                    f"divisible by 128 (got hidden_size={h}, "
                    f"moe_intermediate_size={c.moe_intermediate_size})."
                )
            self._derived_weight_cache_error = (
                "Ergo MXFP4 with --moe-runner-backend marlin repacks expert "
                "weights and scales in place after loading and does not "
                "support online weight updates."
            )

    def _should_combine_shared(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> bool:
        if not self.shard_shared_expert or self.use_mega_moe or self.dp_allreduce_ep:
            return False
        # Preserve prefill reduction order.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return False
        # Oversized packed buffers spill from custom all-reduce to NCCL.
        packed_bytes = 2 * hidden_states.numel() * hidden_states.element_size()
        return packed_bytes <= _packed_allreduce_max_bytes(get_parallel().attn_tp_group)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: Optional[_SeqShard] = None,
    ) -> torch.Tensor:
        if seq_shard is not None:
            return self._seq_parallel_forward(hidden_states, forward_batch, seq_shard)
        shared, routed = self.forward_parts(hidden_states, forward_batch)
        if (
            _is_gfx95
            and shared.shape[0] > 0
            and shared.dtype == routed.dtype == hidden_states.dtype == torch.bfloat16
            and shared.is_contiguous()
            and routed.is_contiguous()
        ):
            return fused_rmsnorm(
                shared,
                self.shared_expert_output_norm.scale,
                self.rms_norm_eps,
                inplace=True,
                post_add=routed,
            )
        shared_normed = _rms_norm_rows_(
            shared, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + shared_normed.float()).to(hidden_states.dtype)

    def forward_parts(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        combine_shared = self._should_combine_shared(hidden_states, forward_batch)
        route_ready = None
        segment = None
        if (
            self.route_stream is not None
            and hidden_states.shape[0] > 0
            and get_is_capture_mode()
            and not torch.compiler.is_compiling()
            and not is_in_breakable_cuda_graph()
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
        ):
            # Fork after the previous layer has finished with the symmetric
            # buffer, before the shared projections and their TP all-reduce.
            route_ready = torch.cuda.current_stream().record_event()
        elif (
            self.route_stream is not None
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and not torch.compiler.is_compiling()
            and envs.SGLANG_OPT_ERGO_PREFILL_ROUTE_OVERLAP.get()
            and is_in_breakable_cuda_graph()
        ):
            segment = _route_capture_segment()
            if segment is not None and _can_overlap_prefill_route(
                self, hidden_states, forward_batch
            ):
                route_ready = torch.cuda.current_stream().record_event()
        if hidden_states.shape[0] == 0:
            shared = hidden_states
        else:
            shared, _ = self.shared_up_proj(hidden_states)
            shared, _ = self.shared_down_proj(
                relu2(shared, fast_math=False), skip_all_reduce=combine_shared
            )
        if self.use_mega_moe:
            # Never wait on an event from a previous segment. The route
            # stream joins the main stream before distributed MegaMoE.
            if segment is not None and segment is not _route_capture_segment():
                route_ready = None
            routed = forward_ergo_mega_moe(
                self,
                hidden_states,
                forward_batch=forward_batch,
                route_ready=route_ready,
            )
        elif self.dp_allreduce_ep:
            routed = self._forward_dp_allreduce_ep(hidden_states, forward_batch)
        elif self.allreduce_ep:
            rt = self._persistent_experts_runtime(hidden_states, forward_batch)
            if rt is not None:
                routed, shared_sum = forward_ergo_persistent_experts(
                    weights=self.persistent_experts,
                    hidden_states=hidden_states,
                    router_logits=self.compute_router_logits(hidden_states),
                    router_bias=self.router_bias,
                    shared_partial=shared if combine_shared else None,
                    routed_scaling_factor=self.routed_scaling_factor,
                    eps=self.rms_norm_eps,
                    runtime=rt,
                )
                if combine_shared:
                    shared = shared_sum
            else:
                routed = self._routed_experts(hidden_states)
                shared, routed = self._reduce_allreduce_ep(
                    shared, routed, combine_shared=combine_shared
                )
        elif self.attn_tp_size == 1:
            routed = self._routed_experts(hidden_states)
        else:
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            routed_slice = self._routed_experts(
                hidden_states.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            )
            shared, routed = self._gather_routed_slices(
                shared,
                routed_slice,
                num_tokens=hidden_states.shape[0],
                combine_shared=combine_shared,
            )
        return shared, routed

    def _seq_parallel_forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        seq_shard: _SeqShard,
    ) -> torch.Tensor:
        all_rows = (
            seq_shard.borrow_layer_input(hidden_states)
            if self.shard_shared_expert or self.allreduce_ep or self.use_mega_moe
            else None
        )
        if self.shard_shared_expert:
            shared, _ = self.shared_up_proj(all_rows)
            shared = seq_shard.row_parallel(
                self.shared_down_proj, relu2(shared, fast_math=False)
            )
        else:
            shared, _ = self.shared_up_proj(hidden_states)
            shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.use_mega_moe:
            routed = forward_ergo_mega_moe(
                self,
                all_rows[: seq_shard.num_tokens],
                forward_batch=forward_batch,
                output_shard=seq_shard,
                owner_only=(
                    envs.SGLANG_OPT_ERGO_PREFILL_OWNER.get()
                    and self.shard_shared_expert
                    and forward_batch.forward_mode == ForwardMode.EXTEND
                    and _ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS
                    <= seq_shard.num_tokens
                    <= 8192
                    and current_arch().is_sm(10, 3)
                    and not is_deterministic_inference_enabled()
                ),
            )
        elif self.allreduce_ep:
            routed = seq_shard.reduce_scatter(
                self._routed_experts(all_rows[: seq_shard.num_tokens])
            )
        else:
            routed = seq_shard.pad_rows(
                self._routed_experts(hidden_states[: seq_shard.num_real_rows])
            )
        return fused_rmsnorm(
            shared,
            self.shared_expert_output_norm.scale,
            self.rms_norm_eps,
            post_add=routed,
        ).to(hidden_states.dtype)

    def _forward_dp_allreduce_ep(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        p = get_parallel()
        tp_group = p.tp_group
        global_hidden = get_global_dp_buffer(tp_group)
        dp_gather_replicate(global_hidden, hidden_states, forward_batch)
        routed = (
            self._routed_experts(global_hidden)
            if global_hidden.shape[0]
            else global_hidden
        )
        local_group = tp_group if p.tp_size == p.attn_dp_size else p.attn_tp_group
        local_routed = get_local_dp_buffer(local_group)
        use_reduce_scatter = (
            routed.shape[0] > 0
            and forward_batch.dp_padding_mode is not None
            and forward_batch.dp_padding_mode.is_max_len()
            and can_use_dp_reduce_scatter()
            and routed.shape[0] % p.tp_size == 0
        )
        if use_reduce_scatter:
            dp_reduce_scatter_tensor(local_routed, routed)
        else:
            if routed.shape[0]:
                routed = tp_group.all_reduce(routed)
            dp_scatter(local_routed, routed, forward_batch)
        return local_routed

    def allocate_mega_moe_buffer(self):
        if getattr(self.experts, "_has_host_backed_weights", False):
            return None
        return allocate_ergo_mega_moe_buffer(self)

    def _allreduce_packed_shared_routed(
        self,
        group,
        shared: torch.Tensor,
        routed: torch.Tensor,
        first_token: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = shared.shape[0]
        with use_symmetric_memory(group):
            combined = shared.new_empty((2 * num_tokens, shared.shape[-1]))
        pack_shared_routed(combined, shared, routed, first_token)
        combined = group.all_reduce(combined)
        return combined[:num_tokens], combined[num_tokens:]

    def _reduce_allreduce_ep(
        self,
        shared: torch.Tensor,
        routed: torch.Tensor,
        *,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if routed.shape[0] == 0:
            return shared, routed
        group = get_parallel().attn_tp_group
        if combine_shared:
            return self._allreduce_packed_shared_routed(group, shared, routed, 0)
        return shared, group.all_reduce(routed)

    def _persistent_experts_runtime(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ):
        weights = getattr(self, "persistent_experts", None)
        if weights is None:
            return None
        return resolve_ergo_persistent_experts_runtime(
            weights=weights,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            topk_config=self.topk_router.topk_config,
        )

    def _gather_routed_slices(
        self,
        shared: torch.Tensor,
        routed_slice: torch.Tensor,
        *,
        num_tokens: int,
        combine_shared: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if num_tokens == 0:
            return shared, routed_slice
        q, rem = divmod(num_tokens, self.attn_tp_size)
        group = get_parallel().attn_tp_group
        if combine_shared:
            first_token = (
                self.attn_tp_rank * (q + 1)
                if self.attn_tp_rank < rem
                else rem * (q + 1) + (self.attn_tp_rank - rem) * q
            )
            # Keep shared partials separate until after reduction: RMSNorm
            # is nonlinear, while routed token slices have disjoint owners.
            return self._allreduce_packed_shared_routed(
                group, shared, routed_slice, first_token
            )
        if rem == 0:
            return shared, group.all_gather(routed_slice, dim=0)
        slice_size, h = q + 1, routed_slice.shape[-1]
        if routed_slice.shape[0] == slice_size:
            padded = routed_slice
        else:
            padded = routed_slice.new_zeros((slice_size, h))
            padded[: routed_slice.shape[0]] = routed_slice
        g = group.all_gather(padded, dim=0).view(self.attn_tp_size, slice_size, h)
        head = g[:rem].reshape(-1, h)
        routed = head if q == 0 else torch.cat((head, g[rem:, :q].reshape(-1, h)), 0)
        return shared, routed

    def _routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # DeepEP v2 reads prefill receive counts on the host between graph segments.
        if (
            is_in_breakable_cuda_graph()
            and is_in_prefill_graph_scope()
            and get_moe_a2a_backend().is_deepep_v2()
        ):
            routed = torch.empty_like(hidden_states)
            self._run_routed_experts_into(hidden_states, routed)
            return routed
        return self._run_routed_experts(hidden_states)

    @eager_on_graph
    def _run_routed_experts_into(
        self, hidden_states: torch.Tensor, routed: torch.Tensor
    ) -> None:
        # Graph capture and warmup clear the extend flag the dispatcher reads.
        with get_forward().scoped(is_extend_in_batch=True):
            routed.copy_(self._run_routed_experts(hidden_states))

    def compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return linear_bf16_fp32(hidden_states, self.gate_kernel)

    def _run_routed_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        router_logits = self.compute_router_logits(hidden_states)
        topk_output = self.topk_router(hidden_states, router_logits)
        dispatcher = self.experts.dispatcher
        dispatch_output = dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        routes = self.experts.run_moe_core(dispatch_output=dispatch_output)
        return dispatcher.combine(
            combine_input=self._finalize_routes(dispatch_output, routes)
        )

    def _local_expert_ids(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Expert ids as slots of this rank's experts.

        Ids of other ranks' experts fall outside [0, n_local), which the finalize kernels
        already treat as "not on this rank".
        """
        ids = topk_ids.to(torch.int32)
        return ids - self.first_local_expert_id if self.keeps_global_expert_ids else ids

    def _finalize_routes(
        self, d_out: DispatchOutput, routes: CombineInput | PermutedRoutes
    ) -> CombineInput:
        scales = self.expert_output_norm.scale[
            self.first_local_expert_id : self.end_local_expert_id
        ]
        if isinstance(routes, PermutedRoutes):
            finalized = expert_rmsnorm_permuted_routes(
                routes.hidden_states,
                routes.route_rows,
                routes.route_experts,
                routes.route_weights,
                scales,
                self.rms_norm_eps,
                top_k=routes.top_k,
                num_out_rows=routes.num_out_rows,
            )
            return StandardCombineInput(hidden_states=finalized)
        if isinstance(routes, StandardCombineInput):
            local_topk = d_out.topk_output
            rows = routes.hidden_states
            if (
                _is_gfx95
                and self.allreduce_ep
                and routes.route_index is None
                and rows.shape[1:] == (8, 8192)
                and rows.dtype == torch.bfloat16
                and rows.is_contiguous()
                and scales.is_contiguous()
            ):
                # AITER retains global IDs. Already-local IDs (remote = -1)
                # must index this rank's scale slice without another offset.
                first_expert = (
                    self.first_local_expert_id if self.keeps_global_expert_ids else 0
                )
                return StandardCombineInput(
                    hidden_states=finalize_local_routes(
                        rows,
                        local_topk.topk_ids,
                        local_topk.topk_weights,
                        scales,
                        first_expert,
                        self.rms_norm_eps,
                    )
                )
            local_ids = self._local_expert_ids(local_topk.topk_ids)
            if routes.route_index is not None:
                return StandardCombineInput(
                    hidden_states=_ep.expert_rmsnorm_weighted_sum_indexed(
                        routes.hidden_states,
                        routes.route_index,
                        local_ids,
                        local_topk.topk_weights.float(),
                        scales,
                        self.rms_norm_eps,
                    )
                )
            return StandardCombineInput(
                hidden_states=_ep.expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    local_ids,
                    local_topk.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                )
            )
        assert isinstance(routes, DeepEPv2CombineInput)
        if routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            return DeepEPv2CombineInput(
                _ep.expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    d_out.topk_ids.to(torch.int32),
                    routes.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                ),
                routes.topk_weights,
            )
        _ep.expert_rmsnorm_masked_inplace(
            routes.hidden_states,
            d_out.psum_num_recv_tokens_per_expert,
            scales,
            self.rms_norm_eps,
            alignment=d_out.expert_alignment,
            token_programs=min(32, max(8, -(-d_out.expected_m // 32))),
            route_weights=routes.topk_weights.float(),
        )
        return DeepEPv2CombineInput(routes.hidden_states, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight, self.eps = nn.Parameter(torch.ones(size, dtype=torch.float32)), eps

    forward = lambda s, x: F.rms_norm(x.float(), s.weight.shape, s.weight, s.eps)


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, h: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(h, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(buf, torch.empty(h, dtype=torch.float32), False)

    forward = lambda s, b, r: s.branch_coefficient * b + s.residual_coefficient * r

    def refresh_coefficients(self) -> None:
        s = self.scale.data
        sig = torch.sigmoid(s)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sig)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        hi = sig * torch.sqrt(2.0 * torch.exp(-s) + torch.exp(-2.0 * s))
        rc = torch.where(s < 1.0, torch.sqrt(1.0 - sig * sig), hi)
        self.residual_coefficient.copy_(rc)


_VR_SPLITK_CLUSTER = {
    **{
        (m, 1024, 8192): t
        for m, t in [(5, (64, 8, 8, 10)), (10, (64, 8, 4, 11))]
        + [(m, (64, 16, 4, 10)) for m in (15, 20, 25, 30)]
    },
    **{
        (m, 1280, 8192): t
        for m, t in [(4, (64, 8, 8, 10)), (5, (64, 8, 8, 10)), (8, (64, 8, 8, 10))]
        + [(m, (64, 16, 8, 12)) for m in (10, 12)]
        + [(m, (64, 16, 4, 10)) for m in (15, 16, 20, 24, 25, 28, 30, 32)]
    },
    **{
        (m, 4096, 8192): t
        for m, t in [(5, (128, 8, 4, 9)), (10, (128, 16, 4, 8))]
        + [(m, (64, 32, 2, 13)) for m in (15, 20, 25, 30)]
    },
}
_VR_SPLITK_WARP = {
    (5, 8192, 4096): (16, 8, 128, 8, 1),
    (10, 8192, 4096): (16, 16, 128, 6, 1),
}


def _register_vr_gemm_table() -> bool:
    if not current_arch().is_sm(10, 7) or is_deterministic_inference_enabled():
        return False
    register_sm107_bf16_splitk_tactics(cluster=_VR_SPLITK_CLUSTER, warp=_VR_SPLITK_WARP)
    return True


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")
_DEFAULT_PACKED_ALLREDUCE_MAX_BYTES = 16 * 1024 * 1024


def _packed_allreduce_max_bytes(group) -> int:
    # ca_comm varies across v1, v2, aiter, and CPU test doubles.
    ca_comm = getattr(group, "ca_comm", None)
    if ca_comm is not None and not getattr(ca_comm, "disabled", True):
        max_size = getattr(ca_comm, "max_size", None)
        if max_size is not None and max_size > 0:
            return max_size
    return _DEFAULT_PACKED_ALLREDUCE_MAX_BYTES


def _validate_host_backed_experts(quant_config, *, layer_id: int) -> None:
    context = (
        f"Host-backed Ergo experts "
        f"(rank={get_parallel().moe_ep_rank}, layer={layer_id})"
    )
    backend = get_moe_runner_backend()
    if not backend.is_deep_gemm():
        raise ValueError(
            f"{context} require --moe-runner-backend deep_gemm so post-load "
            f"hooks preserve host weight pointers; got {backend.value!r}."
        )
    a2a_backend = get_moe_a2a_backend()
    if a2a_backend.is_megamoe() or a2a_backend.is_flashinfer_megamoe():
        raise ValueError(
            f"{context} do not support --moe-a2a-backend {a2a_backend.value!r}; "
            "use more GPUs so all routed experts fit in GPU memory, or switch to "
            "--moe-a2a-backend deepep_v2 or none."
        )
    if quant_config is None:
        return
    if isinstance(quant_config, Fp8Config) and quant_config.use_mxfp8:
        if Fp8MoEMethod.will_convert_mxfp8_to_block(quant_config):
            raise ValueError(
                f"{context} do not support MXFP8-to-block-FP8 conversion "
                "(SGLANG_FORCE_MXFP8_BLOCK_CONVERT), which replaces "
                "host-backed weight parameters with GPU tensors after loading."
            )
        return
    if isinstance(quant_config, Mxfp4Config):
        if quant_config.is_checkpoint_mxfp4_serialized:
            return
        raise ValueError(
            f"{context} do not support online MXFP4 quantization, which repacks "
            "weights onto GPU after loading; use a static pre-quantized MXFP4 "
            "checkpoint with DeepGEMM instead."
        )
    raise ValueError(
        f"{context} only support BF16, MXFP8, and static MXFP4 checkpoints "
        f"under DeepGEMM; got {type(quant_config).__name__}."
    )


def _blend(br, res, bn: ErgoRMSNorm, blend: ErgoResidual, nn_: ErgoRMSNorm):
    if br.shape[0] == 0:
        res = blend(bn(br), res)
        return res, nn_(res).to(br.dtype)
    bc, rc = blend.branch_coefficient, blend.residual_coefficient
    return ergo_norm_residual_norm(br, res, bn.weight, bc, rc, nn_.weight, eps=bn.eps)


def _rms_norm_rows_(rows: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return rows if rows.shape[0] == 0 else fused_rmsnorm(rows, w, eps, inplace=True)


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    sfx = _SHARED_EXPERT_WEIGHT_SUFFIXES
    names = {
        n.removesuffix(".weight") if n.endswith(sfx) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex, qm = mod.experts, mod.experts.quant_method
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    if isinstance(qm, ModelOptNvFp4FusedMoEMethod):
        params |= {
            "up_proj_weight_scale": ex.w13_weight_scale,
            "up_proj_weight_scale_2": ex.w13_weight_scale_2,
            "up_proj_input_scale": ex.w13_input_scale,
            "down_proj_weight_scale": ex.w2_weight_scale,
            "down_proj_weight_scale_2": ex.w2_weight_scale_2,
            "down_proj_input_scale": ex.w2_input_scale,
        }
        return params
    online = mod.quantize_experts_on_load or isinstance(qm, Mxfp4OnlineMoEMethod)
    if not online and ex.w13_weight.element_size() == 1:
        if isinstance(qm, Fp8MoEMethod):
            s1, s2 = ex.w13_weight_scale_inv, ex.w2_weight_scale_inv
        elif isinstance(qm, Mxfp4MoEMethod):
            s1, s2 = ex.w13_weight_scale, ex.w2_weight_scale
        else:
            raise ValueError(f"Unsupported Ergo expert quant: {type(qm).__name__}")
        params |= {"up_proj_scale": s1, "down_proj_scale": s2}
    return params


def _load_checkpoint_weight(mod: nn.Module, leaf: str, weight: torch.Tensor) -> None:
    if isinstance(mod, _lin.QKVParallelLinear):
        hs = mod.head_size
        qs, kvs = mod.total_num_heads * hs, mod.total_num_kv_heads * hs
        for sid, shard in zip(("q", "k", "v"), weight.split([qs, kvs, kvs], dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, _lin.MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod,
        (
            _lin.ColumnParallelLinear,
            _lin.RowParallelLinear,
            _vpe.VocabParallelEmbedding,
        ),
    ):
        mod.weight_loader(mod.weight, weight)
    elif leaf in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf)
        lin.weight_loader(lin.weight, weight.t())
    elif leaf == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo {leaf}: {tuple(weight.shape)} != {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _expert_weight_range(mod: ErgoMoEFeedForward, leaf_name: str) -> tuple[int, int]:
    if leaf_name in ("up_proj_input_scale", "down_proj_input_scale"):
        return 0, mod.experts.num_experts
    return mod.first_local_expert_id, mod.end_local_expert_id


def _load_experts(
    mod: ErgoMoEFeedForward,
    leaf_name: str,
    param: nn.Parameter,
    experts: torch.Tensor,
    first_id: int,
) -> range:
    ex = mod.experts
    qm = ex.quant_method
    stack = getattr(mod, "host_expert_weights", {}).get(leaf_name, param.data)
    is_mxfp4_online = isinstance(qm, Mxfp4OnlineMoEMethod)
    bad_f = not (experts.is_floating_point() and param.dtype == torch.uint8)
    if is_mxfp4_online and bad_f:
        msg = f"Ergo online MXFP4 {leaf_name}: {experts.dtype}->{param.dtype}"
        raise ValueError(msg)
    if not (is_mxfp4_online or mod.quantize_experts_on_load):
        if experts.dtype != param.dtype:
            msg = f"Ergo expert {leaf_name}: {experts.dtype} != {param.dtype}"
            raise ValueError(msg)
    lo0, hi0 = _expert_weight_range(mod, leaf_name)
    lo, hi = max(first_id, lo0), min(first_id + len(experts), hi0)
    if lo >= hi:
        return range(0)
    loc_sl, loc = slice(lo - lo0, hi - lo0), experts[lo - first_id : hi - first_id]
    if isinstance(qm, ModelOptNvFp4FusedMoEMethod):
        dst = param.data[loc_sl]
        if loc.ndim == 1 and dst.shape == (loc.shape[0], 1):
            loc = loc.unsqueeze(-1)
        if loc.shape != dst.shape:
            raise ValueError(f"Ergo {leaf_name}: {loc.shape} != {dst.shape}")
        dst.copy_(loc)
        return range(lo, hi)
    # Packed weights and UE8M0 scales already store the input dim last.
    if mod.quantize_experts_on_load or is_mxfp4_online or param.element_size() != 1:
        loc = loc.transpose(1, 2)
    up = leaf_name == "up_proj"
    if is_mxfp4_online:
        qm.load_online_slab(ex, "w13_weight" if up else "w2_weight", loc_sl, loc)
    elif not mod.quantize_experts_on_load:
        stack[loc_sl].copy_(loc)
    else:
        scale = ex.w13_weight_scale_inv if up else ex.w2_weight_scale_inv
        loc = loc.to(param.device, ex.params_dtype).contiguous()
        qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
        stack[loc_sl].copy_(qw.view(loc.shape))
        scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(lo, hi)


EntryClass = ErgoForCausalLM
