# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""FullCudaGraphBackend — captures the entire model forward as one
torch.cuda.CUDAGraph per shape.
"""

from __future__ import annotations

import ctypes
import logging
from contextlib import AbstractContextManager, contextmanager, nullcontext
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.cuda_utils import (
    checkCudaErrors,
)
from sglang.srt.model_executor.runner_backend_utils.replay_hooks import (
    has_replay_hooks,
    replay_until_settled,
    save_recurrent_state,
)
from sglang.srt.model_executor.runner_backend_utils.skippable_graph_nodes import (
    SKIPPABLE,
)
from sglang.srt.model_executor.runner_utils.pool import (
    GraphPoolPrecarve,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
    release_global_graph_memory_pool,
    sync_graph_pool_reader_events,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda
from sglang.srt.utils.foundry_adapter import get_foundry_adapter
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

try:
    from cuda.bindings import driver as cuda_drv
    from cuda.bindings import runtime as cuda_rt
except ImportError:
    cuda_drv = None
    cuda_rt = None

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey


logger = logging.getLogger(__name__)

_TORCH_CUDA_GRAPH = torch.cuda.CUDAGraph
_TORCH_CUDA_STREAM = torch.cuda.Stream
_SMALL_MEMSET_MAX_BYTES = 65536
_FILL_U32_FUNCS: Dict[int, tuple[Any, Any]] = {}
_FILL_U32_PTX = (
    b"\n.version 8.0\n.target sm_80\n.address_size 64\n"
    b".visible .entry sgl_fill_u32(.param .u64 ptr, .param .u32 val, .param .u32 n) {\n"
    b"  .reg .u32 %r_tid, %r_ntid, %r_n, %r_val;\n"
    b"  .reg .u64 %r_p, %r_off;\n"
    b"  .reg .pred %cond;\n"
    b"  ld.param.u64 %r_p, [ptr];\n"
    b"  ld.param.u32 %r_val, [val];\n"
    b"  ld.param.u32 %r_n, [n];\n"
    b"  mov.u32 %r_tid, %tid.x;\n"
    b"  mov.u32 %r_ntid, %ntid.x;\n"
    b"LOOP:\n"
    b"  setp.ge.u32 %cond, %r_tid, %r_n;\n"
    b"  @%cond bra DONE;\n"
    b"  mul.wide.u32 %r_off, %r_tid, 4;\n"
    b"  add.u64 %r_off, %r_p, %r_off;\n"
    b"  st.global.u32 [%r_off], %r_val;\n"
    b"  add.u32 %r_tid, %r_tid, %r_ntid;\n"
    b"  bra LOOP;\n"
    b"DONE:\n"
    b"  ret;\n"
    b"}\n\x00"
)


def _can_rewrite_memset_nodes() -> bool:
    return (
        is_cuda()
        and cuda_rt is not None
        and cuda_drv is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 8
    )


def _get_fill_u32_func(device_index: int) -> Any:
    cached = _FILL_U32_FUNCS.get(device_index)
    if cached is not None:
        return cached[1]
    err, mod = cuda_drv.cuModuleLoadData(_FILL_U32_PTX)
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        return None
    err, fn = cuda_drv.cuModuleGetFunction(mod, b"sgl_fill_u32")
    if err != cuda_drv.CUresult.CUDA_SUCCESS:
        return None
    _FILL_U32_FUNCS[device_index] = (mod, fn)
    return fn


def _default_edge_data(edges: Any) -> bool:
    return all(e.type == 0 and e.from_port == 0 and e.to_port == 0 for e in edges)


def _rewrite_small_memset_nodes(raw_graph: int, device_index: int) -> int:
    """Replace small 1D cudaGraphNodeTypeMemset nodes with a tiny fill kernel
    node (preserving all dependencies) to avoid memset replay overhead."""
    if not _can_rewrite_memset_nodes():
        return 0
    fn = _get_fill_u32_func(device_index)
    if fn is None:
        return 0
    try:
        err, _, num_nodes = cuda_rt.cudaGraphGetNodes(raw_graph, 0)
        if err != cuda_rt.cudaError_t.cudaSuccess or num_nodes == 0:
            return 0
        err, nodes, num_nodes = cuda_rt.cudaGraphGetNodes(raw_graph, num_nodes)
        if err != cuda_rt.cudaError_t.cudaSuccess:
            return 0
        tracked_groups = SKIPPABLE._nodes.get(int(raw_graph))
        tracked_nodes = (
            {int(n) for group in tracked_groups.values() for n in group}
            if tracked_groups
            else set()
        )
        rewritten = 0
        for node in nodes:
            if int(node) in tracked_nodes:
                continue
            err, ntype = cuda_rt.cudaGraphNodeGetType(node)
            if (
                err != cuda_rt.cudaError_t.cudaSuccess
                or ntype != cuda_rt.cudaGraphNodeType.cudaGraphNodeTypeMemset
            ):
                continue
            err, mp = cuda_rt.cudaGraphMemsetNodeGetParams(node)
            if err != cuda_rt.cudaError_t.cudaSuccess or mp.height != 1:
                continue
            nbytes = int(mp.width) * int(mp.elementSize)
            if (
                nbytes == 0
                or nbytes > _SMALL_MEMSET_MAX_BYTES
                or (nbytes & 3) != 0
                or (int(mp.dst) & 3) != 0
            ):
                continue
            if mp.elementSize == 1:
                byte = int(mp.value) & 0xFF
                val32 = byte | (byte << 8) | (byte << 16) | (byte << 24)
            elif mp.elementSize == 2:
                half = int(mp.value) & 0xFFFF
                val32 = half | (half << 16)
            elif mp.elementSize == 4:
                val32 = int(mp.value) & 0xFFFFFFFF
            else:
                continue
            err, deps, edge_in, nd = cuda_rt.cudaGraphNodeGetDependencies(node, 0)
            if err != cuda_rt.cudaError_t.cudaSuccess:
                continue
            if nd > 0:
                err, deps, edge_in, nd = cuda_rt.cudaGraphNodeGetDependencies(node, nd)
                if err != cuda_rt.cudaError_t.cudaSuccess or not _default_edge_data(
                    edge_in
                ):
                    continue
            else:
                deps = []
            err, dnodes, edge_out, ndn = cuda_rt.cudaGraphNodeGetDependentNodes(node, 0)
            if err != cuda_rt.cudaError_t.cudaSuccess:
                continue
            if ndn > 0:
                err, dnodes, edge_out, ndn = cuda_rt.cudaGraphNodeGetDependentNodes(
                    node, ndn
                )
                if err != cuda_rt.cudaError_t.cudaSuccess or not _default_edge_data(
                    edge_out
                ):
                    continue
            else:
                dnodes = []
            n_u32 = nbytes >> 2
            threads = min(256, max(32, ((n_u32 + 31) // 32) * 32))
            kp = cuda_drv.CUDA_KERNEL_NODE_PARAMS()
            kp.func = fn
            kp.gridDimX, kp.gridDimY, kp.gridDimZ = 1, 1, 1
            kp.blockDimX, kp.blockDimY, kp.blockDimZ = threads, 1, 1
            kp.sharedMemBytes = 0
            c_ptr = ctypes.c_uint64(int(mp.dst))
            c_val = ctypes.c_uint32(val32)
            c_n = ctypes.c_uint32(n_u32)
            ptrs = (ctypes.c_void_p * 3)(
                ctypes.addressof(c_ptr),
                ctypes.addressof(c_val),
                ctypes.addressof(c_n),
            )
            kp.kernelParams = ctypes.cast(ptrs, ctypes.c_void_p).value
            err, knode = cuda_drv.cuGraphAddKernelNode(
                cuda_drv.CUgraph(int(raw_graph)),
                [cuda_drv.CUgraphNode(int(d)) for d in deps],
                nd,
                kp,
            )
            if err != cuda_drv.CUresult.CUDA_SUCCESS:
                continue
            if ndn > 0:
                dep_err = cuda_rt.cudaGraphAddDependencies(
                    raw_graph,
                    [cuda_rt.cudaGraphNode_t(int(knode))] * ndn,
                    dnodes,
                    edge_out,
                    ndn,
                )
                if dep_err[0] != cuda_rt.cudaError_t.cudaSuccess:
                    # Roll back the new kernel node so the graph stays untouched.
                    cuda_rt.cudaGraphDestroyNode(cuda_rt.cudaGraphNode_t(int(knode)))
                    checkCudaErrors(dep_err)
            checkCudaErrors(cuda_rt.cudaGraphDestroyNode(node))
            rewritten += 1
        return rewritten
    except RuntimeError as exc:
        cuda_rt.cudaGetLastError()
        logger.warning("Skipping small memset node rewrite: %s", exc)
        return 0


def _upload_cuda_graph(
    graph: torch.cuda.CUDAGraph, stream: Optional[torch.cuda.Stream]
) -> bool:
    """Pre-upload an instantiated CUDA graph onto the device so the first
    serving-time replay does not incur a lazy upload stall."""
    if (
        cuda_rt is None
        or not isinstance(stream, _TORCH_CUDA_STREAM)
        or not isinstance(graph, _TORCH_CUDA_GRAPH)
    ):
        return False
    try:
        graph_exec = int(graph.raw_cuda_graph_exec())
        if not graph_exec:
            return False
        checkCudaErrors(cuda_rt.cudaGraphUpload(graph_exec, stream.cuda_stream))
    except RuntimeError as exc:
        logger.warning("Skipping CUDA graph pre-upload: %s", exc)
        return False
    return True


def _allocate_output_buffer(output: Any) -> Optional[Any]:
    """Same-structure buffer for a tensor or a (nested) list/tuple of
    row-major tensors; None when any leaf is something else."""
    if torch.is_tensor(output):
        return None if output.ndim == 0 else torch.empty_like(output)
    if isinstance(output, (list, tuple)) and output:
        buffers = [_allocate_output_buffer(item) for item in output]
        if any(buffer is None for buffer in buffers):
            return None
        return tuple(buffers) if isinstance(output, tuple) else buffers
    return None


def _output_fits_buffer(output: torch.Tensor, output_buffer: Any) -> bool:
    return (
        torch.is_tensor(output_buffer)
        and output.ndim == output_buffer.ndim
        and output.shape[1:] == output_buffer.shape[1:]
        and output.shape[0] <= output_buffer.shape[0]
        and output.dtype == output_buffer.dtype
        and output.device == output_buffer.device
    )


def _copy_output_to_buffer(output: Any, output_buffer: Any) -> Optional[Any]:
    """Copy ``output`` leaf-wise into the leading rows of ``output_buffer`` and
    return the same structure of buffer views; None when it does not fit."""
    if torch.is_tensor(output):
        if not _output_fits_buffer(output, output_buffer):
            return None
        shared_output = output_buffer[: output.shape[0]]
        shared_output.copy_(output)
        return shared_output
    if isinstance(output, (list, tuple)):
        if not isinstance(output_buffer, (list, tuple)) or len(output) != len(
            output_buffer
        ):
            return None
        shared = [
            _copy_output_to_buffer(item, buffer)
            for item, buffer in zip(output, output_buffer)
        ]
        if any(item is None for item in shared):
            return None
        return tuple(shared) if isinstance(output, tuple) else shared
    return None


class FullCudaGraphBackend(BaseGraphBackend):
    """One torch.cuda.CUDAGraph per shape; attention metadata is
    captured inside the graph. Memory-saver-aware.
    """

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        reuse_output_buffer: bool = False,
    ) -> None:
        self._graphs: Dict[Any, torch.cuda.CUDAGraph] = {}
        self._outputs: Dict[Any, Any] = {}
        self._capture_inputs: Dict[Any, Any] = {}
        self._pool = None
        self._cuda_graph_runner = cuda_graph_runner
        self._device_module = cuda_graph_runner.device_module
        self._tp_group = get_parallel().tp_group
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._precarve = GraphPoolPrecarve()
        self._reuse_output_buffer = reuse_output_buffer
        self._output_buffer: Optional[Any] = None
        self._warmed_up_bucket = False
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver and envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get()
        )

    @contextmanager
    def capture_session(self, stream: torch.cuda.Stream):
        if self._pool is None:
            self._pool = get_or_create_global_graph_memory_pool(
                self._device_module, holder=self
            )
        set_graph_pool_id(self._pool)
        self._capture_stream = stream
        try:
            yield
        finally:
            self._capture_stream = None
            # A failed first warmup leaves no graph keeping the pool alive.
            if not self._graphs:
                self.cleanup()

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        foundry = get_foundry_adapter()
        if foundry.enabled:
            # CUDA graph persistence: SAVE captures and archives this shape;
            # LOAD restores it. None: Foundry fell back, capture natively.
            persisted = foundry.capture_one(
                shape_key=shape_key,
                forward_fn=forward_fn,
                pool=self._pool,
                stream=self._capture_stream,
            )
            if persisted is not None:
                self._graphs[shape_key], self._outputs[shape_key] = persisted
                # Restored kernels read the same dummy-batch tensors as captured ones.
                self._capture_inputs[shape_key] = capture_inputs
                return
        # When per-bs capture traces are enabled (--enable-profile-cuda-graph +
        # SGLANG_GRAPH_BATCH_CAPTURE), the runner created a scheduled
        # torch profiler (wait=2, active=1) and exposed it as _profiler. We step()
        # past the two warmup runs so only the capture run is recorded, and each
        # captured shape produces its own trace via the profiler's on_trace_ready.
        # With --enable-profile-cuda-graph alone the runner leaves _profiler None
        # (its unscheduled profiler records the whole capture in one pass), so no
        # stepping happens here.
        runner = self._cuda_graph_runner
        profiler = (
            getattr(runner, "_profiler", None)
            if getattr(runner, "enable_profile_cuda_graph", False)
            else None
        )

        # Two warmups on the first bucket so kernels are loaded and one-time setup
        # is paid before capture; subsequent buckets on the same path run one warmup
        # (unless the scheduled profiler expects wait=2).
        num_warmups = 1 if (self._warmed_up_bucket and profiler is None) else 2
        warmup_output = None
        for warmup_step in range(num_warmups):
            self._device_module.synchronize()
            self._tp_group.barrier()
            with self._precarve.measure():
                output = forward_fn()
            if self._reuse_output_buffer and warmup_step == num_warmups - 1:
                warmup_output = output
            del output
            if profiler is not None:
                profiler.step()
            if post_warmup_hook is not None:
                post_warmup_hook()
        self._warmed_up_bucket = True

        if self._reuse_output_buffer and self._output_buffer is None:
            # Prefill captures the largest shape first and replays one shape at
            # a time, so all graphs can share this eager-tail input buffer.
            self._output_buffer = _allocate_output_buffer(warmup_output)
            self._reuse_output_buffer = self._output_buffer is not None
        del warmup_output

        # A kept raw graph lets replay switch regions off (SKIPPABLE) or rewrite
        # small 1D memset nodes into a faster fill kernel before instantiation.
        rewrite_memset = _can_rewrite_memset_nodes()
        keep_graph = (SKIPPABLE.keep_graph and SKIPPABLE.supported) or rewrite_memset
        graph = (
            torch.cuda.CUDAGraph(keep_graph=True)
            if keep_graph
            else torch.cuda.CUDAGraph()
        )

        graph_ctx: Callable[..., AbstractContextManager]
        if (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        ):
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
                # replays read capture-time state from the pool, so a pause must back it up
                enable_cpu_backup=True,
            )
        else:
            graph_ctx = self._device_module.graph

        with (
            graph_pool_capture_scope(),
            graph_ctx(cuda_graph=graph, pool=self._pool, stream=self._capture_stream),
            SKIPPABLE.capturing() if keep_graph else nullcontext(),
        ):
            self._precarve.mint()
            out = forward_fn()
            if self._reuse_output_buffer:
                output_buffer = self._output_buffer
                assert output_buffer is not None
                shared_output = _copy_output_to_buffer(out, output_buffer)
                self._reuse_output_buffer = shared_output is not None
                if shared_output is not None:
                    out = shared_output

        if rewrite_memset and isinstance(graph, _TORCH_CUDA_GRAPH):
            _rewrite_small_memset_nodes(
                graph.raw_cuda_graph(), torch.cuda.current_device()
            )
        if keep_graph and isinstance(graph, _TORCH_CUDA_GRAPH):
            graph.instantiate()
        _upload_cuda_graph(graph, self._capture_stream)

        if profiler is not None:
            profiler.step()

        self._graphs[shape_key] = graph
        self._outputs[shape_key] = out
        # Captured kernels can read tensors owned only by the dummy batch.
        self._capture_inputs[shape_key] = capture_inputs

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        graph = self._graphs[shape_key]
        SKIPPABLE.apply(graph)
        with graph_pool_replay_scope():
            if not has_replay_hooks():
                graph.replay()
            else:  # a step may need replaying (paged experts' disk tier)
                restore = save_recurrent_state(
                    self._cuda_graph_runner.model_runner.req_to_token_pool,
                    static_forward_batch.req_pool_indices,
                )
                graph.replay()
                replay_until_settled(graph.replay, restore)
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        sync_graph_pool_reader_events()
        for graph in self._graphs.values():
            SKIPPABLE.forget(graph)
            graph.reset()
        self._graphs.clear()
        self._outputs.clear()
        self._capture_inputs.clear()
        self._output_buffer = None
        self._warmed_up_bucket = False
        release_global_graph_memory_pool(self._pool, holder=self)
        self._pool = None
