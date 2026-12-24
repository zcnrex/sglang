# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for selector capture setup, replay and eager fallback."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as dflash


def test_replay_dynamic_inputs_and_output_ownership():
    graph = object.__new__(dflash._SelectorAcceptGraphs)
    graph.candidates = torch.zeros((3, 4), dtype=torch.long)
    graph.logits = torch.zeros((12, 16))
    graph.ids = torch.zeros((3, 3, 2), dtype=torch.long)
    graph.q = torch.zeros_like(graph.ids, dtype=torch.float32)
    graph.temps = torch.zeros((3, 1))
    outputs = tuple(torch.ones(2, dtype=torch.int32) for _ in range(3))
    replay = Mock()
    graph.graphs = {2: (SimpleNamespace(replay=replay), outputs)}
    buffers = [graph.candidates, graph.logits, graph.ids, graph.q, graph.temps]
    inputs = [torch.ones_like(t[:8] if t is graph.logits else t[:2]) for t in buffers]
    first = graph.try_replay(*inputs)
    for tensor in inputs + list(outputs):
        tensor.fill_(2)
    second = graph.try_replay(*inputs)
    for dst, src in zip(buffers, inputs, strict=True):
        assert torch.equal(dst[: len(src)], src)
    for a, b in zip(first, second, strict=True):
        assert (a == 1).all() and (b == 2).all()
    for i, tensor in enumerate(inputs):
        for bad in (tensor[:-1], tensor.half()):
            changed = inputs.copy()
            changed[i] = bad
            assert graph.try_replay(*changed) is None
    assert replay.call_count == 2


@pytest.mark.parametrize("case", ["seeded", "top_p", "cutoff", "unsupported", "off"])
def test_selector_eager_fallback(monkeypatch, case):
    worker = object.__new__(dflash.DFlashWorkerV2)
    worker._draft_probs_buf = None
    worker._block_verification = True
    replay = Mock(return_value=None)
    if case != "off":
        worker._selector_accept_graphs = SimpleNamespace(try_replay=replay)
    eager = Mock(return_value=(torch.ones(2), torch.ones(2), torch.zeros(2)))
    monkeypatch.setattr(dflash, "accept_sampling", eager)
    worker._selector_sampling_accept(
        candidates=torch.ones((2, 4), dtype=torch.long),
        next_token_logits=torch.ones((8, 16)),
        candidate_ids=torch.zeros((2, 3, 1), dtype=torch.long),
        q_rows=torch.ones((2, 3, 1)),
        sampling_info=SamplingBatchInfo(
            vocab_size=16,
            temperatures=torch.ones((2, 1)),
            facts=SamplingFacts(seeded=case == "seeded", need_top_p=case == "top_p"),
        ),
        draft_input=None,
        cutoff_verify_lens=torch.ones(2) if case == "cutoff" else None,
    )
    assert replay.call_count == int(case == "unsupported")
    eager.assert_called_once()
    assert not worker._draft_probs_buf.count_nonzero()


@pytest.mark.parametrize("case", ["headroom", "oom", "ready"])
def test_capture_budget_and_scratch(monkeypatch, case):
    worker = object.__new__(dflash.DFlashWorkerV2)
    worker.device = "cuda"
    worker.block_size = 8
    worker.selector = SimpleNamespace(top_k=32)
    worker.model_runner = SimpleNamespace(
        decode_cuda_graph_capture_bs=[1, 8, 32],
        max_running_requests=128,
        model_config=SimpleNamespace(vocab_size=163840),
    )
    scratch = worker._draft_probs_buf = object()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    free = (1 if case == "headroom" else 3) * 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, free))
    monkeypatch.setattr(dflash, "get_or_create_global_graph_capture_stream", object)
    capture = Mock(side_effect=torch.OutOfMemoryError if case == "oom" else None)
    monkeypatch.setattr(dflash, "_SelectorAcceptGraphs", capture)
    worker._init_selector_accept_graphs()
    assert worker._draft_probs_buf is scratch
    if case == "headroom":
        capture.assert_not_called()
    else:
        assert capture.call_args.args[1] == 16
    assert (worker._selector_accept_graphs is not None) == (case == "ready")


@pytest.mark.parametrize("case", ["warmup_oom", "capture_oom", "invalidated"])
def test_failed_capture_joins_stream_and_restores_eager_scratch(monkeypatch, case):
    current, capture = Mock(), Mock()
    worker = object.__new__(dflash.DFlashWorkerV2)
    # CPU tensors exercise the actual worker constructor and error paths.
    worker.device = "cpu"
    worker.block_size = 4
    worker.selector = SimpleNamespace(top_k=32)
    worker.model_runner = SimpleNamespace(
        decode_cuda_graph_capture_bs=[1],
        max_running_requests=1,
        model_config=SimpleNamespace(vocab_size=163840),
    )
    scratch = worker._draft_probs_buf = object()
    failure = (
        RuntimeError("capture invalidated")
        if case == "invalidated"
        else torch.OutOfMemoryError()
    )

    def sample(**kwargs):
        if case == "warmup_oom" or worker._draft_probs_buf is not None:
            raise failure
        worker._draft_probs_buf = object()

    worker._selector_sampling_accept = sample
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (3 * 1024**3, 0))
    monkeypatch.setattr(
        dflash, "get_or_create_global_graph_capture_stream", lambda: capture
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", object)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", object)
    monkeypatch.setattr(torch.cuda, "graph", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kw: nullcontext())
    if case == "invalidated":
        with pytest.raises(RuntimeError, match="capture invalidated"):
            worker._init_selector_accept_graphs()
    else:
        worker._init_selector_accept_graphs()
    capture.wait_stream.assert_called_once_with(current)
    current.wait_stream.assert_called_once_with(capture)
    assert worker._selector_accept_graphs is None
    assert worker._draft_probs_buf is scratch
