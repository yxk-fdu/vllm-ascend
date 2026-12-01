"""Shared NZ must borrow the finalized weights without loading a checkpoint."""
import pytest
import sys
import types
import torch
from vllm_ascend.expert_offload.cpu_backend.expert_backend import CpuExpertConfig, CpuExpertBackend


def test_nz_requires_shared_weights():
    config = CpuExpertConfig(0, 3, 3, 256, 256)
    with pytest.raises(RuntimeError, match="borrow finalized DMA source owners"):
        CpuExpertBackend(config)


def test_nz_owner_is_forwarded_without_copy(monkeypatch):
    from vllm_ascend.expert_offload.cpu_backend import poll_submission

    monkeypatch.setattr(poll_submission, "prepare", lambda _: None)
    owner = object()
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return object()

    config = CpuExpertConfig(0, 3, 3, 256, 256)
    backend = CpuExpertBackend(config, native_weights=owner, wrapper_factory=factory)
    with pytest.raises(RuntimeError, match="transfer planner"):
        backend.submit(layer_idx=0, hidden_states=torch.zeros(1, 256),
                       topk_ids=torch.tensor([[0, 1, 2]]), topk_weights=torch.ones(1, 3))
    assert calls[0]["native_weights"] is owner


def test_nz_rejects_unsupported_numa_split():
    with pytest.raises(ValueError, match="one NUMA"):
        CpuExpertConfig(0, 3, 3, 256, 256, threadpool_count=2)


def test_graph_registration_retains_warmup_buffers_across_sizes(monkeypatch):
    from vllm_ascend.expert_offload.cpu_backend import expert_backend as module

    warmup4 = (object(),)
    warmup1 = (object(),)
    buffers = types.SimpleNamespace(temp_bs=4, temp_buffer=warmup4,
                                    capture_buffers={})
    fake = types.ModuleType("cpu_moe_compute.execution.buffers")
    fake.ExpertBuffers = buffers
    monkeypatch.setitem(sys.modules, "cpu_moe_compute.execution.buffers", fake)
    monkeypatch.setattr(module, "_GRAPH_PINNED_BATCH_SIZES", set())
    monkeypatch.setattr(module, "_GRAPH_BATCH_SIGNATURES", {})
    backend = object.__new__(CpuExpertBackend)
    backend.config = types.SimpleNamespace(top_k=3)
    backend._wrapper = types.SimpleNamespace(set_capture_batch_sizes=lambda sizes: None)
    backend._pin_graph_batch_size(torch.empty(4, 256))
    buffers.temp_bs, buffers.temp_buffer = 1, warmup1
    backend._pin_graph_batch_size(torch.empty(1, 256))
    assert buffers.capture_buffers[4] is warmup4
    assert buffers.capture_buffers[1] is warmup1
    # An already captured allocation must survive later temporary warmups.
    buffers.temp_bs, buffers.temp_buffer = 4, (object(),)
    backend._pin_graph_batch_size(torch.empty(4, 256))
    assert buffers.capture_buffers[4] is warmup4
