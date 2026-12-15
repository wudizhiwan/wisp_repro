# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for token replay and WiSP benchmark accounting."""

import asyncio
import io
import json
from types import SimpleNamespace

import httpx
import pytest
import torch

from benchmarks.wisp_trace.client import completion, select
from benchmarks.wisp_trace.observer import ExpertTraffic, PrefetchMetrics
from benchmarks.wisp_trace.report import _overlap, _transfers, hit_rates, summary
from benchmarks.wisp_trace.run import check_model
from vllm.model_executor.layers.fused_moe.wisp import ExpertPager
from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import (
    BatchUpdate,
    MoveDirectionality,
    validate_logits_processors_parameters,
)
from vllm.v1.sample.logits_processor.reference import ReferenceTokenLogitsProcessor


def reference(value):
    return SamplingParams(
        max_tokens=2,
        temperature=0,
        ignore_eos=True,
        extra_args={"kwai_reference": value},
    )


@pytest.mark.parametrize(
    "value",
    [
        "",
        None,
        [],
        0,
        "{}",
        "null",
        "[]",
        "[true,0]",
        "[1]",
        "[-1,0]",
        "[1,3]",
        "[1.2,0]",
    ],
)
def test_reject_before_forward(value):
    with pytest.raises(ValueError):
        validate_logits_processors_parameters(
            [ReferenceTokenLogitsProcessor],
            reference(value),
            SimpleNamespace(get_vocab_size=lambda: 3),
        )


def test_replay_commit_and_swap():
    proc = ReferenceTokenLogitsProcessor(None, torch.device("cpu"), False)
    committed: list[int] = []
    forced = reference("[2,1]")
    proc.update_state(
        BatchUpdate(
            2, [], [(0, forced, [7], committed), (1, SamplingParams(), [6], [])], []
        )
    )
    original = torch.tensor([[2.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    for _ in range(2):
        # Several chunked prefill invocations before a sampled token commits.
        logits = proc.apply(original.clone())
        assert logits[0].argmax() == 2
        assert torch.equal(logits[1], original[1])
    committed.append(2)
    proc.update_state(BatchUpdate(2, [], [], [(0, 1, MoveDirectionality.SWAP)]))
    assert proc.apply(original.clone()).argmax(dim=1).tolist() == [0, 1]
    proc.update_state(BatchUpdate(1, [1], [], []))
    assert torch.equal(proc.apply(original.clone()), original)
    proc.update_state(BatchUpdate(1, [], [(0, forced, [7], committed)], []))
    assert proc.apply(original.clone())[0].argmax() == 1


def test_group_hits_do_not_count_as_entry_hits():
    pager = ExpertPager((torch.arange(8).reshape(4, 2),), 2, torch.device("cpu"))
    pager.admit({0})
    observer = ExpertTraffic.__new__(ExpertTraffic)
    observer.prefetch = PrefetchMetrics()
    observer.pending = {}
    observer.by_phase = {"prefill": [0] * 4}
    observer.phase = "prefill"
    observer.layer_entry(pager, [[0, 1], [1, 2], [0, 1]])
    for group in ({0, 1}, {1, 2}, {0, 1}):
        pager.admit(group)
    assert observer.by_phase["prefill"] == [3, 1, 0, 2]
    assert pager.hits == 3
    assert pager.misses - 1 == 3
    assert (
        hit_rates(
            {
                "prefill": {"cached": 1, "needed": 3},
                "decode": {"cached": 2, "needed": 2},
            }
        )["overall"]
        == 3 / 5
    )


def test_group_byte_audit(tmp_path):
    job = dict(
        job=0,
        kind="H2D",
        gpu_capacity=9,
        gpu_group_counts=[2, 1],
        gpu_blocks=[1, 4, 5],
        cpu_blocks=[0, 2, 3],
    )
    (tmp_path / "kv_jobs.jsonl").write_text(json.dumps(job))
    transfer = dict(
        job=0,
        kind="H2D",
        success=True,
        bytes=20,
        group_page_bytes=[8, 4],
        native_seconds=0.001,
    )
    cap = {"cpu_blocks": 4, "group_block_tokens": [16, 16]}
    dma = tmp_path / "dma_kv.jsonl"
    dma.write_text(json.dumps(transfer))
    assert _transfers(tmp_path, cap)[0]["H2D"]["bytes"] == 20
    dma.write_text(json.dumps(dict(transfer, bytes=24)))
    with pytest.raises(ValueError, match="Invalid transfer"):
        _transfers(tmp_path, cap)
    dma.unlink()
    with pytest.raises(ValueError, match="still pending"):
        _transfers(tmp_path, cap)


def test_sampled_overlap_counts_union(tmp_path):
    (tmp_path / "dma_expert_sample.jsonl").write_text(
        "".join(
            json.dumps(dict(gpu_start_ms=a, gpu_end_ms=b)) + "\n"
            for a, b in [(3, 7), (1, 5), (9, 10)]
        )
    )
    (tmp_path / "dma_kv.jsonl").write_text(
        json.dumps(dict(step=1, kind="H2D", gpu_start_ms=2, gpu_end_ms=8))
    )
    samples, metrics = _overlap(tmp_path, {1})
    assert samples == 3
    assert metrics["H2D_sampled_overlap_union_ms"] == 5
    assert metrics["H2D_jobs_with_cuda_sample_overlap"] == 1


def test_weight_manifest_detects_changed_model(tmp_path):
    import hashlib

    data = b"model"
    sha = hashlib.sha256(data).hexdigest()
    paths = ["config.json", "tokenizer.json", "shard.safetensors"]
    for filename in paths:
        (tmp_path / filename).write_bytes(data)
    manifest = tmp_path / "model.sha256"
    manifest.write_text("".join(f"{sha}  {p}\n" for p in paths))
    assert (
        check_model(tmp_path, manifest)
        == hashlib.sha256(manifest.read_bytes()).hexdigest()
    )
    (tmp_path / paths[-1]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        check_model(tmp_path, manifest)


@pytest.mark.parametrize("ids,ref", [([2, 1], [2, 1]), ([1], None), ([2, 0], [2, 1])])
def test_sse_tokens_and_native_probe(ids, ref):
    def respond(request):
        assert request.headers["X-Request-Id"] == "r"
        body = {
            "choices": [{"token_ids": ids, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": len(ids)},
        }
        return httpx.Response(200, text=f"data: {json.dumps(body)}\n\ndata: [DONE]\n\n")

    async def run():
        r = dict(rid="r", prompt=2, output=len(ids), ref=ref)
        async with httpx.AsyncClient(
            base_url="http://mock", transport=httpx.MockTransport(respond)
        ) as c:
            return await completion(c, r, b"{}", io.StringIO())

    if ref is not None and ids != ref:
        with pytest.raises(ValueError, match="token"):
            asyncio.run(run())
    else:
        result = asyncio.run(run())
        assert result["reference_verified"] == (ref is not None)
        assert (result["tpot_ms"] is None) == (len(ids) == 1)
        assert summary([result["tpot_ms"]])["n"] == int(len(ids) > 1)


def test_subsets_preserve_original_payloads():
    ids = ["SM15-T001", "SM15-T002", "SM01-T001", "SM02-T001", "SM06-T001", "SM32-T014"]
    sessions = [
        dict(session=x, offered_us=42, terminal_wait_ns=23)
        for x in sorted({s[:4] for s in ids})
    ]
    requests = [
        dict(session=x[:4], rid=x, turn=int(x[-3:]), slot=3 if "SM32" in x else 1)
        for x in ids
    ]
    pack = dict(sessions=sessions, requests=requests)
    subset, short = select(pack, "mini")
    assert len(subset) == 1 and short == requests[:2]
    users, five = select(pack, "short")
    assert len(users) == 4 and five == requests[:-1]
    smokes, six = select(pack, "smoke")
    assert len(smokes) == 5 and six == requests
    assert all(s["offered_us"] == s["terminal_wait_ns"] == 0 for s in smokes)
    assert select(pack, "full") == (sessions, requests)
    assert sessions[0]["offered_us"] == 42


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA expert transfers")
def test_observed_expert_copies(monkeypatch):
    from benchmarks.wisp_trace import observer

    samples = []
    monkeypatch.setattr(observer, "log", lambda name, **data: samples.append(data))
    weights = (torch.arange(65 * 32).reshape(65, 32).pin_memory(),)
    pager = ExpertPager(weights, 2, torch.device("cuda"))
    probe = ExpertTraffic([pager])
    pager.observer = probe
    probe.begin_step(1, "prefill")
    for i in range(63):
        pager.admit({i})
    pager.prefetch([63])
    probe.layer_entry(pager, [[63]])
    pager.admit({63})
    probe.collect(wait=True)
    assert probe.copies == pager.misses + pager.prefetched == 64
    assert probe.prefetch.used == probe.prefetch.correct == 1
    assert probe.size == pager.bytes_per_slot * 64
    assert len(samples) == 1 and samples[0]["speculative"]
    assert samples[0]["gpu_end_ms"] >= samples[0]["gpu_start_ms"]
    assert probe.by_phase["prefill"] in ([1, 1, 0, 0], [1, 0, 1, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Native CUDA KV transfers")
def test_observed_multigroup_roundtrip(default_vllm_config, monkeypatch):
    from benchmarks.wisp_trace import observer
    from vllm.v1.kv_offload.mediums import CPULoadStoreSpec, GPULoadStoreSpec
    from vllm.v1.kv_offload.spec import (
        CanonicalKVCacheRef,
        CanonicalKVCaches,
        CanonicalKVCacheTensor,
    )
    from vllm.v1.kv_offload.worker.cpu_gpu import CpuGpuOffloadingHandlers

    recorded = []
    monkeypatch.setattr(observer, "log", lambda name, **data: recorded.append(data))
    scheduler = SimpleNamespace(step_id=1, traffic=ExpertTraffic([]))
    widths = [128, 256]
    tensors = [
        torch.full((5, w), i + 1, device="cuda", dtype=torch.int8)
        for i, w in enumerate(widths)
    ]
    kv = CanonicalKVCaches(
        [CanonicalKVCacheTensor(x, w) for x, w in zip(tensors, widths)],
        [[CanonicalKVCacheRef(i, w)] for i, w in enumerate(widths)],
    )
    handlers = CpuGpuOffloadingHandlers(kv, 1, 5, exact_host_allocation=True)
    gpu = GPULoadStoreSpec([1, 2, 3], (1, 2), (0, 0))
    cpu = CPULoadStoreSpec([0, 1, 2])
    for job, (handler, spec, direction) in enumerate(
        [
            (handlers.gpu_to_cpu_handler, (gpu, cpu), "D2H"),
            (handlers.cpu_to_gpu_handler, (cpu, gpu), "H2D"),
        ]
    ):
        observer.ReplayScheduler._watch_dma(scheduler, handler, direction)
        assert handler.transfer_async(job, spec)
        handler.wait({job})
        assert handler.get_finished()[0].success
        if job == 0:
            for tensor in tensors:
                tensor.zero_()
            torch.accelerator.synchronize()
        assert recorded[-1]["kind"] == direction
        assert recorded[-1]["group_page_bytes"] == widths
        assert recorded[-1]["bytes"] == 640
        handler.shutdown()
    assert tensors[0][1].eq(1).all() and tensors[1][2:4].eq(2).all()
