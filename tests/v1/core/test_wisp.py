# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gzip
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers.fused_moe.wisp import (
    CoactivationPredictor,
    ExpertPager,
    PagedExperts,
    token_groups,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.engine.wisp import (
    WispController,
    kv_page_bytes,
    plan_split,
    resize_worker,
    resized_config,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor


def test_contiguous_routed_groups():
    assert list(token_groups([[3, 1], [1, 2], [4, 2], [4, 3]], 3)) == [
        (0, 2, {1, 2, 3}),
        (2, 4, {2, 3, 4}),
    ]
    assert list(token_groups([], 2)) == []
    with pytest.raises(ValueError, match="one token"):
        list(token_groups([[1, 2, 3]], 2))


def test_pager_hits_and_lru_survive_resize():
    weights = (torch.arange(16).reshape(8, 2), torch.arange(8))
    pager = ExpertPager(weights, 3, torch.device("cpu"))
    pager.admit({0, 1, 2})
    pager.admit({1, 3})
    assert pager.slots == {0: 2, 1: 1, 3: 0}
    pager.admit({1, 4})
    assert set(pager.slots) == {1, 3, 4}
    assert (pager.misses, pager.hits, pager.evictions) == (5, 2, 2)
    pager.resize(2)
    pager.resize(4)
    pager.admit({1, 3, 4, 7})
    for expert in range(8):
        slot = pager.index[expert].item()
        assert slot == pager.slots.get(expert, -1)
        if slot >= 0:
            for source, scratch in zip(weights, pager.scratch):
                torch.testing.assert_close(source[expert], scratch[slot])


def test_resident_mode_uses_identity_slots():
    weights = (torch.arange(12).reshape(6, 2), torch.arange(6))
    pager = ExpertPager(weights, 6, torch.device("cpu"))
    pager.prime_identity()
    assert pager.index.tolist() == list(range(6))
    assert pager.slots == {i: i for i in range(6)}
    for source, scratch in zip(weights, pager.scratch):
        assert torch.equal(source, scratch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA side stream")
def test_prefetch_and_demand_share_slots():
    weights = (torch.arange(6 * 512).reshape(6, 512).pin_memory(),)
    pager = ExpertPager(weights, 2, torch.device("cuda"))
    pager.admit({0, 1})
    pager.last_needed = {1}
    pager.prefetch([4, 3])
    assert pager.prefetched == 1
    assert set(pager.slots) == {1, 3}
    pager.admit({1, 3})
    for expert in (1, 3):
        assert torch.equal(
            pager.scratch[0][pager.index[expert]].cpu(), weights[0][expert]
        )


def test_online_and_warm_predictions(tmp_path, monkeypatch):
    layers = [
        SimpleNamespace(pager=SimpleNamespace(cap=2, num_experts=4, prefetch=Mock()))
        for _ in range(2)
    ]
    monkeypatch.setenv("WISP_COOCCUR_ONLINE", "1")
    monkeypatch.delenv("WISP_COOCCUR_PATH", raising=False)
    predictor = CoactivationPredictor(layers)
    predictor.observe(0, {0})
    layers[1].pager.prefetch.assert_called_with([])
    predictor.observe(1, {1, 3})
    predictor.observe(0, {0})
    layers[1].pager.prefetch.assert_called_with([1, 3])
    assert predictor.steps == 1

    table = tmp_path / "cooccur.json.gz"
    with gzip.open(table, "wt") as f:
        json.dump(
            {
                "schema_version": 1,
                "marginals": [[0, 0, 2]],
                "pairs": [[0, 0, 1, 1, 1], [0, 0, 1, 3, 2]],
            },
            f,
        )
    monkeypatch.setenv("WISP_COOCCUR_PATH", str(table))
    CoactivationPredictor(layers).observe(0, {0})
    layers[1].pager.prefetch.assert_called_with([3, 1])


def test_physical_budget_and_admission_floor():
    # A tensor shared by two layer names is one physical allocation.
    cfg = KVCacheConfig(
        10, [KVCacheTensor(100, ["a", "b"]), KVCacheTensor(50, ["c"])], []
    )
    assert kv_page_bytes(cfg) == 15
    new = resized_config(cfg, 4)
    assert [t.size for t in new.kv_cache_tensors] == [40, 20]
    assert cfg.num_blocks == 10 and cfg.kv_cache_tensors[0].size == 100
    for peak, expected in [(2, (7, 10)), (23, (3, 30)), (100, (2, 35))]:
        cap, blocks = plan_split(685, 75, 15, peak, 0.1, 10, 2, 8)
        assert (cap, blocks) == expected
        assert blocks >= 10 and 0 <= 685 - (cap * 75 + blocks * 15) < 15
    with pytest.raises(ValueError, match="whole number"):
        kv_page_bytes(KVCacheConfig(3, [KVCacheTensor(10, ["x"])], []))


def test_block_pool_resize_with_cached_and_live_blocks():
    pool = BlockPool(5, enable_caching=True, hash_block_size=16)
    null = pool.null_block
    (block,) = pool.get_new_blocks(1)
    with pytest.raises(ValueError, match="drained"):
        pool.resize_drained(3)
    pool.cached_block_hash_to_block.insert(b"prefix", block)
    pool.free_blocks([block])
    with pytest.raises(ValueError, match="prefix"):
        pool.resize_drained(3)
    assert pool.reset_prefix_cache()
    for size in (3, 8):
        pool.resize_drained(size)
        assert pool.blocks[0] is null and pool.null_block is null
        blocks = pool.get_new_blocks(size - 1)
        assert sorted(b.block_id for b in blocks) == list(range(1, size))
        pool.free_blocks(blocks)


@pytest.mark.parametrize(
    ("failure", "retry_succeeds", "sizes_expected"),
    [
        (torch.OutOfMemoryError, True, [6, 6]),
        (torch.OutOfMemoryError, False, [6, 6, 9]),
        (ValueError, False, [6, 9]),
    ],
)
def test_worker_restores_all_sizes_after_failed_allocation(
    monkeypatch, failure, retry_succeeds, sizes_expected
):
    cfg = KVCacheConfig(9, [KVCacheTensor(90, ["a"])], [])
    weights = (torch.arange(12).reshape(6, 2),)
    methods = [
        SimpleNamespace(pager=ExpertPager(weights, 3, torch.device("cpu")))
        for _ in range(2)
    ]
    for method in methods:
        method.pager.admit({1, 2, 4})
        method.resize = method.pager.resize
        method.release_scratch = PagedExperts.release_scratch.__get__(method)
    original_slots = methods[0].pager.slots.copy()
    runner = SimpleNamespace(
        compilation_config=Mock(),
        kv_cache_config=cfg,
        cache_config=Mock(),
        release_kv_cache=Mock(),
    )
    sizes = []

    def allocate(config):
        sizes.append(config.num_blocks)
        if config.num_blocks == 6 and (not retry_succeeds or len(sizes) == 1):
            raise failure("allocation failed")
        runner.kv_cache_config = config

    runner.initialize_kv_cache = allocate
    worker = SimpleNamespace(model_runner=runner, _wisp_initial_kv_config=cfg)
    monkeypatch.setattr("vllm.v1.engine.wisp._methods", lambda _: methods)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    assert resize_worker(worker, cap=2, blocks=6) == retry_succeeds
    assert sizes == sizes_expected
    cap, blocks = (2, 6) if retry_succeeds else (3, 9)
    assert (
        runner.cache_config.num_gpu_blocks
        == runner.kv_cache_config.num_blocks
        == blocks
    )
    for method in methods:
        pager = method.pager
        assert pager.cap == cap
        assert pager.slots == {e: s for e, s in original_slots.items() if s < cap}
        assert pager.index.tolist() == [pager.slots.get(e, -1) for e in range(6)]
        for expert, slot in pager.slots.items():
            assert torch.equal(pager.scratch[0][slot], weights[0][expert])


def controller_core(stats, worker_ack):
    blocks = stats["kv_blocks"]
    pool = BlockPool(blocks, enable_caching=True, hash_block_size=16)
    cfg = KVCacheConfig(
        blocks, [KVCacheTensor(blocks * stats["kv_page_bytes"], ["a"])], []
    )
    scheduler = Mock(kv_cache_config=cfg, waiting=[])
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=pool, reset_prefix_cache=pool.reset_prefix_cache
    )
    scheduler.has_unfinished_requests.return_value = False
    scheduler.connector.has_pending_transfers.return_value = False
    rpc = Mock(side_effect=[[stats], *([ack] for ack in worker_ack)])
    return SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="OffloadingConnector", kv_connector_extra_config={}
            ),
            model_config=SimpleNamespace(
                enable_sleep_mode=False, enable_return_routed_experts=False
            ),
            cache_config=Mock(num_gpu_blocks=blocks),
        ),
        scheduler=scheduler,
        batch_queue=[],
        model_executor=Mock(collective_rpc=rpc),
    )


@pytest.mark.parametrize(
    ("queue_pressure", "expected_cap", "expected_blocks"),
    [("1", 6, 120), ("0", 16, 20)],
)
def test_controller_waits_for_drain_and_worker_ack(
    monkeypatch, queue_pressure, expected_cap, expected_blocks
):
    monkeypatch.setenv("WISP_DYN_WARMUP_DRAINS", "1")
    monkeypatch.setenv("WISP_DYN_QUEUE_PRESSURE", queue_pressure)
    monkeypatch.setenv("WISP_DYN_CAP_MIN", "2")
    core = controller_core(
        dict(
            layers=1,
            cap=8,
            min_cap=2,
            max_cap=16,
            bytes_per_cap=100,
            kv_page_bytes=10,
            kv_blocks=100,
            admission_blocks=11,
        ),
        [False, True],
    )
    controller = WispController(core)
    scheduler = core.scheduler
    cfg, pool = scheduler.kv_cache_config, controller.pool
    rpc = core.model_executor.collective_rpc
    live = pool.get_new_blocks(3)
    controller.observe(1)
    controller.on_drain()
    assert controller.peak == 4 and rpc.call_count == 1
    pool.free_blocks(live)
    core.batch_queue.append(object())
    controller.on_drain()
    assert controller.peak == 4
    core.batch_queue.clear()
    scheduler.connector.has_pending_transfers.return_value = True
    controller.on_drain()  # Stores may still be in flight after the last request.
    assert controller.peak == 4 and rpc.call_count == 1
    scheduler.connector.has_pending_transfers.return_value = False
    controller.on_drain()  # Ignore the benchmark warmup.
    assert controller.peak == 0 and rpc.call_count == 1
    controller.observe(1)
    controller.on_drain()  # Worker rolled back.
    assert controller.cap == 8 and pool.num_gpu_blocks == cfg.num_blocks == 100
    rollback = scheduler.record_wisp_decision.call_args.kwargs
    assert rollback["reason"] == "rollback" and rollback["prefix_reset"]
    assert rollback["cap_from"] == rollback["cap_to"] == 8
    assert rollback["kv_from"] == rollback["kv_to"] == 100
    scheduler.waiting.append("another request")
    controller.observe(1)
    scheduler.waiting.clear()
    controller.on_drain()
    assert controller.cap == expected_cap
    decisions = [call.kwargs for call in scheduler.record_wisp_decision.call_args_list]
    assert [d["reason"] for d in decisions] == ["warmup", "rollback", "resized"]
    assert decisions[-1]["cap_to"] == expected_cap
    assert decisions[-1]["kv_to"] == expected_blocks
    assert decisions[-1]["pressure"]
    assert pool.num_gpu_blocks == cfg.num_blocks == expected_blocks
    assert cfg.kv_cache_tensors[0].size == expected_blocks * 10


def test_consecutive_resizes_count_actual_gpu_bytes(monkeypatch):
    # Qwen3.5's multi-group page does not divide evenly into an expert slot.
    monkeypatch.setenv("WISP_DYN_HEADROOM", "0.15")
    monkeypatch.setenv("WISP_DYN_QUEUE_PRESSURE", "1")
    core = controller_core(
        dict(
            layers=40,
            cap=96,
            min_cap=8,
            max_cap=256,
            bytes_per_cap=251658240,
            kv_page_bytes=21626880,
            kv_blocks=297,
            admission_blocks=10,
        ),
        [True, True],
    )
    controller = WispController(core)
    for peak, pressure, expected in [(9, False, (120, 17)), (16, True, (119, 28))]:
        held = controller.pool.get_new_blocks(peak - 1)
        if pressure:
            core.scheduler.waiting.append("waiting for KV")
        controller.observe(1)
        controller.pool.free_blocks(held)
        core.scheduler.waiting.clear()
        controller.on_drain()
        assert (controller.cap, controller.blocks) == expected


@pytest.mark.parametrize("sampled_peak", [0, 9])
def test_paper_harness_supplies_its_own_peak(monkeypatch, sampled_peak):
    monkeypatch.setenv("WISP_DYN_QUEUE_PRESSURE", "1")
    core = controller_core(
        dict(
            layers=1,
            cap=8,
            min_cap=2,
            max_cap=16,
            bytes_per_cap=100,
            kv_page_bytes=10,
            kv_blocks=100,
            admission_blocks=11,
        ),
        [True],
    )
    controller = WispController(core)
    held = controller.pool.get_new_blocks(90)
    core.scheduler.waiting.append("waiting")
    controller.observe(1)
    controller.pool.free_blocks(held)
    core.scheduler.waiting.clear()
    controller.on_drain(sampled_peak=sampled_peak)
    assert (controller.cap, controller.blocks) == (16, 20)
