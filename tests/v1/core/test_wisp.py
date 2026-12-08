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
    assert set(pager.slots) == {1, 2, 3}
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA side stream")
def test_prefetch_and_demand_share_slots():
    weights = (torch.arange(6 * 512).reshape(6, 512).pin_memory(),)
    pager = ExpertPager(weights, 2, torch.device("cuda"))
    pager.admit({0, 1})
    pager.last_needed = {1}
    pager.prefetch([4, 3])
    assert pager.prefetched == 1
    assert set(pager.slots) == {1, 4}
    pager.admit({1, 4})
    for expert in (1, 4):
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


@pytest.mark.parametrize("failure", [torch.OutOfMemoryError, ValueError])
def test_worker_restores_all_sizes_after_failed_allocation(monkeypatch, failure):
    cfg = KVCacheConfig(9, [KVCacheTensor(90, ["a"])], [])
    methods = [SimpleNamespace(pager=SimpleNamespace(cap=3)) for _ in range(2)]
    for method in methods:
        method.resize = lambda cap, m=method: setattr(m.pager, "cap", cap)
    runner = SimpleNamespace(
        compilation_config=Mock(),
        kv_cache_config=cfg,
        cache_config=Mock(),
        release_kv_cache=Mock(),
    )
    sizes = []

    def allocate(config):
        sizes.append(config.num_blocks)
        if config.num_blocks == 6:
            raise failure("allocation failed")
        runner.kv_cache_config = config

    runner.initialize_kv_cache = allocate
    worker = SimpleNamespace(model_runner=runner, _wisp_initial_kv_config=cfg)
    monkeypatch.setattr("vllm.v1.engine.wisp._methods", lambda _: methods)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    assert not resize_worker(worker, cap=4, blocks=6)
    assert sizes == [6, 9]
    assert runner.cache_config.num_gpu_blocks == runner.kv_cache_config.num_blocks == 9
    assert [m.pager.cap for m in methods] == [3, 3]


def test_controller_waits_for_drain_and_worker_ack(monkeypatch):
    monkeypatch.setenv("WISP_DYN_WARMUP_DRAINS", "1")
    pool = BlockPool(100, enable_caching=True, hash_block_size=16)
    cfg = KVCacheConfig(100, [KVCacheTensor(1000, ["a"])], [])
    scheduler = Mock(kv_cache_config=cfg, waiting=[])
    scheduler.kv_cache_manager = SimpleNamespace(
        block_pool=pool, reset_prefix_cache=pool.reset_prefix_cache
    )
    scheduler.has_unfinished_requests.return_value = False
    worker_stats = {
        "layers": 1,
        "cap": 8,
        "min_cap": 2,
        "max_cap": 16,
        "bytes_per_cap": 100,
        "kv_page_bytes": 10,
        "kv_blocks": 100,
        "admission_blocks": 11,
    }
    rpc = Mock(side_effect=[[worker_stats], [False], [True]])
    core = SimpleNamespace(
        vllm_config=SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="OffloadingConnector", kv_connector_extra_config={}
            ),
            model_config=SimpleNamespace(
                enable_sleep_mode=False, enable_return_routed_experts=False
            ),
            cache_config=Mock(num_gpu_blocks=100),
        ),
        scheduler=scheduler,
        batch_queue=[],
        model_executor=Mock(collective_rpc=rpc),
    )
    controller = WispController(core)
    scheduler.connector.has_pending_transfers.return_value = False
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
    controller.observe(1)
    controller.on_drain()
    assert controller.cap == 16 and pool.num_gpu_blocks == cfg.num_blocks == 20
    assert cfg.kv_cache_tensors[0].size == 200
