# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_config_hybrid_model,
    make_request,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    OffloadingConnectorScheduler,
)
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.kv_offload.abstract import make_offload_key
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus


def make_connector(cache_config, world_size=1):
    manager = CPUOffloadingManager(block_size=4, num_blocks=64)
    spec = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(world_size=world_size),
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        ),
        kv_cache_config=cache_config,
        hash_block_size=4,
        gpu_block_size=[
            g.kv_cache_spec.block_size for g in cache_config.kv_cache_groups
        ],
        block_size_factor=1,
        get_manager=lambda: manager,
    )
    init_none_hash(sha256)
    return OffloadingConnectorScheduler(spec)


def seed(connector, keys):
    manager = connector.manager
    job = manager.prepare_store(keys)
    assert job is not None
    manager.complete_store(job.keys_to_store)


@pytest.mark.parametrize(
    ("kind", "resident", "tokens", "expected"),
    [
        ("mamba", [2], 17, 12),  # can recover an isolated checkpoint
        ("mamba", [1, 3], 16, 8),  # full-prompt state cannot provide last-token logits
        ("mamba", [], 17, 0),
        ("sliding_window", [2, 3], 17, 16),
        ("sliding_window", [0, 2], 17, 4),  # gap within the required window
        ("sliding_window", [2, 3], 16, 15),  # keep the final token for logits
    ],
)
def test_common_checkpoint(kind, resident, tokens, expected):
    config = make_kv_cache_config_hybrid_model(4, 20, 2, kind)
    if kind == "mamba":
        for group in config.kv_cache_groups[1:]:
            group.kv_cache_spec = replace(group.kv_cache_spec, mamba_cache_mode="align")
    connector = make_connector(config)
    req = make_request("r", list(range(tokens)), 4, sha256)
    keys = [make_offload_key(h, 0) for h in req.block_hashes]
    for g in (1, 2):
        keys.extend(make_offload_key(req.block_hashes[i], g) for i in resident)
    seed(connector, keys)
    assert connector.get_num_new_matched_tokens(req, 0) == (expected, bool(expected))


def test_full_groups_of_different_sizes_can_load_part_of_a_resident_chunk():
    config = make_kv_cache_config(8, 20)
    config.kv_cache_groups.extend(make_kv_cache_config(4, 20).kv_cache_groups)
    connector = make_connector(config)
    req = make_request("r", list(range(17)), 4, sha256)
    keys = [make_offload_key(h, 0) for h in req.block_hashes[1::2]]
    keys.extend(make_offload_key(h, 1) for h in req.block_hashes[:3])
    seed(connector, keys)
    # The 8-token group can supply tokens 9..12 from its second CPU chunk.
    assert connector.get_num_new_matched_tokens(req, 0) == (12, True)
    cache = KVCacheManager(
        config, max_model_len=32, enable_caching=True, hash_block_size=4
    )
    connector.gpu_cache = cache
    assert (
        cache.allocate_slots(
            req, 0, num_external_computed_tokens=12, delay_cache_blocks=True
        )
        is not None
    )
    connector.update_state_after_alloc(req, cache.get_blocks(req.request_id), 12)
    (job,) = connector._current_batch_load_jobs.values()
    assert list(job.transfer_spec[1].group_sizes) == [2, 3]


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ((1, 2, 3), (2, 3), 0),  # two chunks cannot supply a 9-token window
        ((1, 2, 3), (0, 1, 2), 0),  # neither window works at the other's end
        ((0, 1, 2, 3), (0, 1, 2), 12),
        ((1, 2, 3), (0, 1, 2, 3), 16),
    ],
)
def test_sliding_window_rounding_and_cross_group_convergence(first, second, expected):
    config = make_kv_cache_config_hybrid_model(4, 32, 2, "sliding_window")
    for group in config.kv_cache_groups[1:]:
        group.kv_cache_spec = replace(group.kv_cache_spec, sliding_window=9)
    connector = make_connector(config)
    req = make_request("window", list(range(17)), 4, sha256)

    for group, indices in enumerate((range(4), first, second)):
        seed(connector, [make_offload_key(req.block_hashes[i], group) for i in indices])
    assert connector.get_num_new_matched_tokens(req, 0) == (expected, bool(expected))


@pytest.mark.parametrize(("window_indices", "expected"), [((2, 3), 0), ((1, 2, 3), 28)])
def test_window_starts_one_chunk_earlier_at_a_partial_right_edge(
    window_indices, expected
):
    config = make_kv_cache_config_hybrid_model(8, 32, 2, "sliding_window")
    config.kv_cache_groups[0] = make_kv_cache_config(4, 32).kv_cache_groups[0]
    connector = make_connector(config)
    req = make_request("partial", list(range(33)), 4, sha256)
    seed(connector, [make_offload_key(h, 0) for h in req.block_hashes[:7]])
    for group in (1, 2):
        seed(
            connector,
            [
                make_offload_key(req.block_hashes[2 * i + 1], group)
                for i in window_indices
            ],
        )
    assert connector.get_num_new_matched_tokens(req, 0) == (expected, bool(expected))
    if expected:
        cache = KVCacheManager(
            config, max_model_len=40, enable_caching=True, hash_block_size=4
        )
        connector.gpu_cache = cache
        assert (
            cache.allocate_slots(
                req, 0, num_external_computed_tokens=expected, delay_cache_blocks=True
            )
            is not None
        )
        connector.update_state_after_alloc(
            req, cache.get_blocks(req.request_id), expected
        )
        (job,) = connector._current_batch_load_jobs.values()
        assert list(job.transfer_spec[1].block_indices) == [0, 1, 1]
        assert list(job.transfer_spec[1].group_sizes) == [7, 3, 3]


def test_partial_prompt_window_loads_only_allocated_suffix_and_preserves_gpu_hits():
    config = make_kv_cache_config_hybrid_model(4, 40, 3, "sliding_window")
    cache = KVCacheManager(
        config, max_model_len=32, enable_caching=True, hash_block_size=4
    )
    connector = make_connector(config)
    connector.gpu_cache = cache
    req = make_request("mixed", list(range(16)), 4, sha256)
    prime = make_request("prime", list(range(16)), 4, sha256)
    cache.allocate_slots(prime, 8)
    cache.free(prime)
    local, local_tokens = cache.get_computed_blocks(req)
    assert local_tokens == 8
    for group in range(3):
        seed(connector, [make_offload_key(h, group) for h in req.block_hashes[2:]])
    # A concurrent load of skipped history does not delay the request.
    assert connector._blocks_being_loaded is not None
    connector._blocks_being_loaded.add(make_offload_key(req.block_hashes[0], 1))
    assert connector.get_num_new_matched_tokens(req, local_tokens) == (7, True)
    live_key = make_offload_key(req.block_hashes[3], 2)
    connector._blocks_being_loaded.add(live_key)
    assert connector.get_num_new_matched_tokens(req, local_tokens) == (None, False)
    connector._blocks_being_loaded.remove(live_key)
    assert (
        cache.allocate_slots(
            req,
            0,
            local_tokens,
            local,
            num_external_computed_tokens=7,
            delay_cache_blocks=True,
        )
        is not None
    )
    table = cache.get_blocks(req.request_id)
    # A live row before the external interval can lose its reusable hash. It
    # still belongs to the request and must never become a DMA destination.
    retained = table.blocks[1][1]
    assert not retained.is_null and retained.ref_cnt > 0
    cache.block_pool.evict_blocks({retained.block_id})
    assert retained.block_hash is None
    connector.update_state_after_alloc(req, table, 7)
    assert connector.get_num_new_matched_tokens(req, local_tokens) == (None, False)
    (job,) = connector._current_batch_load_jobs.values()
    gpu = job.transfer_spec[1]
    assert list(gpu.block_indices) == [2, 2, 2]
    assert list(gpu.group_sizes) == [2, 2, 2]
    assert list(gpu.block_ids) == [
        b.block_id for group in table.blocks for b in group[2:4]
    ]


def test_mixed_restore_reserves_local_hits_in_all_groups(monkeypatch):
    config = make_kv_cache_config_hybrid_model(4, 32, 3)
    cache = KVCacheManager(
        config, max_model_len=32, enable_caching=True, hash_block_size=4
    )
    connector = make_connector(config)
    pool = cache.block_pool
    connector.gpu_cache = cache
    tokens = list(range(9))
    prime = make_request("prime", tokens, 4, sha256)
    assert cache.allocate_slots(prime, 4) is not None
    cache.free(prime)
    req = make_request("hit", tokens, 4, sha256)
    local, local_len = cache.get_computed_blocks(req)
    assert local_len == 4
    promised = [group[0] for group in local.blocks]
    keys = [block.block_hash for block in promised]
    assert all(keys) and all(block.ref_cnt == 0 for block in promised)
    seed(
        connector,
        [make_offload_key(req.block_hashes[1], i) for i in range(len(keys))],
    )
    assert connector.get_num_new_matched_tokens(req, local_len) == (4, True)

    allocate = pool.get_new_blocks

    def checked_allocate(count):
        if count:
            assert all(block.ref_cnt > 0 for block in promised)
        return allocate(count)

    monkeypatch.setattr(pool, "get_new_blocks", checked_allocate)
    slots = cache.allocate_slots(
        req,
        0,
        num_new_computed_tokens=local_len,
        new_computed_blocks=local,
        num_external_computed_tokens=4,
        delay_cache_blocks=True,
    )
    assert slots is not None
    table = cache.get_blocks(req.request_id)
    assert [group[0].block_hash for group in table.blocks] == keys
    assert all(block.ref_cnt == 1 for block in promised)
    connector.update_state_after_alloc(req, table, 4)
    _, job = next(iter(connector._current_batch_load_jobs.items()))
    assert list(job.transfer_spec[1].block_ids) == [
        group[1].block_id for group in table.blocks
    ]


def test_cpu_suffix_load_keeps_the_gpu_prefix_and_deduplicates_another_reader():
    config = make_kv_cache_config(4, 12)
    connector = make_connector(config)
    cache = KVCacheManager(
        config, max_model_len=48, enable_caching=True, hash_block_size=4
    )
    connector.gpu_cache = cache
    tokens = list(range(9))
    prime = make_request("prime", tokens, 4, sha256)
    (first,) = cache.allocate_slots(prime, 4).blocks[0]
    cache.free(prime)

    req = make_request("r", tokens, 4, sha256)
    other = make_request("other", tokens, 4, sha256)
    seed(connector, [make_offload_key(req.block_hashes[1], 0)])
    local, n_local = cache.get_computed_blocks(req)
    assert local.blocks[0] == [first] and n_local == 4
    assert connector.get_num_new_matched_tokens(req, n_local) == (4, True)
    cache.allocate_slots(
        req, 0, n_local, local, num_external_computed_tokens=4, delay_cache_blocks=True
    )
    rows = cache.get_blocks(req.request_id)
    connector.update_state_after_alloc(req, rows, 4)
    jid, job = next(iter(connector._current_batch_load_jobs.items()))
    gpu = job.transfer_spec[1]
    assert rows.blocks[0][0] is first and first.ref_cnt == 1
    (restored,) = rows.blocks[0][1:]
    assert list(gpu.block_ids) == [restored.block_id] and list(gpu.block_indices) == [1]
    assert connector.get_num_new_matched_tokens(other, n_local) == (None, False)
    connector.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=OffloadingWorkerMetadata({jid: 1}))
    )
    assert first.ref_cnt == 1 and restored.ref_cnt == 1
    cache.free(req)


@pytest.mark.parametrize("load", [True, False])
def test_native_dma_holds_rows_after_abort_until_every_worker_completes(load):
    config = make_kv_cache_config(4, 12)
    connector = make_connector(config, world_size=2)
    cache = KVCacheManager(
        config, max_model_len=48, enable_caching=True, hash_block_size=4
    )
    connector.gpu_cache = cache
    req = make_request("r", list(range(5)), 4, sha256)
    key = make_offload_key(req.block_hashes[0], 0)
    if load:
        seed(connector, [key])
        assert connector.get_num_new_matched_tokens(req, 0) == (4, True)
        cache.allocate_slots(
            req, 0, num_external_computed_tokens=4, delay_cache_blocks=True
        )
        connector.update_state_after_alloc(req, cache.get_blocks(req.request_id), 4)
        jobs = connector._current_batch_load_jobs
    else:
        assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
        blocks = cache.allocate_slots(req, 4)
        output = SimpleNamespace(
            scheduled_new_reqs=[
                SimpleNamespace(req_id=req.request_id, block_ids=blocks.get_block_ids())
            ],
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[], new_block_ids=[], resumed_req_ids=set()
            ),
            num_scheduled_tokens={req.request_id: 4},
        )
        jobs = connector._build_store_jobs(output)
    (job_id,) = jobs
    (row,) = cache.get_blocks(req.request_id).blocks[0]
    req.status = RequestStatus.FINISHED_ABORTED
    assert connector.request_finished(req) == (False, None)
    cache.free(req)
    ack = KVConnectorOutput(
        kv_connector_worker_meta=OffloadingWorkerMetadata({job_id: 1})
    )
    connector.update_connector_output(ack)
    assert row.ref_cnt == 1 and connector.has_pending_transfers
    connector.update_connector_output(ack)
    assert row.ref_cnt == 0 and not connector.has_pending_transfers
    assert connector.manager.lookup([key]) == 1
