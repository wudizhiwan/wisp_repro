# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from math import lcm
from typing import Any, NamedTuple

from vllm.distributed.kv_events import BlockRemoved, BlockStored, KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.utils import yield_req_data
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorMetadata
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
    TransferJob,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import (
    ChunkedLocalAttentionSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.abstract import (
    OffloadingManager,
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.mediums import GPULoadStoreSpec
from vllm.v1.kv_offload.spec import OffloadingSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass(slots=True)
class TransferJobStatus:
    """Tracks scheduler-side state for a single transfer job."""

    req_id: ReqId
    # Number of workers still pending. Starts at num_workers,
    # decremented as each worker reports completion. Job is done at 0.
    pending_count: int
    # Offload keys this job covers; passed to manager.complete_*().
    keys: set[OffloadKey]
    is_store: bool
    # Physical rows protected until completion. Without a bound scheduler pool,
    # the native reuse fence tracks only store sources.
    gpu_block_ids: list[int] | None = None


class GroupOffloadConfig(NamedTuple):
    group_idx: int
    gpu_block_size: int
    offloaded_block_size: int
    hash_block_size_factor: int
    kv_cache_spec: KVCacheSpec

    def window_blocks(self, end_tokens: int | None = None) -> int | None:
        """CPU chunks needed at the right edge of a hit, or None for full attention."""
        layout = self.kv_cache_spec
        size = self.offloaded_block_size
        if isinstance(layout, SlidingWindowSpec):
            window = layout.sliding_window
            if end_tokens is not None:
                # The DMA includes the whole rightmost chunk. Allocation keeps
                # the window at the actual token boundary, possibly a chunk left.
                window = max(window, window - 1 + (-end_tokens % size))
            return cdiv(window, size)
        if isinstance(layout, ChunkedLocalAttentionSpec):
            return cdiv(layout.attention_chunk_size, size)
        if isinstance(layout, MambaSpec):
            return 1
        return None


class SchedulerOffloadConfig(NamedTuple):
    kv_group_configs: tuple[GroupOffloadConfig, ...]
    block_size_factor: int
    num_workers: int

    @classmethod
    def from_spec(cls, spec: OffloadingSpec) -> "SchedulerOffloadConfig":
        groups = []
        for idx, (group, gpu_size) in enumerate(
            zip(spec.kv_cache_config.kv_cache_groups, spec.gpu_block_size, strict=True)
        ):
            layout = group.kv_cache_spec
            if isinstance(layout, UniformTypeKVCacheSpecs):
                layout = next(iter(layout.kv_cache_specs.values()))
            size = gpu_size * spec.block_size_factor
            groups.append(
                GroupOffloadConfig(
                    idx, gpu_size, size, size // spec.hash_block_size, layout
                )
            )
        return cls(
            num_workers=spec.vllm_config.parallel_config.world_size,
            kv_group_configs=tuple(groups),
            block_size_factor=spec.block_size_factor,
        )


@dataclass
class RequestGroupState:
    offload_keys: list[OffloadKey] = field(default_factory=list)
    block_ids: list[int] = field(default_factory=list)
    # index of next block (of size offloaded_block_size) to offload
    next_stored_block_idx: int = 0


@dataclass(slots=True)
class RequestOffloadState:
    config: SchedulerOffloadConfig
    req: Request
    group_states: tuple[RequestGroupState, ...] = field(init=False)
    # number of hits in the GPU cache
    num_locally_computed_tokens: int = 0
    # In-flight job IDs. Per the connector's invariant, at any given time
    # this contains either a single load job, or one or more store jobs.
    transfer_jobs: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.group_states = tuple(
            RequestGroupState() for _ in self.config.kv_group_configs
        )

    def update_offload_keys(self) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            for req_block_hash in islice(
                self.req.block_hashes,
                group_config.hash_block_size_factor * len(group_state.offload_keys)
                + group_config.hash_block_size_factor
                - 1,
                None,
                group_config.hash_block_size_factor,
            ):
                group_state.offload_keys.append(
                    make_offload_key(req_block_hash, group_config.group_idx)
                )

    def update_block_id_groups(
        self, new_block_id_groups: tuple[list[int], ...] | None
    ) -> None:
        if new_block_id_groups is None:
            return

        assert len(new_block_id_groups) == len(self.group_states)
        for group_state, new_blocks in zip(self.group_states, new_block_id_groups):
            group_state.block_ids.extend(new_blocks)

    def advance_stored_idx(self, num_offloadable_tokens: int) -> None:
        for group_config, group_state in zip(
            self.config.kv_group_configs, self.group_states
        ):
            num_blocks = num_offloadable_tokens // group_config.offloaded_block_size
            group_state.next_stored_block_idx = num_blocks


class OffloadingConnectorScheduler:
    """Implementation of Scheduler side methods"""

    def __init__(self, spec: OffloadingSpec):
        self.config = SchedulerOffloadConfig.from_spec(spec)
        self.manager: OffloadingManager = spec.get_manager()

        self.gpu_cache: KVCacheManager | None = None
        groups = self.config.kv_group_configs
        full_groups = tuple(g for g in groups if g.window_blocks() is None)
        self._window_groups = tuple(
            sorted(
                (g for g in groups if g.window_blocks() is not None),
                key=lambda g: g.window_blocks() or 0,
                reverse=True,
            )
        )
        self._lookup_groups = full_groups + self._window_groups
        # This engine stores recurrent checkpoints only at complete chunk ends.
        # Attention chunks can serve a hit ending inside a resident chunk.
        self._state_alignment = lcm(
            *(
                g.offloaded_block_size
                for g in groups
                if isinstance(g.kv_cache_spec, MambaSpec)
            )
        )

        self._req_status: dict[ReqId, RequestOffloadState] = {}
        self._current_batch_load_jobs: dict[int, TransferJob] = {}
        self._current_batch_jobs_to_flush: set[int] = set()
        # if GPU prefix caching is enabled,
        # track loaded blocks to avoid redundant loads
        self._blocks_being_loaded: set[OffloadKey] | None = (
            set() if spec.vllm_config.cache_config.enable_prefix_caching else None
        )

        # Job ID counter shared by loads and stores.
        self._job_counter: int = 0
        self._jobs: dict[int, TransferJobStatus] = {}

        # block_id -> pending store job_ids. Populated only for finished
        # requests (running-request blocks are protected by their ref_cnt).
        self._block_id_to_pending_jobs: dict[int, set[int]] = {}

    def _generate_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    @property
    def has_pending_transfers(self) -> bool:
        return bool(self._jobs)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded beyond the
        num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            A tuple with the following elements:
                - The number of tokens that can be loaded beyond what is
                  already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if tokens will be loaded asynchronously
                  (between scheduler steps).
        """
        if req_status := self._req_status.get(request.request_id):
            if req_status.transfer_jobs:
                return None, False
            # make sure block IDs are cleared
            for group_state in req_status.group_states:
                group_state.block_ids.clear()
        else:
            req_status = RequestOffloadState(config=self.config, req=request)
            self._req_status[request.request_id] = req_status

        req_status.update_offload_keys()
        req_status.num_locally_computed_tokens = num_computed_tokens

        if request.skip_reading_prefix_cache:
            return 0, False

        for gs in req_status.group_states:
            self.manager.touch(gs.offload_keys)

        hit_tokens = self._lookup(req_status)
        return hit_tokens, bool(hit_tokens)

    def _sliding_window_lookup(
        self, keys: list[OffloadKey], window: int, initial_window: int
    ) -> int | None:
        """End of the rightmost usable run. GPU hits cover the left edge."""
        consecutive = 0
        required = initial_window
        deferred = False
        for idx in range(len(keys) - 1, -1, -1):
            hit = self.manager.lookup((keys[idx],))
            if hit:
                consecutive += 1
                if consecutive == required:
                    return None if deferred else idx + required
            else:
                deferred |= hit is None
                consecutive = 0
                required = window
        return None if deferred else consecutive

    def _lookup(self, req_status: RequestOffloadState) -> int | None:
        local = req_status.num_locally_computed_tokens
        # As in upstream OffloadingConnector, leave the last prompt token for
        # logits before looking up a window. This can move its left edge.
        end = req_status.req.num_tokens - bool(self._window_groups)
        end -= end % self._state_alignment
        hit_tokens = 0
        deferred = False
        groups = self._lookup_groups
        while groups:
            current_groups, groups = groups, ()
            checked_window = False
            for group in current_groups:
                size = group.offloaded_block_size
                keys = req_status.group_states[group.group_idx].offload_keys
                end = min(end, len(keys) * size)
                if end - local < size:
                    return 0
                start = local // size
                candidates = keys[start : cdiv(end, size)]
                window = group.window_blocks()
                if window is None:
                    hits = self.manager.lookup(candidates)
                else:
                    initial_window = group.window_blocks(end)
                    assert initial_window is not None
                    hits = self._sliding_window_lookup(
                        candidates, window, initial_window
                    )
                if hits == 0:
                    return 0
                if hits is None:
                    deferred = True
                else:
                    end = min(end, (start + hits) * size)
                    end -= end % self._state_alignment

                new_hit_tokens = end - local
                if new_hit_tokens < size:
                    return 0
                if new_hit_tokens < hit_tokens:
                    if deferred:
                        # A smaller boundary may exclude the pending key.
                        deferred = False
                        groups = self._lookup_groups
                    elif checked_window and not groups:
                        # A later group shortened an already checked window.
                        groups = self._window_groups
                checked_window |= window is not None
                hit_tokens = new_hit_tokens

        if deferred:
            return None
        if self._blocks_being_loaded:
            for group in self.config.kv_group_configs:
                size = group.offloaded_block_size
                stop = cdiv(end, size)
                start = local // size
                window = group.window_blocks(end)
                if window is not None:
                    start = max(start, stop - window)
                keys = req_status.group_states[group.group_idx].offload_keys
                if not self._blocks_being_loaded.isdisjoint(keys[start:stop]):
                    return None
        return hit_tokens

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ):
        if num_external_tokens == 0:
            return

        req_status = self._req_status[request.request_id]

        num_locally_computed_tokens = req_status.num_locally_computed_tokens
        num_cached_tokens = num_locally_computed_tokens + num_external_tokens

        params = request.kv_transfer_params
        do_remote_decode = params is not None and params.get("do_remote_decode")

        keys_to_load: list[OffloadKey] = []
        dst_block_ids: list[int] = []
        # per group
        group_sizes: list[int] = []
        block_indices: list[int] = []
        for group_config, group_state, group_blocks in zip(
            self.config.kv_group_configs,
            req_status.group_states,
            blocks.blocks,
        ):
            gpu_block_size = group_config.gpu_block_size
            offloaded_block_size = group_config.offloaded_block_size
            offload_keys = group_state.offload_keys
            num_gpu_blocks = cdiv(num_cached_tokens, gpu_block_size)

            assert len(group_blocks) >= num_gpu_blocks
            load_start = num_gpu_blocks
            # A retained sparse row inside the local prefix can legitimately
            # have no hash. Only the newly allocated suffix is a DMA target.
            for i in range(
                cdiv(num_locally_computed_tokens, gpu_block_size), num_gpu_blocks
            ):
                block = group_blocks[i]
                if not block.is_null and block.block_hash is None:
                    load_start = i
                    break

            num_pending_gpu_blocks = num_gpu_blocks - load_start

            num_blocks = cdiv(num_cached_tokens, offloaded_block_size)
            assert len(offload_keys) >= num_blocks
            if num_pending_gpu_blocks:
                start_block_idx = load_start // self.config.block_size_factor
                keys_to_load.extend(offload_keys[start_block_idx:num_blocks])

            dst_block_ids.extend(
                block.block_id for block in group_blocks[load_start:num_gpu_blocks]
            )
            group_sizes.append(num_pending_gpu_blocks)
            block_indices.append(load_start)

            if not do_remote_decode:
                # For P/D prefill requests (do_remote_decode=True), we do
                # NOT skip saving the hit prefix, as we need to stream the
                # entire KV cache so a remote decode node can consume it.
                group_state.next_stored_block_idx = num_blocks

        # Fence dst blocks against finished-request pending stores.
        if (
            self._block_id_to_pending_jobs
            and not self._block_id_to_pending_jobs.keys().isdisjoint(dst_block_ids)
        ):
            self._current_batch_jobs_to_flush.update(
                jid
                for bid in dst_block_ids
                for jid in self._block_id_to_pending_jobs.get(bid, ())
            )

        src_spec = self.manager.prepare_load(keys_to_load)
        dst_spec = GPULoadStoreSpec(
            dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
        )

        load_job_id = self._generate_job_id()
        self._current_batch_load_jobs[load_job_id] = TransferJob(
            req_id=request.request_id,
            transfer_spec=(src_spec, dst_spec),
        )
        # a load can only be issued when no other jobs are pending.
        assert not req_status.transfer_jobs
        req_status.transfer_jobs.add(load_job_id)
        self._jobs[load_job_id] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=set(keys_to_load),
            is_store=False,
            gpu_block_ids=dst_block_ids if self.gpu_cache is not None else None,
        )
        self._pin_gpu_blocks(dst_block_ids)

        if self._blocks_being_loaded is not None:
            self._blocks_being_loaded.update(keys_to_load)

    def _pin_gpu_blocks(self, ids: list[int]) -> None:
        # The request owns these rows at submission. A second reference prevents
        # expert borrow, SWA recycle and STW relocation until the DMA completes.
        if self.gpu_cache is not None:
            pool = self.gpu_cache.block_pool
            blocks = [pool.blocks[i] for i in ids]
            assert all(not b.is_null and b.ref_cnt > 0 for b in blocks)
            pool.touch(blocks)

    def _build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
    ) -> dict[int, TransferJob]:
        block_size_factor = self.config.block_size_factor
        store_jobs: dict[int, TransferJob] = {}
        # iterate over both new and cached requests
        for req_id, new_block_id_groups, preempted in yield_req_data(scheduler_output):
            req_status = self._req_status[req_id]
            req_status.update_offload_keys()
            req = req_status.req

            if preempted:
                for group_state in req_status.group_states:
                    group_state.block_ids.clear()

            if new_block_id_groups:
                if self.gpu_cache is None:
                    req_status.update_block_id_groups(new_block_id_groups)
                # Fence new blocks against in-flight stores.
                if self._block_id_to_pending_jobs:
                    new_blocks_flat = [
                        bid for new_blocks in new_block_id_groups for bid in new_blocks
                    ]
                    if not self._block_id_to_pending_jobs.keys().isdisjoint(
                        new_blocks_flat
                    ):
                        self._current_batch_jobs_to_flush.update(
                            jid
                            for bid in new_blocks_flat
                            for jid in self._block_id_to_pending_jobs.get(bid, ())
                        )

            # Only inspect the newly completed range of the scheduler's live
            # table. Its entries reflect both null holes and STW renames.
            live = self.gpu_cache.get_blocks(req_id).blocks if self.gpu_cache else None
            num_scheduled_tokens = scheduler_output.num_scheduled_tokens[req_id]
            num_tokens_after_batch = req.num_computed_tokens + num_scheduled_tokens
            # with async scheduling, some tokens may be missing
            num_offloadable_tokens = min(num_tokens_after_batch, req.num_tokens)

            # Filter out blocks skipped due to sliding window attention / SSM
            candidates: dict[OffloadKey, tuple[int, int, list[int]]] = {}
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                num_blocks = num_offloadable_tokens // group_config.offloaded_block_size
                start_block_idx = group_state.next_stored_block_idx
                if num_blocks <= start_block_idx:
                    continue
                offload_keys = group_state.offload_keys[start_block_idx:num_blocks]
                # A null slot has no payload. In particular a recurrent group can
                # have interior holes. Never publish a partially initialized CPU
                # chunk if the offload granularity spans multiple GPU blocks.
                for idx, key in enumerate(offload_keys, start_block_idx):
                    first = idx * block_size_factor
                    stop = first + block_size_factor
                    if live is None:
                        ids = group_state.block_ids[first:stop]
                    else:
                        rows = live[group_config.group_idx][first:stop]
                        ids = [row.block_id for row in rows]
                    assert len(ids) == block_size_factor
                    if all(ids):
                        candidates[key] = (group_config.group_idx, first, ids)

            if not candidates:
                req_status.advance_stored_idx(num_offloadable_tokens)
                continue

            store_output = self.manager.prepare_store(list(candidates))
            if store_output is None:
                logger.warning("Request %s: cannot store blocks", req_id)
                continue

            if not store_output.keys_to_store:
                req_status.advance_stored_idx(num_offloadable_tokens)
                continue

            for group_state in req_status.group_states:
                self.manager.touch(group_state.offload_keys)

            keys_to_store = set(store_output.keys_to_store)

            group_count = len(self.config.kv_group_configs)
            group_sizes = [0] * group_count
            block_indices = [0] * group_count
            src_block_ids: list[int] = []
            for key in store_output.keys_to_store:
                group, first, ids = candidates[key]
                if not group_sizes[group]:
                    block_indices[group] = first
                group_sizes[group] += len(ids)
                src_block_ids.extend(ids)
            req_status.advance_stored_idx(num_offloadable_tokens)

            src_spec = GPULoadStoreSpec(
                src_block_ids, group_sizes=group_sizes, block_indices=block_indices
            )
            dst_spec = store_output.store_spec

            job_id = self._generate_job_id()
            # a store can only be issued when no load is pending.
            if req_status.transfer_jobs:
                any_jid = next(iter(req_status.transfer_jobs))
                assert self._jobs[any_jid].is_store
            req_status.transfer_jobs.add(job_id)
            self._jobs[job_id] = TransferJobStatus(
                req_id=req_id,
                pending_count=self.config.num_workers,
                keys=set(keys_to_store),
                is_store=True,
                gpu_block_ids=src_block_ids,
            )

            self._pin_gpu_blocks(src_block_ids)
            store_jobs[job_id] = TransferJob(
                req_id=req_id, transfer_spec=(src_spec, dst_spec)
            )

            logger.debug(
                "Request %s offloading %s blocks upto %d tokens (job %d)",
                req_id,
                len(keys_to_store),
                num_offloadable_tokens,
                job_id,
            )

        return store_jobs

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        for req_id in scheduler_output.preempted_req_ids or ():
            req_status = self._req_status.get(req_id)
            if req_status is None or not req_status.transfer_jobs:
                continue
            any_jid = next(iter(req_status.transfer_jobs))
            assert self._jobs[any_jid].is_store
            self._current_batch_jobs_to_flush.update(req_status.transfer_jobs)

        meta = OffloadingConnectorMetadata(
            load_jobs=self._current_batch_load_jobs,
            store_jobs=self._build_store_jobs(scheduler_output),
            jobs_to_flush=self._current_batch_jobs_to_flush,
        )
        self._current_batch_load_jobs = {}
        self._current_batch_jobs_to_flush = set()
        return meta

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """
        Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.
        """
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, OffloadingWorkerMetadata):
            assert meta is None
            meta = OffloadingWorkerMetadata()
        for job_id, count in meta.completed_jobs.items():
            assert count > 0
            job_status = self._jobs[job_id]
            job_status.pending_count -= count
            if job_status.pending_count > 0:
                continue
            assert job_status.pending_count == 0

            if self.gpu_cache is not None:
                pool = self.gpu_cache.block_pool
                pool.free_blocks(pool.blocks[i] for i in job_status.gpu_block_ids or ())
            if job_status.is_store:
                self.manager.complete_store(job_status.keys)
            else:
                self.manager.complete_load(job_status.keys)
                if self._blocks_being_loaded:
                    self._blocks_being_loaded.difference_update(job_status.keys)

            req_status = self._req_status[job_status.req_id]
            if self._block_id_to_pending_jobs and req_status.req.is_finished():
                for bid in job_status.gpu_block_ids or ():
                    pending = self._block_id_to_pending_jobs[bid]
                    pending.remove(job_id)
                    if not pending:
                        del self._block_id_to_pending_jobs[bid]

            del self._jobs[job_id]
            req_status.transfer_jobs.remove(job_id)
            if not req_status.transfer_jobs and req_status.req.is_finished():
                del self._req_status[job_status.req_id]

    def request_finished(
        self,
        request: Request,
    ) -> tuple[bool, dict[str, Any] | None]:
        """
        Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.
        """
        # TODO(orozery): possibly kickoff offload for last block
        # which may have been deferred due to async scheduling
        req_status = self._req_status.get(request.request_id)
        if req_status is None:
            return False, None
        if not req_status.transfer_jobs:
            del self._req_status[request.request_id]
            return False, None
        # Pending stores will outlive the request's block ownership.
        # Register them so future block reuse triggers a flush.
        if self.gpu_cache is not None:
            # Physical references are released per completed job, including
            # aborted requests whose H2D transfer is still active.
            return False, None
        for job_id in req_status.transfer_jobs:
            job_status = self._jobs[job_id]
            for bid in job_status.gpu_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)
        return False, None

    def take_events(self) -> Iterable[KVCacheEvent]:
        """Take the KV cache events from the connector.

        Returns:
            A list of KV cache events.
        """
        for event in self.manager.take_events():
            hashes_by_group = defaultdict(list)
            for key in event.keys:
                hashes_by_group[get_offload_group_idx(key)].append(
                    get_offload_block_hash(key)
                )
            for gid, hashes in hashes_by_group.items():
                group_idx = gid if len(self.config.kv_group_configs) > 1 else None
                if event.removed:
                    yield BlockRemoved(
                        block_hashes=hashes, medium=event.medium, group_idx=group_idx
                    )
                else:
                    size = (
                        self.config.kv_group_configs[gid].offloaded_block_size
                        if group_idx is not None
                        else event.block_size
                    )
                    yield BlockStored(
                        block_hashes=hashes,
                        parent_block_hash=None,
                        token_ids=[],
                        lora_id=None,
                        block_size=size,
                        medium=event.medium,
                        lora_name=None,
                        group_idx=group_idx,
                    )

    def shutdown(self) -> None:
        self.manager.shutdown()
