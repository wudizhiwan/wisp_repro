# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 Nokia
"""WiSP MV-WSA expert/KV allocation at a drained engine barrier."""

import json
import math
import os
import time
from dataclasses import replace

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import _max_memory_usage_bytes_from_groups
from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)


def kv_page_bytes(cfg: KVCacheConfig) -> int:
    """Bytes of one scheduler block across distinct physical worker buffers."""
    if not cfg.kv_cache_tensors or cfg.num_blocks <= 0:
        raise ValueError("WiSP needs a nonempty KV pool")
    pages = [divmod(t.size, cfg.num_blocks) for t in cfg.kv_cache_tensors]
    if any(remainder for _, remainder in pages):
        raise ValueError("KV tensors must contain a whole number of pages")
    page_bytes = sum(page for page, _ in pages)
    if page_bytes <= 0:
        raise ValueError("WiSP needs physical KV storage")
    return page_bytes


def resized_config(cfg: KVCacheConfig, blocks: int) -> KVCacheConfig:
    return replace(
        cfg,
        num_blocks=blocks,
        kv_cache_tensors=[
            replace(t, size=t.size // cfg.num_blocks * blocks)
            for t in cfg.kv_cache_tensors
        ],
    )


def plan_split(budget, slot_bytes, page_bytes, peak, headroom, floor, cap_min, cap_max):
    """Keep the admission floor and allocate the remaining whole slots to experts."""
    required = max(floor, math.ceil(peak * (1 + headroom)))
    cap = max(cap_min, min(cap_max, (budget - required * page_bytes) // slot_bytes))
    return cap, (budget - cap * slot_bytes) // page_bytes


def _methods(runner):
    from vllm.model_executor.layers.fused_moe.wisp import PagedExperts

    ctx = runner.compilation_config
    return [
        method
        for name in ctx.static_all_moe_layers
        if isinstance(
            method := ctx.static_forward_context[name].quant_method, PagedExperts
        )
    ]


def worker_stats(worker) -> dict:
    runner = worker.model_runner
    methods = _methods(runner)
    pagers = [m.pager for m in methods]
    cfg = runner.kv_cache_config
    page = kv_page_bytes(cfg)
    # The runner may append KV-sharing or encoder-only layers for execution.
    # The scheduler's admission test uses the original allocation groups.
    allocation = getattr(worker, "_wisp_initial_kv_config", cfg)
    caps = sorted({p.cap for p in pagers})
    predictor = methods[0].predictor if methods else None
    return {
        "layers": len(pagers),
        "cap": caps[0] if len(caps) == 1 else None,
        "min_cap": max((m.moe.experts_per_token for m in methods), default=0),
        "max_cap": min((p.num_experts for p in pagers), default=0),
        "bytes_per_cap": sum(p.bytes_per_slot for p in pagers),
        "host_expert_bytes": sum(p.num_experts * p.bytes_per_slot for p in pagers),
        "gpu_expert_bytes": sum(p.cap * p.bytes_per_slot for p in pagers),
        "kv_blocks": cfg.num_blocks,
        "kv_page_bytes": page,
        "kv_bytes": page * cfg.num_blocks,
        "admission_blocks": 1
        + cdiv(
            _max_memory_usage_bytes_from_groups(
                worker.vllm_config, allocation.kv_cache_groups
            ),
            page,
        ),
        "hits": sum(p.hits for p in pagers),
        "misses": sum(p.misses for p in pagers),
        "evictions": sum(p.evictions for p in pagers),
        "prefetched": sum(p.prefetched for p in pagers),
        "observed_steps": predictor.steps if predictor else 0,
    }


@torch.inference_mode()
def resize_worker(worker, cap: int, blocks: int) -> bool:
    """Acknowledge the new allocation only after both sides have been rebound."""
    from vllm.distributed.kv_transfer import (
        get_kv_transfer_group,
        has_kv_transfer_group,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    runner = worker.model_runner
    initial = worker._wisp_initial_kv_config
    methods = _methods(runner)
    old_cap = methods[0].pager.cap
    old_blocks = runner.kv_cache_config.num_blocks
    connector = get_kv_transfer_group() if has_kv_transfer_group() else None
    residency = [(m.pager.slots.copy(), m.pager.ages.copy()) for m in methods]

    def apply(target_cap, target_blocks, *, from_host=False):
        cfg = resized_config(initial, target_blocks)
        if connector is not None:
            assert isinstance(connector, OffloadingConnector)
            assert connector.connector_worker is not None
            connector.connector_worker.prepare_gpu_cache_resize(cfg)
        # Release KV first so the new buffers do not require two pools' VRAM.
        runner.release_kv_cache()
        if from_host:
            # A layer-by-layer resize briefly needs both slot tensors and
            # can fragment a full card. Drop every layer before allocating
            # any replacement, then restore survivors from the host master.
            for m, (slots, ages) in zip(methods, residency):
                m.release_scratch(slots, ages)
            torch.accelerator.empty_cache()
        for m in methods:
            m.resize(target_cap)
        torch.accelerator.empty_cache()
        runner.cache_config.num_gpu_blocks = target_blocks
        runner.initialize_kv_cache(cfg)
        if cfg.needs_kv_cache_zeroing:
            runner._init_kv_zero_meta()

    try:
        apply(cap, blocks)
        return True
    except (RuntimeError, ValueError) as exc:
        retry_from_host = isinstance(exc, torch.OutOfMemoryError)
        logger.warning("WiSP incremental resize failed: %s", exc)
    # Outside the except block: failed allocations' tracebacks can hold tensors.
    if retry_from_host:
        try:
            apply(cap, blocks, from_host=True)
            return True
        except (RuntimeError, ValueError) as exc:
            logger.warning("WiSP resize from host failed: %s", exc)
    logger.warning("Restoring WiSP cap=%d blocks=%d", old_cap, old_blocks)
    apply(old_cap, old_blocks, from_host=True)
    return False


class WispController:
    def __init__(self, core):
        self.core = core
        cfg = core.vllm_config
        transfer = cfg.kv_transfer_config
        if transfer and (
            transfer.kv_connector != "OffloadingConnector"
            or transfer.kv_connector_extra_config.get("spec_name", "CPUOffloadingSpec")
            != "CPUOffloadingSpec"
        ):
            raise ValueError(
                "WiSP dynamic resize supports the native OffloadingConnector "
                "with CPUOffloadingSpec"
            )
        self.connector = core.scheduler.connector if transfer else None
        if (
            cfg.model_config.enable_sleep_mode
            or cfg.model_config.enable_return_routed_experts
            or envs.VLLM_USE_V2_MODEL_RUNNER
        ):
            raise ValueError(
                "WiSP dynamic resize needs the V1 GPU runner with sleep mode "
                "and routed expert capture disabled"
            )
        (stats,) = core.model_executor.collective_rpc("wisp_stats")
        if not stats["layers"] or stats["cap"] is None:
            raise ValueError(
                "WiSP dynamic resize requires paged MoE layers with a common cap"
            )
        self.cap = stats["cap"]
        self.slot_bytes = stats["bytes_per_cap"]
        self.page_bytes = stats["kv_page_bytes"]
        self.blocks = stats["kv_blocks"]
        initial_budget = self.cap * self.slot_bytes + self.blocks * self.page_bytes
        self.pool = core.scheduler.kv_cache_manager.block_pool
        self.floor = max(
            stats["admission_blocks"], int(os.getenv("WISP_DYN_KV_FLOOR_BLOCKS", "2"))
        )
        self.cap_min = max(
            stats["min_cap"],
            int(os.getenv("WISP_DYN_CAP_MIN", str(min(8, self.cap)))),
        )
        self.cap_max = min(
            stats["max_cap"], int(os.getenv("WISP_DYN_CAP_MAX", str(stats["max_cap"])))
        )
        self.headroom = float(os.getenv("WISP_DYN_HEADROOM", "0.15"))
        self.use_queue_pressure = bool(int(os.getenv("WISP_DYN_QUEUE_PRESSURE", "1")))
        self.deadzone = int(os.getenv("WISP_DYN_DEADZONE", "1"))
        self.interval = float(os.getenv("WISP_DYN_MIN_INTERVAL_S", "0"))
        self.warmup_drains = int(os.getenv("WISP_DYN_WARMUP_DRAINS", "0"))
        if not (
            self.cap_min <= self.cap <= self.cap_max
            and self.deadzone >= 1
            and math.isfinite(self.headroom)
            and self.headroom >= 0
            and math.isfinite(self.interval)
            and self.interval >= 0
            and self.warmup_drains >= 0
        ):
            raise ValueError("Invalid WiSP controller bounds or headroom")
        if (
            self.cap_min * self.slot_bytes + self.floor * self.page_bytes
            > initial_budget
        ):
            raise ValueError(
                "WiSP budget is below the requested KV admission and expert floors"
            )
        self.log_path = os.getenv("WISP_DYN_LOG_FILE")
        self.last_resize = float("-inf")
        self.peak = 0
        self.pressure = False
        logger.info(
            "WiSP controller ready: cap=%d, blocks=%d, page=%d B, shared budget=%d B",
            self.cap,
            self.blocks,
            self.page_bytes,
            initial_budget,
        )

    def observe(self, scheduled_tokens: int):
        # Observe after allocation, before update_from_output can free blocks.
        if scheduled_tokens:
            self.peak = max(self.peak, self.blocks - self.pool.get_num_free_blocks())
            self.pressure |= bool(self.core.scheduler.waiting)

    def on_drain(self, *, sampled_peak: int | None = None):
        measured_peak = self.peak if sampled_peak is None else sampled_peak
        if (
            (sampled_peak is None and not measured_peak)
            or self.core.batch_queue
            or self.core.scheduler.has_unfinished_requests()
            or (self.connector is not None and self.connector.has_pending_transfers())
        ):
            return
        if self.pool.get_num_free_blocks() != self.blocks - 1:
            return
        pressure = sampled_peak is None and self.pressure
        peak = self.blocks if pressure and self.use_queue_pressure else measured_peak
        self.peak = 0
        self.pressure = False
        # Keep the original success-only WISP_DYN_LOG_FILE contract. The
        # optional replay observer also accounts for skipped and rolled-back moves.
        observer = getattr(self.core.scheduler, "record_wisp_decision", None)
        start = time.monotonic_ns()
        old_cap, old_blocks = self.cap, self.blocks

        def record(reason, target_cap=None, target_blocks=None):
            if observer is not None:
                observer(
                    start_ns=start,
                    end_ns=time.monotonic_ns(),
                    reason=reason,
                    cap_from=old_cap,
                    cap_to=self.cap,
                    kv_from=old_blocks,
                    kv_to=self.blocks,
                    requested_cap=target_cap,
                    requested_blocks=target_blocks,
                    kv_peak_used=measured_peak,
                    pressure=pressure,
                    effective_peak=peak,
                    floor=self.floor,
                    headroom=self.headroom,
                    prefix_reset=reason in ("resized", "rollback"),
                )

        if self.warmup_drains:
            self.warmup_drains -= 1
            record("warmup")
            return
        if time.monotonic() - self.last_resize < self.interval:
            record("interval")
            return
        # MV-WSA counts the bytes that are still in the two GPU pools. A
        # fractional KV page left over from the previous move is not a block.
        budget = self.cap * self.slot_bytes + self.blocks * self.page_bytes
        cap, blocks = plan_split(
            budget,
            self.slot_bytes,
            self.page_bytes,
            peak,
            self.headroom,
            self.floor,
            self.cap_min,
            self.cap_max,
        )
        if abs(cap - self.cap) < self.deadzone:
            record("deadzone", cap, blocks)
            return
        scheduler = self.core.scheduler
        new_cfg = resized_config(scheduler.kv_cache_config, blocks)
        if not scheduler.kv_cache_manager.reset_prefix_cache():
            record("prefix_busy", cap, blocks)
            return
        (changed,) = self.core.model_executor.collective_rpc(
            "wisp_resize", args=(cap, blocks)
        )
        if not changed:
            record("rollback", cap, blocks)
            return
        self.pool.resize_drained(blocks)
        # Scheduler and KVCacheManager share this config object.
        scheduler.kv_cache_config.num_blocks = blocks
        scheduler.kv_cache_config.kv_cache_tensors = new_cfg.kv_cache_tensors
        self.core.vllm_config.cache_config.num_gpu_blocks = blocks
        decision = dict(
            cap_from=self.cap,
            cap_to=cap,
            kv_from=self.blocks,
            kv_to=blocks,
            kv_peak_used=measured_peak,
            pressure=pressure,
            budget_bytes=budget,
        )
        self.cap, self.blocks = cap, blocks
        self.last_resize = time.monotonic()
        record("resized", cap, blocks)
        logger.info("WiSP drained resize: %s", decision)
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as log:
                    log.write(json.dumps(decision) + "\n")
            except OSError as exc:
                logger.warning_once("WiSP could not append its resize log: %s", exc)
