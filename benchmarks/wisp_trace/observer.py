# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-worker probes, installed only by the WiSP replay launcher."""

import json
import os
from collections import deque
from functools import cache
from pathlib import Path
from time import monotonic_ns, time_ns

import torch

import vllm.envs as envs
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import _max_memory_usage_bytes_from_groups
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.wisp import kv_page_bytes


@cache
def stream(name):
    return (Path(os.environ["WISP_TRACE_DIR"]) / f"{name}.jsonl").open("x", buffering=1)


def log(name, **values):
    stream(name).write(json.dumps(values, separators=(",", ":")) + "\n")


class PrefetchMetrics:
    """Score decisions at layer entry and DMA usefulness at actual group use."""

    def __init__(self):
        self.predictions = {}
        self.unused = set()
        self.predicted = self.correct = self.targets = 0
        self.loaded = self.used = self.evicted = 0

    def predict(self, pager, predictions):
        self.predictions[pager] = set(predictions)

    def score(self, pager, needed):
        predicted = self.predictions.pop(pager, None)
        if predicted is not None:
            self.targets += len(needed)
            self.predicted += len(predicted)
            self.correct += len(needed & predicted)

    def loaded_expert(self, pager, expert):
        self.loaded += 1
        self.unused.add((pager, expert))

    def consume(self, pager, needed):
        for expert in needed:
            key = (pager, expert)
            if key in self.unused:
                self.unused.remove(key)
                self.used += 1

    def discard(self, pager, expert):
        key = (pager, expert)
        if key in self.unused:
            self.unused.remove(key)
            self.evicted += 1

    def snapshot(self):
        return dict(
            predicted=self.predicted,
            correct=self.correct,
            targets=self.targets,
            loaded=self.loaded,
            used=self.used,
            evicted_unused=self.evicted,
            resident_unused=len(self.unused),
        )


class ExpertTraffic:
    """Count unique demand before grouping, and sample actual slot loads."""

    def __init__(self, pagers):
        self.layers = {p: i for i, p in enumerate(pagers)}
        self.by_phase = {phase: [0, 0, 0, 0] for phase in ("prefill", "decode")}
        self.phase = "idle"
        self.step = self.copies = self.size = 0
        self.prefetch = PrefetchMetrics()
        self.samples = deque()
        self.events = []
        self.pending = {}
        # Match the generic torch.Event objects used by the native KV worker.
        # torch.cuda.Event.elapsed_time rejects the generic event wrapper.
        self.anchor = torch.Event(device="cuda", enable_timing=True)
        self.anchor.record()
        self.anchor.synchronize()
        self.origin_ns = monotonic_ns()
        self.offset = 0.0
        self.next_anchor = None

    def begin_step(self, step, phase):
        self.step, self.phase = step, phase
        self.copies_before, self.bytes_before = self.copies, self.size
        # Rebase CUDA's float millisecond clock without blocking the CPU.
        if self.next_anchor is not None and self.next_anchor.query():
            self.offset += self.anchor.elapsed_time(self.next_anchor)
            self.anchor, self.next_anchor = self.next_anchor, None
            self.origin_ns = monotonic_ns()
        elif (
            self.next_anchor is None
            and monotonic_ns() - self.origin_ns > 15_000_000_000
        ):
            self.next_anchor = torch.Event(device="cuda", enable_timing=True)
            self.next_anchor.record()

    def layer_entry(self, pager, routes):
        needed = {expert for row in routes for expert in row}
        self.prefetch.score(pager, needed)
        resident = needed.intersection(pager.slots)
        in_flight = 0
        if self.pending:
            for expert in resident:
                key = (pager, expert)
                event = self.pending.get(key)
                if event is not None:
                    if event.query():
                        del self.pending[key]
                    else:
                        in_flight += 1
        counts = self.by_phase[self.phase]
        counts[0] += len(needed)
        counts[1] += len(resident) - in_flight
        counts[2] += in_flight
        counts[3] += len(needed) - len(resident)

    def predict(self, pager, predictions):
        self.prefetch.predict(pager, predictions)

    def consume(self, pager, needed):
        self.prefetch.consume(pager, needed)

    def discard(self, pager, expert):
        self.prefetch.discard(pager, expert)
        self.pending.pop((pager, expert), None)

    def before_copy(self, pager, expert, speculative):
        self.copies += 1
        self.size += pager.bytes_per_slot
        if speculative:
            self.prefetch.loaded_expert(pager, expert)
        self.prefetch_key = (pager, expert) if speculative else None
        if self.pending:
            self.pending.pop((pager, expert), None)
        if self.copies % 64 == 0:
            begin, end = (
                self.events.pop()
                if self.events
                else (
                    torch.Event(device="cuda", enable_timing=True),
                    torch.Event(device="cuda", enable_timing=True),
                )
            )
            self.samples.append(
                (
                    begin,
                    end,
                    self.anchor,
                    self.offset,
                    self.step,
                    self.layers[pager],
                    expert,
                    pager.bytes_per_slot,
                    speculative,
                )
            )
            begin.record()

    def after_copy(self):
        if self.copies % 64 == 0:
            self.samples[-1][1].record()
        if self.prefetch_key is not None:
            event = torch.Event(device="cuda")
            event.record()
            self.pending[self.prefetch_key] = event

    def collect(self, wait=False):
        while self.samples:
            begin, end, anchor, offset, step, layer, expert, size, speculative = (
                self.samples[0]
            )
            if wait:
                end.synchronize()
            elif not end.query():
                break
            self.samples.popleft()
            log(
                "dma_expert_sample",
                step=step,
                layer=layer,
                expert=expert,
                bytes=size,
                kind="H2D",
                speculative=speculative,
                duration_ms=begin.elapsed_time(end),
                gpu_start_ms=offset + anchor.elapsed_time(begin),
                gpu_end_ms=offset + anchor.elapsed_time(end),
            )
            self.events.append((begin, end))


class ReplayScheduler(Scheduler):
    """Observe the normal V1 scheduler and the native CPU connector in place."""

    step_id = 0
    busy = False

    def _setup(self):
        cfg = self.vllm_config
        if cfg.scheduler_config.async_scheduling or cfg.parallel_config.world_size != 1:
            raise ValueError("Replay requires synchronous single-worker execution")
        ctx = cfg.compilation_config
        self.pagers = [
            ctx.static_forward_context[n].quant_method.pager
            for n in ctx.static_all_moe_layers
        ]
        self.predictor = ctx.static_forward_context[
            ctx.static_all_moe_layers[0]
        ].quant_method.predictor
        if (self.predictor is not None) != envs.WISP_PREFETCH:
            raise ValueError("WiSP predictor was not initialized as requested")
        self.traffic = ExpertTraffic(self.pagers)
        for pager in self.pagers:
            pager.observer = self.traffic
        self.start_totals = self._totals()
        self.cpu = self.connector.connector_scheduler.manager
        handlers = get_kv_transfer_group().connector_worker.spec._handlers
        self._watch_dma(handlers.cpu_to_gpu_handler, "H2D")
        self._watch_dma(handlers.gpu_to_cpu_handler, "D2H")
        self._watch_prefix()
        kv = self.kv_cache_config
        self.page = kv_page_bytes(kv)
        self.slot = sum(p.bytes_per_slot for p in self.pagers)
        floor = 1 + cdiv(
            _max_memory_usage_bytes_from_groups(cfg, kv.kv_cache_groups), self.page
        )
        minimum = max(floor, int(os.getenv("WISP_DYN_KV_FLOOR_BLOCKS", "2")))
        self.layers = len(self.pagers)
        first = self.pagers[0]
        cap = first.cap
        ceiling = min(
            first.num_experts,
            int(os.getenv("WISP_DYN_CAP_MAX", str(first.num_experts))),
            cap + (kv.num_blocks - minimum) * self.page // self.slot,
        )
        log(
            "setup",
            model=cfg.model_config.model,
            context=cfg.model_config.max_model_len,
            scheduler_max_seqs=cfg.scheduler_config.max_num_seqs,
            batch_token_budget=cfg.scheduler_config.max_num_batched_tokens,
            dynamic=envs.WISP_DYNAMIC,
            prefetch=envs.WISP_PREFETCH,
            checkpoint_sha256=self.predictor.checkpoint_sha256
            if self.predictor
            else None,
            online=bool(self.predictor and self.predictor.online),
            policy="lru",
            admission_blocks=floor,
            effective_floor=minimum,
            max_feasible_cap=ceiling,
            group_page_bytes=handlers.gpu_to_cpu_handler.group_block_size_in_bytes,
            gpu_group_specs=[str(g.kv_cache_spec) for g in kv.kv_cache_groups],
            expert_sample_stride=64,
            anchor_mono_ns=self.traffic.origin_ns,
            wall_ns=time_ns(),
        )
        actual = dict(
            model=Path(cfg.model_config.model).name,
            gpu_blocks=kv.num_blocks,
            cpu_blocks=self.cpu._num_blocks,
            gpu_bytes=self.page * kv.num_blocks,
            cpu_bytes=self.cpu._num_blocks * self.page,
            group_block_tokens=[g.kv_cache_spec.block_size for g in kv.kv_cache_groups],
            bytes_per_block=self.page,
            static_slots=cap * self.layers,
            static_slots_per_layer=cap,
            moe_layers=self.layers,
            experts_per_layer=first.num_experts,
            expert_bytes=first.bytes_per_slot,
        )
        target = json.loads(
            (Path(os.environ["WISP_TRACE_DIR"]) / "run.json").read_text()
        )["capacity"]
        for key, value in actual.items():
            if value != target[key]:
                raise ValueError(f"Different initial {key}: {value} vs {target[key]}")
        log("capacity", **actual, alpha=target.get("alpha"), dynamic_slots=0)
        self._counts("start")

    def _watch_dma(self, handler, kind):
        # These handler objects survive a WiSP resize and acquire new GPU views.
        original = handler.get_finished
        enqueue = handler.transfer_async
        submitted = {}

        def submit(job_id, transfer_spec):
            start = monotonic_ns()
            success = enqueue(job_id, transfer_spec)
            if success:
                t = handler._transfers[-1]
                submitted[job_id] = (
                    self.step_id,
                    start,
                    monotonic_ns(),
                    t.start_event,
                    t.end_event,
                    self.traffic.anchor,
                    self.traffic.offset,
                )
            return success

        def completed():
            results = original()
            for result in results:
                step, start, stop, begin, end, anchor, offset = submitted.pop(
                    result.job_id
                )
                log(
                    "dma_kv",
                    job=result.job_id,
                    kind=kind,
                    success=result.success,
                    step=step,
                    submit_start_ns=start,
                    submit_end_ns=stop,
                    observed_done_ns=monotonic_ns(),
                    completed_step=self.step_id,
                    bytes=result.transfer_size,
                    group_page_bytes=handler.group_block_size_in_bytes,
                    native_seconds=result.transfer_time,
                    gpu_start_ms=offset + anchor.elapsed_time(begin),
                    gpu_end_ms=offset + anchor.elapsed_time(end),
                )
            return results

        handler.transfer_async = submit
        handler.get_finished = completed

    def _watch_prefix(self):
        lookup = self.connector.get_num_new_matched_tokens
        allocate = self.connector.update_state_after_alloc
        store = self.cpu.prepare_store
        matches = {}

        def match(request, local):
            external, load = lookup(request, local)
            if external is not None:
                matches[request.request_id] = (local, external)
            return external, load

        def admit(request, blocks, num_external_tokens):
            result = allocate(request, blocks, num_external_tokens)
            hits = matches.pop(request.request_id, None)
            if hits is not None and not request.num_computed_tokens:
                log(
                    "prefix_admissions",
                    step=self.step_id,
                    rid=request.request_id,
                    prompt=request.num_prompt_tokens,
                    gpu=hits[0],
                    cpu=num_external_tokens,
                    lookup_cpu=hits[1],
                    preemptions=request.num_preemptions,
                    mono_ns=monotonic_ns(),
                )
            return result

        def prepare(keys):
            keys = list(keys)
            plan = store(keys)
            log(
                "cpu_storage",
                step=self.step_id,
                candidates=len(keys),
                stored=len(plan.keys_to_store) if plan else None,
                evicted=len(plan.evicted_keys) if plan else None,
                free_after=self.cpu._get_num_free_blocks(),
            )
            return plan

        self.connector.get_num_new_matched_tokens = match
        self.connector.update_state_after_alloc = admit
        self.cpu.prepare_store = prepare

    def _totals(self):
        return {
            name: sum(getattr(p, name) for p in self.pagers)
            for name in ("hits", "misses", "prefetched", "evictions", "restored")
        }

    def _counts(self, boundary):
        counters = {k: v - self.start_totals[k] for k, v in self._totals().items()}
        log(
            "expert_counts",
            step=self.step_id,
            mono_ns=monotonic_ns(),
            boundary=boundary,
            by_phase=self.traffic.by_phase,
            pager=counters,
            prefetch=self.traffic.prefetch.snapshot(),
            observed_steps=self.predictor.steps if self.predictor else 0,
        )

    def _resident(self):
        return sum(len(p.slots) for p in self.pagers)

    def record_wisp_decision(self, **decision):
        # Only the final residency is authoritative after retries or rollback.
        if decision["prefix_reset"]:
            for pager, expert in list(self.traffic.prefetch.unused):
                if expert not in pager.slots:
                    self.traffic.discard(pager, expert)
        resident = self._resident()
        restored = self._totals()["restored"] - self.restored
        log(
            "wisp_decisions",
            step=self.step_id,
            **decision,
            slots_from=self.layers * decision["cap_from"],
            slots_to=self.layers * decision["cap_to"],
            expert_bytes_from=self.slot * decision["cap_from"],
            expert_bytes_to=self.slot * decision["cap_to"],
            kv_bytes_from=self.page * decision["kv_from"],
            kv_bytes_to=self.page * decision["kv_to"],
            resident_from=self.resident,
            resident_to=resident,
            dropped=self.resident - resident,
            restore_copies=restored,
            restore_bytes=restored * self.pagers[0].bytes_per_slot,
            duration_ms=(decision["end_ns"] - decision["start_ns"]) / 1e6,
        )

    def schedule(self):
        if not self.step_id:
            self._setup()
        self.busy = True
        self.step_id += 1
        self.started = monotonic_ns()
        out = super().schedule()
        # _update_after_schedule has already advanced num_computed_tokens.
        self.phase = "idle"
        if out.total_num_scheduled_tokens:
            prefill = any(
                self.requests[rid].num_computed_tokens - n
                < self.requests[rid].num_prompt_tokens
                for rid, n in out.num_scheduled_tokens.items()
            )
            self.phase = "prefill" if prefill else "decode"
        self.traffic.begin_step(self.step_id, self.phase)
        self.in_use = (
            self.kv_cache_config.num_blocks
            - self.kv_cache_manager.block_pool.get_num_free_blocks()
        )
        meta = out.kv_connector_metadata
        for kind, jobs in (("H2D", meta.load_jobs), ("D2H", meta.store_jobs)):
            for jid, job in jobs.items():
                gpu, cpu = (
                    job.transfer_spec if kind == "D2H" else job.transfer_spec[::-1]
                )
                log(
                    "kv_jobs",
                    job=jid,
                    step=self.step_id,
                    rid=job.req_id,
                    kind=kind,
                    gpu_group_counts=list(map(int, gpu.group_sizes)),
                    gpu_blocks=list(map(int, gpu.block_ids)),
                    cpu_blocks=list(map(int, cpu.block_ids)),
                    gpu_capacity=self.kv_cache_config.num_blocks,
                )
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        batches = super().update_from_output(scheduler_output, model_runner_output)
        traffic = self.traffic
        traffic.collect()
        rows = [o for b in batches.values() for o in b.outputs]
        finished = [o.request_id for o in rows if o.finish_reason is not None]
        cap = self.pagers[0].cap
        blocks = self.kv_cache_config.num_blocks
        log(
            "per_step",
            step=self.step_id,
            start_mono_ns=self.started,
            end_mono_ns=monotonic_ns(),
            phase=self.phase,
            scheduled=scheduler_output.num_scheduled_tokens,
            preempted=sorted(scheduler_output.preempted_req_ids or ()),
            n_running=len(self.running),
            n_waiting=len(self.waiting) + len(self.skipped_waiting),
            n_outputs=len(rows),
            n_finished=len(finished),
            kv_usage=self.kv_cache_manager.usage,
            kv_blocks=blocks,
            kv_used_including_null=self.in_use,
            cap_per_layer=cap,
            cpu_free=self.cpu._get_num_free_blocks(),
            expert_weight_h2d_bytes=traffic.size - traffic.bytes_before,
            expert_copies=traffic.copies - traffic.copies_before,
            expert_bytes=traffic.size - traffic.bytes_before,
            expert_weight_h2d_copies=traffic.copies - traffic.copies_before,
            expert_weight_d2h_bytes=0,
            expert_weight_d2h_copies=0,
        )
        if self.step_id == 1 or self.step_id % 64 == 0 or finished:
            log(
                "gpu_memory",
                step=self.step_id,
                mono_ns=monotonic_ns(),
                peak_allocated=torch.accelerator.max_memory_allocated(),
                peak_reserved=torch.accelerator.max_memory_reserved(),
                total=torch.accelerator.get_memory_info()[1],
            )
        if finished or (envs.WISP_DYNAMIC and not self.has_unfinished_requests()):
            self.resident = self._resident()
            self.restored = self._totals()["restored"]
        if finished:
            self._counts("completion")
            log(
                "dynamic_slots",
                step=self.step_id,
                finished=finished,
                mono_ns=monotonic_ns(),
                cap_per_layer=cap,
                total_slots=self.layers * cap,
                resident=self.resident,
                kv_blocks=blocks,
                active_kv_blocks=blocks
                - 1
                - self.kv_cache_manager.block_pool.get_num_free_blocks(),
            )
        return batches

    def has_requests(self):
        active = super().has_requests()
        if self.busy and not active:
            self.traffic.collect(wait=True)
            log(
                "idle",
                step=self.step_id,
                mono_ns=monotonic_ns(),
                cap_per_layer=self.pagers[0].cap,
                kv_blocks=self.kv_cache_config.num_blocks,
            )
            self.busy = False
        return active
