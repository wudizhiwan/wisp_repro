# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright 2026 Nokia
"""Port of WiSP's routed expert pager and online co-activation predictor."""

import os
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    make_fp8_moe_kernel,
    make_fp8_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    make_unquantized_moe_kernel,
)
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8MoEMethod
from vllm.platforms import current_platform
from vllm.v1.wisp_checkpoint import CoactivationTable

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE

logger = init_logger(__name__)


def token_groups(
    routes: list[list[int]], cap: int
) -> Iterator[tuple[int, int, set[int]]]:
    """Contiguous token slices whose union of routed experts fits the scratch."""
    start = 0
    working_set: set[int] = set()
    for i, row in enumerate(routes):
        experts = set(row)
        if len(experts) > cap:
            raise ValueError("WiSP cap is smaller than one token's routed working set")
        if len(working_set | experts) > cap:
            yield start, i, working_set
            start = i
            working_set = set()
        working_set.update(experts)
    if working_set:
        yield start, len(routes), working_set


class ExpertPager:
    def __init__(
        self, weights: tuple[torch.Tensor, ...], cap: int, device: torch.device
    ):
        self.weights = weights
        self.device = device
        self.num_experts = weights[0].shape[0]
        self.bytes_per_slot = sum(w[0].numel() * w.element_size() for w in weights)
        self.index = torch.full(
            (self.num_experts,), -1, device=device, dtype=torch.int32
        )
        self.slots: dict[int, int] = {}
        self.ages: list[int] = []
        self.scratch: tuple[torch.Tensor, ...] = ()
        self.clock = 0
        self.misses = self.hits = self.evictions = self.forwards = self.prefetched = 0
        self.stream: torch.cuda.Stream | None = None
        self.last_needed: set[int] = set()
        # Only a replay scheduler attaches an observer, after engine profiling.
        self.observer = None
        self.restored = 0
        self.resize(cap)

    @property
    def cap(self) -> int:
        return len(self.ages)

    def resize(self, cap: int):
        if not 1 <= cap <= self.num_experts:
            raise ValueError(f"Invalid WiSP expert capacity {cap}")
        if cap == self.cap and self.scratch:
            return
        self.wait_prefetch()
        scratch = tuple(
            torch.empty((cap, *w.shape[1:]), dtype=w.dtype, device=self.device)
            for w in self.weights
        )
        keep = min(cap, self.cap)
        if self.scratch:
            for new, old in zip(scratch, self.scratch):
                new[:keep].copy_(old[:keep])
        else:
            # After a drained OOM retry the old allocations are gone. The
            # immutable host master can restore exactly the retained slots.
            for expert, slot in self.slots.items():
                if slot < keep:
                    for new, src in zip(scratch, self.weights):
                        new[slot].copy_(src[expert], non_blocking=True)
                    self.index[expert] = slot
                    self.restored += 1
        for expert, slot in list(self.slots.items()):
            if slot >= cap:
                del self.slots[expert]
                self.index[expert] = -1
        self.scratch = scratch
        self.ages = self.ages[:keep] + [0] * (cap - keep)

    def wait_prefetch(self):
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)

    def prime_identity(self):
        """Full-resident kernels address scratch rows directly by expert ID."""
        for scratch, master in zip(self.scratch, self.weights):
            scratch.copy_(master, non_blocking=True)
        self.slots = {expert: expert for expert in range(self.num_experts)}
        self.index.copy_(
            torch.arange(self.num_experts, device=self.device, dtype=self.index.dtype)
        )

    def admit(self, experts: set[int] | list[int], *, speculative: bool = False):
        """Protect all hits in this group while replacing least recently used slots."""
        # WiSP builds the demand set from torch.unique (sorted) and hands
        # the predictor's top-k list to prefetch as a set.
        needed = set(experts) if speculative else set(sorted(experts))
        missing = [expert for expert in needed if expert not in self.slots]
        if speculative and not missing:
            return
        if not speculative:
            self.wait_prefetch()
            if self.observer is not None and self.prefetched:
                self.observer.consume(self, needed)
            self.misses += len(missing)
            self.hits += len(needed) - len(missing)
        protected = needed | self.last_needed if speculative else needed
        self.clock += 1
        if missing:
            occupants = {slot: e for e, slot in self.slots.items()}
            free = [slot for slot in range(self.cap) if slot not in occupants]
            num_victims = len(missing) - len(free)
            if num_victims > 0:
                victims = sorted(
                    (self.ages[slot], slot)
                    for slot, expert in occupants.items()
                    if expert not in protected
                )
                if not speculative and num_victims > len(victims):
                    raise ValueError("Routed working set exceeds WiSP scratch capacity")
                free.extend(slot for _, slot in victims[:num_victims])
            # The reference pager pops from the end of this list. The order
            # matters on LRU ties and when a shrink discards tail slots.
            for expert, slot in zip(missing, reversed(free)):
                if slot in occupants:
                    victim = occupants[slot]
                    if self.observer is not None and self.prefetched:
                        self.observer.discard(self, victim)
                    del self.slots[victim]
                    self.index[victim] = -1
                    self.evictions += 1
                if self.observer is not None:
                    self.observer.before_copy(self, expert, speculative)
                for dst, src in zip(self.scratch, self.weights):
                    dst[slot].copy_(src[expert], non_blocking=True)
                if self.observer is not None:
                    self.observer.after_copy()
                self.slots[expert] = slot
                self.index[expert] = slot
                self.ages[slot] = self.clock
                if speculative:
                    self.prefetched += 1
        if not speculative:
            for expert in needed:
                self.ages[self.slots[expert]] = self.clock

    def prefetch(self, predictions: list[int]):
        if self.observer is not None:
            self.observer.predict(self, predictions)
        if not predictions:
            return
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=self.device)
        # A victim can still be read by the previous forward on the compute
        # stream. Demand copies likewise wait for speculative writes.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            self.admit(predictions, speculative=True)


class CoactivationPredictor(CoactivationTable):
    """One table per model instance, using WiSP's warm-table file format."""

    def __init__(self, layers, model=None, *, collect_only=False):
        super().__init__([m.pager.num_experts for m in layers], model)
        self.layers = layers
        self.collect_only = collect_only
        self.online = collect_only or envs.WISP_COOCCUR_ONLINE
        self.seen: dict[int, set[int]] = {}
        path = os.getenv("WISP_COOCCUR_PATH")
        if path and not collect_only:
            self.load(Path(path), os.getenv("WISP_COOCCUR_SHA256"))

    def observe(self, index: int, experts: set[int]):
        if index == 0:
            self.seen.clear()
        self.seen[index] = experts
        dst = index + 1
        if dst < len(self.layers):
            if self.collect_only:
                return
            pager = self.layers[dst].pager
            scores: defaultdict[int, float] = defaultdict(float)
            for src, seen in self.seen.items():
                decay = 0.5 ** (dst - src - 1)
                for expert in seen:
                    total = self.marginals[src, expert] or 1
                    for other, count in self.counts.get((src, expert, dst), {}).items():
                        if 0 <= other < pager.num_experts:
                            scores[other] += decay * count / total
            ordered = sorted(scores, key=lambda e: (-scores[e], e))
            pager.prefetch(ordered[: max(8, pager.cap // 2)])
        elif self.online:
            self.record(self.seen)


def bind_predictor(config, *, collect_only=False):
    """Attach after engine profiling so dummy inputs cannot train or prefetch."""
    ctx = config.compilation_config
    methods = [
        ctx.static_forward_context[n].quant_method for n in ctx.static_all_moe_layers
    ]
    if not methods or any(
        not isinstance(m, PagedExperts) or m.mode != "paged" for m in methods
    ):
        raise ValueError("WiSP prediction requires paged MoE layers")
    predictor = CoactivationPredictor(
        methods, Path(config.model_config.model).name, collect_only=collect_only
    )
    for i, method in enumerate(methods):
        method.predictor = predictor
        method.layer_index = i
    return predictor


def make_wisp_method(layer: "FusedMoE", config: "VllmConfig", quant_method):
    mode = envs.WISP_MODE or "paged"
    mode = {"day1": "copy", "day2a": "resident", "day2b": "paged"}.get(mode, mode)
    if mode not in {"paged", "copy", "resident"}:
        raise ValueError(f"Unknown WISP_MODE={mode!r}")
    if envs.WISP_DYNAMIC and mode != "paged":
        raise ValueError("WISP_DYNAMIC requires paged mode")
    if not current_platform.is_cuda() or not config.model_config.enforce_eager:
        raise ValueError("WiSP requires CUDA and enforce_eager=True")
    p = config.parallel_config
    if p.world_size != 1 or p.data_parallel_size != 1 or p.enable_expert_parallel:
        raise ValueError("WiSP expert paging requires single-GPU execution")
    if layer.moe_config.has_bias or config.lora_config is not None:
        raise ValueError("WiSP paging requires bias-free experts without LoRA")
    if layer.moe_config.moe_backend not in {"auto", "triton"}:
        raise ValueError("WiSP requires the Triton MoE backend with expert-map support")
    layer.moe_config.moe_backend = "triton"
    if quant_method is None or type(quant_method) is UnquantizedFusedMoEMethod:
        method = WispMoEMethod(layer.moe_config)
    elif type(quant_method) is Fp8MoEMethod and quant_method.block_quant:
        method = WispBlockFp8MoEMethod(quant_method.quant_config, layer)
    else:
        raise ValueError("WiSP requires unquantized or serialized block-FP8 experts")
    method.mode = mode
    return method


class PagedExperts(FusedMoEMethodBase):
    """Use vLLM's router and Triton experts with a paged physical expert map."""

    weight_names: tuple[str, ...] = ("w13_weight", "w2_weight")
    mode: str
    layer_index: int
    predictor: CoactivationPredictor | None = None

    @abstractmethod
    def build_kernel(self) -> None:
        """Bind the native expert kernel to physical slot tensors."""

    def create_weights(self, layer, **kwargs):
        with torch.device("cpu"):
            super().create_weights(layer, **kwargs)
        for name in self.weight_names:
            p = getattr(layer, name)
            # Scales have defined initial values (one) in the native loader.
            if "scale" in name:
                p.data = p.data.pin_memory()
            else:
                p.data = torch.empty_like(p, device="cpu", pin_memory=True)
            p._wisp_host_weight = True

    def process_weights_after_loading(self, layer):
        weights = tuple(getattr(layer, n).detach() for n in self.weight_names)
        num_experts = weights[0].shape[0]
        cap = num_experts
        if self.mode == "paged":
            cap = int(os.getenv("WISP_CAP_EXPERTS", str(min(24, num_experts))))
        if not layer.top_k <= cap <= num_experts:
            raise ValueError(
                f"WiSP needs {layer.top_k} <= WISP_CAP_EXPERTS <= {num_experts}"
            )
        self.pager = ExpertPager(
            weights, cap, torch.device("cuda", torch.accelerator.current_device_index())
        )
        self.build_kernel()
        if self.mode == "resident":
            self.pager.prime_identity()
        logger.info_once(
            "WiSP %s: %d/%d expert slots per layer, pinned host master",
            self.mode,
            cap,
            num_experts,
        )

    def resize(self, cap):
        self.pager.resize(cap)

    def release_scratch(self, slots, ages):
        """Release physical rows while retaining the pre-resize residency metadata."""
        self.pager.scratch = ()
        self.pager.slots = slots.copy()
        self.pager.ages = ages.copy()
        self.pager.index.fill_(-1)

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts_input):
        pager = self.pager
        pager.forwards += 1
        kernel = self.moe_kernel
        assert kernel is not None

        def run(begin, end, mapping):
            return kernel.apply(
                hidden_states=x[begin:end],
                w1=pager.scratch[0],
                w2=pager.scratch[1],
                topk_weights=topk_weights[begin:end],
                topk_ids=topk_ids[begin:end],
                activation=layer.activation,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                global_num_experts=layer.global_num_experts,
                expert_map=mapping,
                shared_experts_input=None,
            )

        if self.mode != "paged":
            if self.mode == "copy":
                for dest, src in zip(pager.scratch, pager.weights):
                    dest.copy_(src, non_blocking=True)
            return run(0, x.shape[0], None)

        if x.shape[0] == 0:
            return torch.empty_like(x)
        routes = topk_ids.tolist()
        if pager.observer is not None:
            pager.observer.layer_entry(pager, routes)
        observed: set[int] = set()
        outputs = []
        for begin, end, experts in token_groups(routes, pager.cap):
            pager.admit(experts)
            outputs.append(run(begin, end, pager.index))
            if self.predictor is not None:
                observed.update(experts)
        if self.predictor is not None:
            pager.last_needed = observed
            self.predictor.observe(self.layer_index, observed)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


class WispMoEMethod(PagedExperts, UnquantizedFusedMoEMethod):
    def build_kernel(self):
        self.moe_quant_config = FUSED_MOE_UNQUANTIZED_CONFIG
        assert self.experts_cls is not None
        # The runner applies shared experts once for the whole batch.
        self.moe_kernel = make_unquantized_moe_kernel(
            self.moe_quant_config,
            self.moe,
            self.unquantized_backend,
            self.experts_cls,
            shared_experts=None,
        )


class WispBlockFp8MoEMethod(PagedExperts, Fp8MoEMethod):
    weight_names = (
        *PagedExperts.weight_names,
        "w13_weight_scale_inv",
        "w2_weight_scale_inv",
    )

    def build_kernel(self):
        _, _, s13, s2 = self.pager.scratch
        self.moe_quant_config = make_fp8_moe_quant_config(
            fp8_backend=self.fp8_backend,
            w1_scale=s13,
            w2_scale=s2,
            a1_scale=None,
            a2_scale=None,
            block_shape=self.weight_block_size,
        )
        self.moe_kernel = make_fp8_moe_kernel(
            self.moe_quant_config,
            self.moe,
            self.experts_cls,
            self.fp8_backend,
            shared_experts=None,
        )

    def resize(self, cap):
        super().resize(cap)
        # The quant config holds references to slot-shaped scale buffers.
        self.build_kernel()

    def release_scratch(self, slots, ages):
        self.moe_kernel = None
        self.moe_quant_config = None
        super().release_scratch(slots, ages)
