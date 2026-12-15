# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in reference completions for token-exact, single-step replay."""

import json
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

if TYPE_CHECKING:
    from vllm.config import ModelConfig


@lru_cache(maxsize=64)
def _tokens(value: str) -> tuple[int, ...]:
    parsed = json.loads(value)
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("kwai_reference must contain a nonempty JSON array")
    if any(type(t) is not int or t < 0 for t in parsed):
        raise ValueError("Expected nonnegative integer reference token IDs")
    return tuple(parsed)


def _sequence(params: SamplingParams) -> tuple[int, ...]:
    if not params.extra_args or "kwai_reference" not in params.extra_args:
        return ()
    value = params.extra_args["kwai_reference"]
    if not isinstance(value, str):
        raise ValueError("Encode kwai_reference as a JSON string")
    result = _tokens(value)
    if params.max_tokens != len(result):
        raise ValueError("max_tokens must match the reference token count")
    return result


class ReferenceTokenLogitsProcessor(AdapterLogitsProcessor):
    @classmethod
    def validate_params(cls, sampling_params: SamplingParams) -> None:
        _sequence(sampling_params)

    @classmethod
    def validate_params_for_model(
        cls, params: SamplingParams, model_config: "ModelConfig"
    ) -> None:
        reference = _sequence(params)
        if reference and max(reference) >= model_config.get_vocab_size():
            raise ValueError("Reference ID outside the model vocabulary")

    def is_argmax_invariant(self) -> bool:
        return False

    def new_req_logits_processor(self, params: SamplingParams):
        sequence = _sequence(params)
        if not sequence:
            return None

        def force(generated: list[int], logits: torch.Tensor) -> torch.Tensor:
            # Committed output follows the request across swaps and preemption.
            # Recomputed prompt chunks must never advance the trace.
            logits.fill_(-torch.inf)
            logits[sequence[len(generated)]] = 0.0
            return logits

        return force
