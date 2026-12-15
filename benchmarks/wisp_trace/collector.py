# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Phase selection for the single-request WiSP warmup process."""

from vllm.v1.core.sched.scheduler import Scheduler


class WarmupScheduler(Scheduler):
    include_prefill = False

    def _update_after_schedule(self, scheduler_output):
        # One active request. Look at its progress before the scheduler advances
        # it, including the last prefill chunk that emits output token zero.
        scheduled = scheduler_output.num_scheduled_tokens
        self.collector.online = bool(scheduled) and (
            self.include_prefill
            or all(
                self.requests[rid].num_computed_tokens
                >= self.requests[rid].num_prompt_tokens
                for rid in scheduled
            )
        )
        super()._update_after_schedule(scheduler_output)
