# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare verified full replays under the same trace and physical budget."""

import argparse
import json
from pathlib import Path

from .client import require
from .report import hit_rates


def collect(directory):
    run = json.loads((directory / "verified.json").read_text())
    require(
        run["mode"] == "full" and run["complete"] == 1014 and run["references"] == 1013,
        f"{directory} needs a verified full SWE run",
    )
    engine = json.loads((directory / "effective-config.json").read_text())[
        "engine_args"
    ]
    # Compare physical pools. Borrowed slots share KV storage and add no bytes.
    capacity = {k: v for k, v in run["capacity"].items() if k != "dynamic_slots"}
    profile = {
        k: engine[k]
        for k in (
            "dtype",
            "seed",
            "tensor_parallel_size",
            "distributed_executor_backend",
            "gpu_memory_utilization",
            "max_num_seqs",
            "max_num_batched_tokens",
            "max_model_len",
            "enforce_eager",
            "async_scheduling",
            "enable_prefix_caching",
            "enable_chunked_prefill",
            "num_gpu_blocks_override",
            "kv_offloading_backend",
            "kv_offloading_size",
            "attention_backend",
            "language_model_only",
            "mamba_cache_mode",
            "logits_processors",
        )
    }
    profile.update(
        {
            k: run[k]
            for k in ("model", "alpha", "pack_sha256", "prompt_tokens", "output_tokens")
        }
    )
    profile["capacity"] = capacity
    profile["prefetch"] = run.get(
        "prefetch", engine.get("expert_offload_prefetch_strategy", "none") != "none"
    )
    profile["prefetch_online"] = run.get("prefetch_online", False)
    profile["checkpoint_sha256"] = run.get("checkpoint_sha256")
    metrics = {
        k: run[k]
        for k in (
            "wall_s",
            "ttft_mean_ms",
            "tpot_mean_ms",
            "gpu_hit_rate",
            "cpu_hit_rate",
            "combined_hit_rate",
        )
    }
    metrics["output_tokens_per_s"] = run["output_tokens"] / run["wall_s"]
    metrics["expert_hit_rate"] = hit_rates(run["expert_counts"])
    metrics["latencies"] = run["request_latencies"]
    metrics["kv_dma"] = run["kv_dma"]
    metrics["step_totals"] = run["step_totals"]
    metrics["prefetch_metrics"] = run.get("prefetch_metrics")
    if "allocation" in run:
        metrics["allocation"] = run["allocation"]
    return profile, metrics


def compare(directories, *, allow_prefetch_difference=False):
    result = {}
    for directory in directories:
        profile, metrics = collect(directory)
        if allow_prefetch_difference:
            for key in ("prefetch", "prefetch_online", "checkpoint_sha256"):
                metrics[key] = profile.pop(key)
        if result:
            diff = [k for k, v in profile.items() if result["profile"][k] != v]
            require(not diff, f"Cannot compare {directory}, different {diff}")
        else:
            result = dict(profile=profile, runs={})
        result["runs"][str(directory)] = metrics
    require(len(result["runs"]) >= 2, "Provide at least two different runs")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument(
        "--allow-prefetch-difference",
        action="store_true",
        help="Report each run's prefetch profile separately for ablations",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.directories,
                allow_prefetch_difference=args.allow_prefetch_difference,
            ),
            indent=2,
        )
    )
