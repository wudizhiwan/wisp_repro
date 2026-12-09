# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay identical, drained request batches on native vLLM or WiSP."""

import argparse
import hashlib
import json
import os
import runpy
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path


def paper_harness(args):
    return runpy.run_path(str(args.wisp_source / "scripts/m5_dynamic_agentinstruct.py"))


def round_plan(args, harness=None):
    if args.workflow == "smoke":
        prompts = [
            "The capital of France is",
            "Two plus two is",
            "def square(x):",
            "The first day of the week is",
        ]
        sizes = [args.concurrency] * 2
        if args.burst:
            sizes = [args.concurrency, 2 * args.concurrency, args.concurrency]
        return [
            [(sid, turn, prompts[sid % len(prompts)]) for sid in range(size)]
            for turn, size in enumerate(sizes)
        ]

    if harness is None:
        harness = paper_harness(args)
    convs = harness["load_conversations"](
        args.workflow, args.max_conv, args.max_turns, args.prefix_tokens
    )
    return harness["build_round_plan"](convs, args.concurrency)


def run(args):
    paper = args.workflow != "smoke"
    if paper:
        # The published harness samples the real block pool in this process.
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        os.environ["WISP_DYN_WARMUP_DRAINS"] = "0"
    if args.arm == "native":
        os.environ["WISP_PLUGIN_DISABLE"] = "1"
    else:
        os.environ.update(
            WISP_PLUGIN_DISABLE="0",
            WISP_MODE="paged",
            WISP_CAP_EXPERTS=str(args.cap),
            WISP_DYNAMIC=str(int(args.arm == "dynamic")),
        )
    from vllm import LLM, SamplingParams, __version__

    harness = paper_harness(args) if paper else None
    rounds = round_plan(args, harness)
    if not rounds:
        raise ValueError("The selected workload has no timed turns")
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        enforce_eager=True,
        kernel_config={"moe_backend": "triton"},
        max_model_len=args.max_model_len,
        max_num_seqs=args.concurrency
        if args.max_num_seqs is None
        else args.max_num_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        kv_cache_memory_bytes=args.kv_bytes,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=args.prefix_caching,
        async_scheduling=args.async_scheduling,
        cpu_offload_gb=args.cpu_offload_gb,
        trust_remote_code=args.trust_remote_code,
        language_model_only=True,
        seed=0,
        disable_log_stats=True,
    )
    params = SamplingParams(
        temperature=0,
        seed=42 if args.workflow == "smoke" else 0,
        max_tokens=args.max_tokens,
        ignore_eos=args.workflow == "smoke",
    )
    engine = llm.llm_engine
    stats = [llm.collective_rpc("wisp_stats")[0]]
    controller = None
    peaks = []
    round_sampler = nullcontext
    if harness:
        core = engine.engine_core.engine_core
        round_sampler = partial(
            harness["_KVSampler"], core.scheduler.kv_cache_manager.block_pool
        )
        # This benchmark owns the engine and explicitly drives one decision per
        # timed round, after the reference sampler stops. Exclude the warmup.
        controller = core.wisp_controller
        core.wisp_controller = None
        llm.generate(
            [rounds[0][0][2]],
            SamplingParams(temperature=0, max_tokens=4),
            use_tqdm=False,
        )
    turns = {}
    start = time.monotonic()
    for batch in rounds:
        with round_sampler() as sampler:
            started = time.monotonic()
            for sid, turn, prompt in batch:
                key = f"{sid}/{turn}"
                turns[key] = {
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()
                }
                engine.add_request(key, prompt, params)
            while engine.has_unfinished_requests():
                for output in engine.step():
                    rec = turns[output.request_id]
                    tokens = output.outputs[0].token_ids
                    elapsed = time.monotonic() - started
                    if tokens and "ttft_s" not in rec:
                        rec["ttft_s"] = elapsed
                    if output.finished:
                        rec.update(wall_s=elapsed, token_ids=list(tokens))
        if sampler is not None:
            peaks.append(sampler.peak_used)
            if controller is not None:
                controller.on_drain(sampled_peak=sampler.peak_used)
        stats.append(llm.collective_rpc("wisp_stats")[0])
    wall = time.monotonic() - start
    total = sum(len(t["token_ids"]) for t in turns.values())
    result = {
        "version": __version__,
        "model": args.model,
        "arm": args.arm,
        "workflow": args.workflow,
        "options": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "wall_s": wall,
        "output_tokens": total,
        "output_tokens_per_s": total / wall,
        "stats": stats,
        "sampled_kv_peaks": peaks,
        "turns": turns,
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{len(turns)} turns, {total} tokens, {wall:.2f} s; saved {args.out}")


def compare(a, b):
    def read(path):
        data = json.loads(path.read_text())
        return {
            k: (v["prompt_sha256"], v["token_ids"]) for k, v in data["turns"].items()
        }

    ref, candidate = read(a), read(b)
    if not ref or ref.keys() != candidate.keys():
        raise SystemExit("Different or empty request sets")
    failed = [key for key in ref if ref[key] != candidate[key]]
    if failed:
        raise SystemExit(f"Different prompt or token IDs for {', '.join(failed)}")
    print(
        f"{sum(len(ids) for _, ids in ref.values())} identical token IDs across "
        f"{len(ref)} turns"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="command", required=True)
    comp = commands.add_parser("compare")
    comp.add_argument("reference", type=Path)
    comp.add_argument("candidate", type=Path)
    p = commands.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["native", "fixed", "dynamic"], required=True)
    p.add_argument("--workflow", choices=["smoke", "os", "db"], default="smoke")
    p.add_argument("--wisp-source", type=Path, default=Path.home() / "wisp")
    p.add_argument("--cap", type=int, default=16)
    p.add_argument("--kv-bytes", type=int, default=2 * 1024**3)
    p.add_argument("--gpu-mem-util", type=float, default=0.88)
    p.add_argument("--cpu-offload-gb", type=float, default=0, help="Native arm only")
    p.add_argument("--prefix-caching", action="store_true")
    p.add_argument("--async-scheduling", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--max-model-len", type=int, default=256)
    p.add_argument("--max-batched-tokens", type=int, default=64)
    p.add_argument("--max-tokens", type=int, default=8)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument(
        "--max-num-seqs",
        type=int,
        help="Engine scheduler limit, defaults to the offered concurrency",
    )
    p.add_argument("--burst", action="store_true", help="Double the middle smoke batch")
    p.add_argument("--max-conv", type=int, default=12)
    p.add_argument("--max-turns", type=int, default=3)
    p.add_argument("--prefix-tokens", type=int, default=1500)
    args = ap.parse_args()
    if args.command == "compare":
        compare(args.reference, args.candidate)
    else:
        if args.cpu_offload_gb and args.arm != "native":
            p.error("--cpu-offload-gb applies to the native reference")
        run(args)


if __name__ == "__main__":
    main()
