# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build one reusable WiSP checkpoint from independent requests or expert routes."""

import argparse
import gzip
import hashlib
import json
import os
from itertools import islice
from pathlib import Path

from .client import require
from .run import BACKENDS


def records(path, limit, digest):
    """Accept JSONL (optionally gzipped) or a directory of packed HTTP payloads."""
    if path.is_dir():
        pack = json.loads((path / "pack.json").read_bytes())
        for request in islice(pack["requests"], limit):
            rid = request["rid"]
            require(Path(rid).name == rid, "Invalid request ID")
            raw = (path / "payloads" / f"{rid}.json").read_bytes()
            require(
                hashlib.sha256(raw).hexdigest() == request["sha256"],
                f"Bad digest for {rid}",
            )
            digest.update(raw + b"\n")
            yield json.loads(raw)
    else:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rb") as stream:
            for line in islice((line for line in stream if line.strip()), limit):
                digest.update(line)
                yield json.loads(line)


def parse_request(row, model, default_tokens):
    require(isinstance(row, dict), "Expected a request object")
    require(Path(row.get("model", model)).name == model, "Different warmup model")
    prompt = row.get("prompt_token_ids", row.get("prompt"))
    if isinstance(prompt, list):
        require(
            prompt and all(type(n) is int and n >= 0 for n in prompt),
            "Invalid prompt IDs",
        )
        prompt = {"prompt_token_ids": prompt}
    else:
        require(
            isinstance(prompt, str) and prompt.strip(), "Expected text or token IDs"
        )
    ref = row.get("output_token_ids", row.get("ref"))
    encoded = row.get("vllm_xargs", {}).get("kwai_reference")
    if encoded is not None:
        require(isinstance(encoded, str), "Expected kwai_reference JSON string")
        decoded = json.loads(encoded)
        require(ref is None or ref == decoded, "Conflicting reference tokens")
        ref = decoded
    if ref is not None:
        require(
            isinstance(ref, list)
            and ref
            and all(type(t) is int and t >= 0 for t in ref),
            "Invalid output token IDs",
        )
    count = row.get("max_tokens", len(ref) if ref else default_tokens)
    require(
        type(count) is int and count > 0 and (ref is None or len(ref) == count),
        "Invalid max_tokens for warmup",
    )
    return prompt, count, ref


def collect_requests(args, items):
    # No serving traffic or checkpoint is shared with the evaluation process.
    name = Path(args.model).name
    if name in BACKENDS:
        os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ.update(
        WISP_MODE="paged",
        WISP_PLUGIN_DISABLE="0",
        WISP_DYNAMIC="0",
        WISP_PREFETCH="0",
        WISP_COOCCUR_ONLINE="0",
        WISP_CAP_EXPERTS=str(args.cap),
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
    )
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.fused_moe.wisp import bind_predictor

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        attention_backend=BACKENDS.get(name),
        seed=0,
        enforce_eager=True,
        max_num_seqs=1,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_batched_tokens,
        gpu_memory_utilization=args.util,
        distributed_executor_backend="uni",
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        language_model_only=True,
        trust_remote_code=args.trust_remote_code,
        scheduler_cls="benchmarks.wisp_trace.collector.WarmupScheduler",
        logits_processors=[
            "vllm.v1.sample.logits_processor.reference:ReferenceTokenLogitsProcessor"
        ],
    )
    engine = llm.llm_engine.engine_core
    try:
        scheduler = engine.engine_core.scheduler
        scheduler.include_prefill = args.include_prefill
        # Bind only after vLLM finishes dummy forwards. Training never issues
        # speculative copies or depends on the evaluation predictor's state.
        predictor = bind_predictor(scheduler.vllm_config, collect_only=True)
        scheduler.collector = predictor
        count = 0
        for prompt, length, reference in items:
            start_steps = predictor.steps
            params = SamplingParams(
                temperature=0,
                ignore_eos=True,
                max_tokens=length,
                extra_args={"kwai_reference": json.dumps(reference)}
                if reference
                else None,
            )
            (response,) = llm.generate([prompt], params, use_tqdm=False)
            actual = list(response.outputs[0].token_ids)
            require(
                len(actual) == length and (reference is None or actual == reference),
                f"Warmup completion mismatch at request {count + 1}",
            )
            observations = predictor.steps - start_steps
            require(
                observations >= length
                if args.include_prefill
                else observations == length - 1,
                f"Unexpected number of routing steps at request {count + 1}",
            )
            count += 1
        # Do not retain references to the model's weight tensors while saving.
        predictor.layers = []
        return predictor, count
    finally:
        engine.shutdown()


def collect_routes(items, model, width, include_prefill):
    from vllm.v1.wisp_checkpoint import CoactivationTable

    require(
        width is not None and width > 0, "Set --experts-per-layer for recorded routes"
    )
    table = None
    count = 0
    for row in items:
        count += 1
        require(
            isinstance(row, dict) and row.get("phase") in ("prefill", "decode"),
            f"Missing phase at route step {count}",
        )
        require(Path(row.get("model", model)).name == model, "Different route model")
        layers = row.get("experts")
        require(
            isinstance(layers, list) and len(layers) > 1,
            "Expected experts per MoE layer",
        )
        if table is None:
            table = CoactivationTable([width] * len(layers), model)
        require(len(layers) == len(table.widths), "Layer count changed in trace")
        seen = {}
        for i, ids in enumerate(layers):
            require(
                isinstance(ids, list)
                and ids
                and all(type(e) is int and 0 <= e < width for e in ids),
                f"Bad routes at step {count}, layer {i}",
            )
            seen[i] = set(ids)
        if include_prefill or row["phase"] == "decode":
            table.record(seen)
    require(table is not None and table.steps > 0, "No eligible route steps")
    return table, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--requests", type=Path, help="Warmup JSONL or workload/ directory"
    )
    source.add_argument(
        "--routes", type=Path, help="Recorded per-step expert JSONL (CPU only)"
    )
    parser.add_argument("--model", required=True, help="Local model path or model ID")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experts-per-layer", type=int, help="Expert ID bound for --routes"
    )
    parser.add_argument("--include-prefill", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Limit input records before phase selection"
    )
    parser.add_argument("--cap", type=int, default=24)
    parser.add_argument("--util", type=float, default=0.475)
    parser.add_argument("--max-model-len", type=int, default=-1)
    parser.add_argument("--max-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    require(args.limit is None or args.limit > 0, "Limit must be positive")
    if not args.check_only and args.output.exists():
        raise FileExistsError(args.output)
    model = Path(args.model).name
    digest = hashlib.sha256()
    data = records(args.requests or args.routes, args.limit, digest)
    if args.routes:
        table, count = collect_routes(
            data, model, args.experts_per_layer, args.include_prefill
        )
    else:
        items = (parse_request(row, model, args.max_tokens) for row in data)
        if args.check_only:
            count = decode_steps = 0
            for _, length, _ in items:
                count += 1
                decode_steps += length - 1
            require(count > 0, "No input requests")
            require(args.include_prefill or decode_steps > 0, "No decode steps")
            print(
                json.dumps(
                    dict(
                        model=model,
                        records=count,
                        decode_steps=decode_steps,
                        source_sha256=digest.hexdigest(),
                    )
                )
            )
            return
        table, count = collect_requests(args, items)
    metadata = dict(
        source="routes" if args.routes else "requests",
        source_sha256=digest.hexdigest(),
        records=count,
        include_prefill=args.include_prefill,
    )
    require(
        table.steps > 0,
        "No eligible steps. Decode-only warmup needs at least two output tokens.",
    )
    checksum = None if args.check_only else table.save(args.output, metadata=metadata)
    print(
        json.dumps(
            dict(
                model=model,
                steps=table.steps,
                sha256=checksum,
                pairs=sum(len(r) for r in table.counts.values()),
                **metadata,
            )
        )
    )


if __name__ == "__main__":
    main()
