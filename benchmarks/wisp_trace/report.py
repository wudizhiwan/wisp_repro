# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Audit WiSP replay logs and produce comparable request, session and run metrics."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .client import load_inputs, require


def rows(path, name):
    source = path / f"{name}.jsonl"
    if source.exists():
        with source.open() as stream:
            yield from map(json.loads, stream)


def table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def ratio(a, b):
    return a / b if b else None


def summary(data):
    samples = [x for x in data if x is not None]
    return dict(
        n=len(samples),
        mean=ratio(sum(samples), len(samples)),
        **{
            f"p{i}": float(np.percentile(samples, i)) if samples else None
            for i in (50, 95, 99)
        },
    )


def unique(entries, key):
    result = {}
    for item in entries:
        rid = key(item)
        require(rid not in result, f"Duplicate record for {rid}")
        result[rid] = item
    return result


def _sessions(path, sessions, requests, events):
    origin = events[0]["monotonic_ns"]
    require(
        events[-1]["event"] == "complete" and events[-1]["requests"] == len(requests),
        "Incomplete trace",
    )

    def index(event, field):
        return unique((e for e in events if e["event"] == event), lambda e: e[field])

    ends = index("finish", "rid")
    arrivals = index("arrival", "rid")
    offers = index("session_offer", "session")
    starts = index("session_start", "session")
    closes = index("session_end", "session")
    require(
        offers.keys()
        == starts.keys()
        == closes.keys()
        == {s["session"] for s in sessions},
        "Session coverage",
    )
    actual = defaultdict(list)
    for chunk in rows(path, "client/sse_tokens"):
        actual[chunk["rid"]].extend(chunk["ids"])
    require(
        ends.keys() == arrivals.keys() == actual.keys() == {r["rid"] for r in requests},
        "Request coverage",
    )
    data = []
    free = defaultdict(lambda: origin)
    for s in sessions:
        sid, user = s["session"], s["user"]
        offer = origin + s["offered_us"] * 1000
        start = starts[sid]["mono_ns"]
        stop = closes[sid]["mono_ns"]
        require(
            offers[sid]["due_ns"] == offer and start >= max(offer, free[user]),
            f"{sid} FIFO",
        )
        previous = None
        tool = s["terminal_wait_ns"]
        turns = [r for r in requests if r["session"] == sid]
        for r in turns:
            rid = r["rid"]
            e = ends[rid]
            ref = r["ref"]
            require(
                (ref == actual[rid] if ref is not None else len(actual[rid]) == 1)
                and (e["prompt_tokens"], e["output_tokens"])
                == (r["prompt"], r["output"]),
                f"{rid} observed token mismatch",
            )
            wait = r["wait_ns"] if previous else 0
            tool += wait
            due = (
                previous["last_token_mono_ns"] + wait
                if previous
                else max(offer, free[user])
            )
            require(
                e["due_mono_ns"] == due == arrivals[rid]["due_mono_ns"]
                and arrivals[rid]["submit_mono_ns"] == e["submit_mono_ns"] >= due
                and e["submit_mono_ns"]
                >= (previous["finish_mono_ns"] if previous else start)
                and e["submit_mono_ns"]
                <= e["first_mono_ns"]
                <= e["last_token_mono_ns"]
                <= e["finish_mono_ns"],
                f"{rid} request timing",
            )
            previous = e
        require(
            stop
            >= max(
                previous["finish_mono_ns"],
                previous["last_token_mono_ns"] + s["terminal_wait_ns"],
            ),
            f"{sid} terminal wait",
        )
        free[user] = stop
        data.append(
            dict(
                user=user,
                slot=s["slot"],
                session=sid,
                offered_s=(offer - origin) / 1e9,
                started_s=(start - origin) / 1e9,
                finished_s=(stop - origin) / 1e9,
                active_s=(stop - start) / 1e9,
                requests=len(turns),
                tool_wait_s=tool / 1e9,
            )
        )
    table(path / "session-analysis.csv", data)
    return (
        ends,
        (events[-1]["mono_ns"] - origin) / 1e9,
        sum(x["tool_wait_s"] for x in data),
    )


def _requests(path, ends):
    engine = list(rows(path, "engine_requests"))

    def rid(row):
        return row["rid"].removeprefix("cmpl-").removesuffix("-0")

    first = unique((r for r in engine if r["first"]), rid)
    final = unique((r for r in engine if r["finished"]), rid)
    admissions = defaultdict(list)
    for row in rows(path, "prefix_admissions"):
        admissions[row["rid"]].append(row)
    require(ends.keys() == first.keys() == final.keys(), "Engine coverage")
    result = []
    for key, e in ends.items():
        history = admissions[first[key]["internal_id"]]
        require(history, f"No admission for {key}")
        a = history[0]
        total = first[key]["total_cached"]
        gpu = a["gpu"]
        cpu = total - gpu
        require(
            total == e["cached_tokens"]
            and 0 <= gpu <= total <= e["prompt_tokens"]
            and cpu <= a["cpu"] <= cpu + 1
            and a["cpu"] == a["lookup_cpu"],
            f"{key} prefix counts",
        )
        st = final[key]["metrics"]
        require(
            not st["is_corrupted"]
            and st["num_generation_tokens"] == e["output_tokens"],
            f"{key} response stats",
        )
        result.append(
            dict(
                rid=key,
                session=e["session"],
                user=e["user"],
                turn=e["turn"],
                prompt=e["prompt_tokens"],
                output=e["output_tokens"],
                gpu_hit=gpu,
                cpu_hit=cpu,
                total_hit=total,
                computed=e["prompt_tokens"] - total,
                admissions=len(history),
                preemptions=max(x["preemptions"] for x in history),
                ttft_ms=e["ttft_ms"],
                tpot_ms=e["tpot_ms"],
                e2e_ms=e["e2e_ms"],
                wait_ms=e["wait_ms"],
                submit_ns=e["submit_mono_ns"],
                first_ns=e["first_mono_ns"],
                done_ns=e["finish_mono_ns"],
                engine_queue_ms=1000 * (st["scheduled_ts"] - st["queued_ts"]),
                engine_prefill_ms=1000 * (st["first_token_ts"] - st["scheduled_ts"]),
                engine_decode_ms=1000 * (st["last_token_ts"] - st["first_token_ts"]),
            )
        )
    table(path / "request-analysis.csv", sorted(result, key=lambda x: x["submit_ns"]))
    return result


def _transfers(path, cap):
    jobs = unique(rows(path, "kv_jobs"), lambda x: x["job"])
    stats = {k: dict(jobs=0, bytes=0, cuda_seconds=0.0) for k in ("H2D", "D2H")}
    for row in rows(path, "dma_kv"):
        job = jobs.pop(row["job"])
        counts = job["gpu_group_counts"]
        widths = row["group_page_bytes"]
        require(
            row["success"]
            and job["kind"] == row["kind"]
            and len(widths) == len(counts) == len(cap["group_block_tokens"])
            and sum(counts) == len(job["gpu_blocks"]) == len(job["cpu_blocks"])
            and all(0 <= n < job["gpu_capacity"] for n in job["gpu_blocks"])
            and all(0 <= n < cap["cpu_blocks"] for n in job["cpu_blocks"])
            and row["bytes"] == sum(a * b for a, b in zip(widths, counts)) > 0,
            f"Invalid transfer {row['job']}",
        )
        v = stats[row["kind"]]
        v["jobs"] += 1
        v["bytes"] += row["bytes"]
        v["cuda_seconds"] += row["native_seconds"]
    require(not jobs, "KV transfers still pending")
    stores = Counter()
    for s in rows(path, "cpu_storage"):
        stores.update(
            scans=1,
            refused=int(s["stored"] is None),
            stored_blocks=s["stored"] or 0,
            evicted_blocks=s["evicted"] or 0,
        )
    return stats, dict(stores)


def _overlap(path, submitted):
    # Retain just two doubles per sample, even for long paged prefills.
    windows = np.fromiter(
        ((x["gpu_start_ms"], x["gpu_end_ms"]) for x in rows(path, "dma_expert_sample")),
        dtype=[("begin", "f8"), ("end", "f8")],
    )
    windows.sort(order="begin")
    end_times = np.maximum.accumulate(windows["end"])
    counts = Counter()
    for job in rows(path, "dma_kv"):
        a, b = job["gpu_start_ms"], job["gpu_end_ms"]
        left = end_times.searchsorted(a, side="right")
        right = windows["begin"].searchsorted(b)
        covered, cursor = 0.0, a
        for start, stop in windows[left:right]:
            covered += max(0.0, min(b, stop) - max(cursor, start))
            cursor = max(cursor, stop)
        kind = job["kind"]
        counts[f"{kind}_jobs"] += 1
        counts[f"{kind}_jobs_with_cuda_sample_overlap"] += int(covered > 0)
        counts[f"{kind}_sampled_overlap_union_ms"] += float(covered)
        if "step" in job:
            counts[f"{kind}_jobs_with_expert_submissions_in_step"] += int(
                job["step"] in submitted
            )
    return len(windows), dict(counts)


def prefetch_summary(counts, setup, expert_bytes):
    first, final = counts[0], counts[-1]
    initial = first.get("observed_steps", 0)
    last = final.get("observed_steps", 0)
    online = setup.get("online", False)
    require(last >= initial and (online or initial == last), "Prediction state drift")
    if not setup["prefetch"]:
        require(final["pager"]["prefetched"] == 0, "Unexpected speculative copies")
        return None
    data = final["prefetch"]
    require(
        data["loaded"]
        == final["pager"]["prefetched"]
        == data["used"] + data["evicted_unused"] + data["resident_unused"]
        and 0 <= data["correct"] <= min(data["predicted"], data["targets"])
        and (not online or last > initial),
        "Prefetch counters disagree",
    )
    return dict(
        **data,
        initial_steps=initial,
        final_steps=last,
        prediction_precision=ratio(data["correct"], data["predicted"]),
        prediction_recall=ratio(data["correct"], data["targets"]),
        useful_load_rate=ratio(data["used"], data["loaded"]),
        speculative_h2d_bytes=data["loaded"] * expert_bytes,
        unused_h2d_bytes=(data["loaded"] - data["used"]) * expert_bytes,
    )


def _experts(path, cap, ends, setup):
    totals = Counter(steps=0, preemptions=0, max_model_concurrency=0)
    steps = {}
    submitted = set()
    for row in rows(path, "per_step"):
        totals["steps"] += 1
        require(row["step"] == totals["steps"], "Missing scheduler step")
        totals["preemptions"] += len(row["preempted"])
        totals["max_model_concurrency"] = max(
            totals["max_model_concurrency"], len(row["scheduled"])
        )
        totals["peak_used_blocks_including_null"] = max(
            totals["peak_used_blocks_including_null"], row["kv_used_including_null"]
        )
        for direction in ("H2D", "D2H"):
            for unit in ("copies", "bytes"):
                totals[f"expert_{direction}_{unit}"] += row[
                    f"expert_weight_{direction.lower()}_{unit}"
                ]
        if row["n_finished"]:
            steps[row["step"]] = row["n_finished"]
        if row["expert_weight_h2d_copies"]:
            submitted.add(row["step"])
    slots = list(rows(path, "dynamic_slots"))
    require([x["step"] for x in slots] == list(steps), "Missing slot snapshot")
    finished = []
    for s in slots:
        require(
            0
            <= s["resident"]
            <= s["total_slots"]
            == cap["moe_layers"] * s["cap_per_layer"]
            and 0 <= s["active_kv_blocks"] < s["kv_blocks"]
            and len(s["finished"]) == steps[s["step"]],
            "Invalid completion state",
        )
        finished.extend(s["finished"])
    require(
        sorted(finished)
        == sorted(
            r["internal_id"] for r in rows(path, "engine_requests") if r["finished"]
        )
        and len(finished) == len(ends),
        "Missing completion",
    )
    counts = list(rows(path, "expert_counts"))
    require(
        [(r["boundary"], r["step"]) for r in counts]
        == [("start", 0)] + [("completion", i) for i in steps],
        "Missing expert counters",
    )
    phases = {}
    for phase, values in counts[-1]["by_phase"].items():
        delta = [a - b for a, b in zip(values, counts[0]["by_phase"][phase])]
        require(
            len(delta) == 4 and delta[0] == sum(delta[1:]) and min(delta) >= 0, phase
        )
        phases[phase] = dict(zip(("needed", "cached", "in_flight", "missing"), delta))
    pager = counts[-1]["pager"]
    samples, overlap = _overlap(path, submitted)
    require(
        sum(v["needed"] for v in phases.values()) > 0
        and pager["misses"] + pager["prefetched"] == totals["expert_H2D_copies"]
        and totals["expert_H2D_bytes"]
        == totals["expert_H2D_copies"] * cap["expert_bytes"]
        and samples == totals["expert_H2D_copies"] // 64,
        "Expert traffic audit",
    )
    pager["hit_rate"] = ratio(pager["hits"], pager["hits"] + pager["misses"])
    return dict(
        step_totals=dict(totals),
        completion_steps=len(steps),
        expert_counts=phases,
        expert_hit_rate=hit_rates(phases),
        prefetch_metrics=prefetch_summary(counts, setup, cap["expert_bytes"]),
        pager=pager,
        expert_timed_H2D_samples=samples,
        time_weighted_overlap=overlap,
    )


def hit_rates(phases):
    rates = {p: ratio(v["cached"], v["needed"]) for p, v in phases.items()}
    rates["overall"] = ratio(
        sum(v["cached"] for v in phases.values()),
        sum(v["needed"] for v in phases.values()),
    )
    return rates


def _decisions(path, cap, setup):
    initial = cap["static_slots_per_layer"]
    previous = initial, cap["gpu_blocks"]
    events = list(rows(path, "wisp_decisions"))
    capacities = [initial]
    for d in events:
        require(
            previous == (d["cap_from"], d["kv_from"])
            and d["expert_bytes_to"] + d["kv_bytes_to"]
            <= d["expert_bytes_from"] + d["kv_bytes_from"]
            and (d["reason"] != "resized" or d["kv_to"] >= d["floor"]),
            "Invalid resize",
        )
        previous = d["cap_to"], d["kv_to"]
        capacities.append(d["cap_to"])
    drains = list(rows(path, "idle"))
    require(
        drains and (drains[-1]["cap_per_layer"], drains[-1]["kv_blocks"]) == previous,
        "Missing final allocation",
    )
    require(bool(events) == setup["dynamic"], "Unexpected controller log")
    return dict(
        initial_cap=initial,
        final_cap=previous[0],
        min_cap=min(capacities),
        max_cap=max(capacities),
        final_kv_blocks=previous[1],
        admission_blocks=setup["admission_blocks"],
        max_feasible_cap=setup["max_feasible_cap"],
        idle_boundaries=len(drains),
        decisions=dict(Counter(x["reason"] for x in events)),
        gpu_prefix_resets=sum(x["prefix_reset"] for x in events),
        resize_ms=sum(x["duration_ms"] for x in events if x["prefix_reset"]),
        restore_h2d_bytes=sum(x["restore_bytes"] for x in events),
        dropped_residents=sum(x["dropped"] for x in events),
    )


def verify(path):
    run = json.loads((path / "run.json").read_text())
    name, digest, sessions, requests, _ = load_inputs(
        Path(run["workload"]), run["mode"]
    )
    require(digest == run["pack_sha256"] and name == run["model"], "Input changed")
    (cap,) = rows(path, "capacity")
    (setup,) = rows(path, "setup")
    require(
        setup["dynamic"] == (run["arm"] == "dynamic")
        and cap["model"] == name
        and all(
            run["capacity"].get(k) == v for k, v in cap.items() if k != "dynamic_slots"
        )
        and setup["prefetch"] == bool(int(run["env"]["WISP_PREFETCH"])),
        "Server profile",
    )
    require(
        setup.get("checkpoint_sha256") == run["env"].get("WISP_COOCCUR_SHA256")
        and setup.get("online", False) == bool(int(run["env"]["WISP_COOCCUR_ONLINE"])),
        "Wrong WiSP checkpoint or learning mode",
    )
    ends, wall, tools = _sessions(
        path, sessions, requests, list(rows(path, "client/events"))
    )
    records = _requests(path, ends)
    prompt, output, gpu, cpu = (
        sum(r[k] for r in records) for k in ("prompt", "output", "gpu_hit", "cpu_hit")
    )
    metrics = {
        k: summary(x[k] for x in records)
        for k in (
            "ttft_ms",
            "tpot_ms",
            "e2e_ms",
            "engine_queue_ms",
            "engine_prefill_ms",
            "engine_decode_ms",
        )
    }
    kv, storage = _transfers(path, cap)
    memory = list(rows(path, "gpu_memory"))
    native = {r["rid"]: r["prompt"] for r in requests if r["ref"] is None}
    probes = {
        item["rid"]: item["ids"]
        for item in rows(path, "client/sse_tokens")
        if item["rid"] in native
    }
    result = dict(
        case=path.name,
        mode=run["mode"],
        arm=run["arm"],
        model=name,
        pack_sha256=digest,
        complete=len(records),
        native_probes=probes,
        peak_allocated=max(x["peak_allocated"] for x in memory),
        peak_reserved=max(x["peak_reserved"] for x in memory),
        references=sum(r["ref"] is not None for r in requests),
        prefetch=setup["prefetch"],
        checkpoint_sha256=setup.get("checkpoint_sha256"),
        prefetch_online=setup.get("online", False),
        alpha=cap["alpha"],
        capacity=cap,
        prompt_tokens=prompt,
        output_tokens=output,
        gpu_hit_tokens=gpu,
        cpu_hit_tokens=cpu,
        gpu_hit_rate=gpu / prompt,
        cpu_hit_rate=cpu / prompt,
        combined_hit_rate=(gpu + cpu) / prompt,
        cpu_hit_rate_after_gpu_miss=ratio(cpu, prompt - gpu),
        wall_s=wall,
        interturn_and_terminal_tools_s=tools,
        request_latencies=metrics,
        ttft_mean_ms=metrics["ttft_ms"]["mean"],
        tpot_mean_ms=metrics["tpot_ms"]["mean"],
        output_tokens_per_s=output / wall,
        requests_per_s=len(records) / wall,
        gpu_blocks=cap["gpu_blocks"],
        cpu_blocks=cap["cpu_blocks"],
        kv_dma=kv,
        cpu_storage=storage,
        allocation=_decisions(path, cap, setup),
        **_experts(path, cap, ends, setup),
    )
    temporary = path / "verified.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(path / "verified.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(verify(parser.parse_args().directory), indent=2))
