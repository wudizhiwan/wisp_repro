# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frozen completions over SSE. Each user runs one FIFO of sessions."""

import asyncio
import hashlib
import json
from pathlib import Path
from time import monotonic_ns, time_ns

import httpx


def require(condition, message):
    if not condition:
        raise ValueError(message)


def select(pack, mode):
    sessions, requests = pack["sessions"], pack["requests"]
    if mode == "full":
        return sessions, requests
    if mode == "mini":
        requests = [r for r in requests if r["rid"] in ("SM15-T001", "SM15-T002")]
    elif mode in ("short", "smoke"):
        requests = [
            r
            for r in requests
            if (r["slot"] == r["turn"] == 1)
            or r["rid"] == "SM15-T002"
            or (mode == "smoke" and r["rid"] == "SM32-T014")
        ]
    else:
        raise ValueError(mode)
    expected = {"mini": 2, "short": 5, "smoke": 6}
    require(len(requests) == expected[mode], "Unexpected SWE subset")
    chosen = {r["session"] for r in requests}
    return [
        dict(s, offered_us=0, terminal_wait_ns=0)
        for s in sessions
        if s["session"] in chosen
    ], requests


def load_inputs(work: Path, mode: str):
    raw = (work / "pack.json").read_bytes()
    pack = json.loads(raw)
    sessions, requests = select(pack, mode)
    if mode == "full":
        require(
            len(requests) == 1014
            and len(sessions) == 32
            and {s["user"] for s in sessions} == {1, 2, 3, 4}
            and all(
                [s["slot"] for s in sessions if s["user"] == u] == list(range(1, 9))
                for u in range(1, 5)
            )
            and [r["rid"] for r in requests if r["ref"] is None] == ["SM32-T014"],
            "Unexpected full SWE workload",
        )
    payloads = {}
    names = {s["session"] for s in sessions}
    require(
        len(names) == len(sessions) and names == {r["session"] for r in requests},
        "Sessions and requests disagree",
    )
    for r in requests:
        rid = r["rid"]
        require(
            rid and Path(rid).name == rid and rid not in payloads, "Invalid request ID"
        )
        data = (work / "payloads" / f"{rid}.json").read_bytes()
        require(
            hashlib.sha256(data).hexdigest() == r["sha256"],
            f"Bad payload digest for {rid}",
        )
        body = json.loads(data)
        require(
            body["model"] == pack["model"]
            and len(body["prompt"]) == r["prompt"]
            and body["max_tokens"] == r["output"]
            and body["stream"]
            and body["return_token_ids"]
            and body["temperature"] == 0
            and body["ignore_eos"],
            f"Unexpected request settings for {rid}",
        )
        encoded = body.get("vllm_xargs", {}).get("kwai_reference")
        if r["ref"] is None:
            require(
                encoded is None and r["output"] == 1, f"Unexpected native probe {rid}"
            )
        else:
            require(
                isinstance(encoded, str)
                and json.loads(encoded) == r["ref"]
                and len(r["ref"]) == r["output"],
                f"Reference mismatch for {rid}",
            )
        payloads[rid] = data
    return pack["model"], hashlib.sha256(raw).hexdigest(), sessions, requests, payloads


def write(stream, **data):
    stream.write(json.dumps(data, separators=(",", ":")) + "\n")


async def completion(client, r, data, tokens):
    rid = r["rid"]
    count, first, last, done, reason, usage = 0, None, None, None, None, None
    headers = {"X-Request-Id": rid, "Content-Type": "application/json"}
    async with client.stream(
        "POST", "/v1/completions", content=data, headers=headers
    ) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            now = monotonic_ns()
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = now
                break
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RuntimeError(f"{rid} {chunk['error']}")
            usage = chunk.get("usage") or usage
            for item in chunk["choices"]:
                if item.get("prompt_token_ids") is not None:
                    require(
                        item["prompt_token_ids"] == json.loads(data)["prompt"],
                        f"{rid} prompt",
                    )
                ids = item.get("token_ids") or []
                if ids:
                    if r["ref"] is not None:
                        require(
                            ids == r["ref"][count : count + len(ids)],
                            f"{rid} token {count}",
                        )
                    write(
                        tokens, rid=rid, ids=ids, mono_ns=now, text=item.get("text", "")
                    )
                    first, last = first or now, now
                    count += len(ids)
                reason = item.get("finish_reason") or reason
    require(
        done
        and first
        and count == r["output"]
        and reason in ("stop", "length")
        and usage
        and usage["prompt_tokens"] == r["prompt"]
        and usage["completion_tokens"] == count,
        f"{rid} incomplete stream",
    )
    tokens.flush()
    return dict(
        first_mono_ns=first,
        last_token_mono_ns=last,
        finish_mono_ns=done,
        cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        or 0,
        prompt_tokens=r["prompt"],
        output_tokens=count,
        finish_reason=reason,
        reference_verified=r["ref"] is not None,
        tpot_ms=(last - first) / 1e6 / (count - 1) if count > 1 else None,
    )


async def until(deadline):
    await asyncio.sleep(max(0, deadline - monotonic_ns()) / 1e9)


async def replay(url, path, mode, sessions, requests, payloads):
    path.mkdir()
    with (
        (path / "events.jsonl").open("x", buffering=1) as events,
        (path / "sse_tokens.jsonl").open("x") as tokens,
    ):
        # A paged, very long prefill may take longer than a normal HTTP timeout.
        async with httpx.AsyncClient(
            base_url=url, trust_env=False, timeout=httpx.Timeout(None, connect=30)
        ) as client:
            origin = monotonic_ns()
            write(
                events,
                event="origin",
                monotonic_ns=origin,
                unix_ns=time_ns(),
                mode=mode,
            )
            for s in sessions:
                write(
                    events,
                    event="session_offer",
                    **s,
                    due_ns=origin + 1000 * s["offered_us"],
                )

            async def lane(user):
                free = origin
                for s in sessions:
                    if s["user"] != user:
                        continue
                    sid = s["session"]
                    start = max(free, origin + 1000 * s["offered_us"])
                    await until(start)
                    write(
                        events,
                        event="session_start",
                        user=user,
                        session=sid,
                        mono_ns=monotonic_ns(),
                    )
                    previous = None
                    for r in requests:
                        if r["session"] != sid:
                            continue
                        wait = r["wait_ns"] if previous is not None else 0
                        due = previous + wait if previous is not None else start
                        await until(due)
                        submit = monotonic_ns()
                        info = dict(
                            rid=r["rid"],
                            session=sid,
                            user=user,
                            turn=r["turn"],
                            slot=s["slot"],
                            submit_mono_ns=submit,
                            due_mono_ns=due,
                        )
                        write(events, event="arrival", **info, wait_ns=wait)
                        result = await completion(client, r, payloads[r["rid"]], tokens)
                        previous = result["last_token_mono_ns"]
                        write(
                            events,
                            event="finish",
                            **info,
                            **result,
                            wait_ms=wait / 1e6,
                            ttft_ms=(result["first_mono_ns"] - submit) / 1e6,
                            e2e_ms=(result["finish_mono_ns"] - submit) / 1e6,
                        )
                    await until(
                        max(result["finish_mono_ns"], previous + s["terminal_wait_ns"])
                    )
                    free = monotonic_ns()
                    write(
                        events,
                        event="session_end",
                        user=user,
                        session=sid,
                        mono_ns=free,
                        terminal_wait_ns=s["terminal_wait_ns"],
                    )

            async with asyncio.TaskGroup() as group:
                for user in sorted({s["user"] for s in sessions}):
                    group.create_task(lane(user))
            write(
                events,
                event="complete",
                mono_ns=monotonic_ns(),
                requests=len(requests),
                sessions=len(sessions),
            )
