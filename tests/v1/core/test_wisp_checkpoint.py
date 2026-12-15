# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""WiSP predictor state and replay controls without a GPU."""

import gzip
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from benchmarks.wisp_trace import compare
from benchmarks.wisp_trace.collector import WarmupScheduler
from benchmarks.wisp_trace.observer import PrefetchMetrics
from benchmarks.wisp_trace.report import prefetch_summary
from benchmarks.wisp_trace.run import prefetch_settings
from benchmarks.wisp_trace.warmup import (
    collect_requests,
    collect_routes,
    parse_request,
    records,
)
from vllm.model_executor.layers.fused_moe.wisp import (
    CoactivationPredictor,
    PagedExperts,
    bind_predictor,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.wisp_checkpoint import CoactivationTable, file_sha256

ROUTES = [
    {"phase": "prefill", "experts": [[0, 2], [2]]},
    {"phase": "decode", "experts": [[0, 0], [1, 3]]},
    {"phase": "decode", "experts": [[0], [3]]},
]


@pytest.mark.parametrize("ext", [".json", ".json.gz"])
def test_reproducible_checkpoint(tmp_path, ext):
    path = tmp_path / ("warm" + ext)
    table, count = collect_routes(ROUTES, "toy", 4, False)
    assert count == 3 and table.steps == 2
    assert table.marginals == {(0, 0): 2, (1, 3): 2, (1, 1): 1}
    assert table.counts == {(0, 0, 1): {1: 1, 3: 2}}
    assert collect_routes(ROUTES, "toy", 4, True)[0].steps == 3
    digest = table.save(path)
    with pytest.raises(FileExistsError):
        table.save(path)
    assert digest == table.save(tmp_path / ("copy" + ext))
    copy = CoactivationTable([4, 4], "toy")
    copy.load(path, digest)
    assert copy.counts == table.counts and copy.marginals == table.marginals
    assert copy.steps == 2 and copy.checkpoint_sha256 == digest
    with pytest.raises(ValueError, match="fresh"):
        copy.load(path)
    with pytest.raises(ValueError, match="SHA-256"):
        CoactivationTable([4, 4]).load(path, "0" * 64)
    with pytest.raises(ValueError, match="different model"):
        CoactivationTable([4, 4], "other").load(path)
    with pytest.raises(ValueError, match="geometry"):
        CoactivationTable([4, 5], "toy").load(path)


@pytest.mark.parametrize(
    "pair",
    [
        [1, 1, 0, 0, 1],
        [0, 0, 1, 4, 1],
        [0, 0, 1, 3, 0],
        [0, 0, 1, 3, 3],
        [0, 0, 1, 3, True],
    ],
)
def test_invalid_pair(tmp_path, pair):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"marginals": [[0, 0, 2]], "pairs": [pair]}))
    with pytest.raises(ValueError):
        CoactivationTable([4, 4]).load(path)


def test_warm_start_isolation_and_collect_only(tmp_path, monkeypatch):
    path = tmp_path / "warm.json.gz"
    digest = collect_routes(ROUTES, "toy", 4, False)[0].save(path)
    monkeypatch.setenv("WISP_COOCCUR_PATH", str(path))
    monkeypatch.setenv("WISP_COOCCUR_SHA256", digest)
    layers = [
        Mock(
            spec=PagedExperts,
            mode="paged",
            pager=SimpleNamespace(cap=2, num_experts=4, prefetch=Mock()),
        )
        for _ in range(2)
    ]
    config = SimpleNamespace(
        model_config=SimpleNamespace(model="org/toy"),
        compilation_config=SimpleNamespace(
            static_all_moe_layers=["a", "b"],
            static_forward_context={
                key: SimpleNamespace(quant_method=m)
                for key, m in zip(["a", "b"], layers)
            },
        ),
    )
    collector = bind_predictor(config, collect_only=True)
    assert collector.steps == 0 and collector.checkpoint_sha256 is None
    for i, layer in enumerate(layers):
        assert layer.layer_index == i and layer.predictor is collector
        layer.predictor.observe(i, {i})
    assert collector.steps == 1
    layers[1].pager.prefetch.assert_not_called()
    for online in (True, False, True):
        monkeypatch.setenv("WISP_COOCCUR_ONLINE", str(int(online)))
        p = CoactivationPredictor(layers, "toy")
        assert p.steps == 2
        p.observe(0, {0})
        layers[1].pager.prefetch.assert_called_with([3, 1])
        p.observe(1, {2})
        assert p.steps == 2 + int(online)
        assert p.counts[0, 0, 1][2] == int(online)
        assert file_sha256(path) == digest


def test_warmup_scheduler_excludes_final_prefill_chunk(monkeypatch):
    scheduler = WarmupScheduler.__new__(WarmupScheduler)
    scheduler.collector = SimpleNamespace()
    req = SimpleNamespace(num_prompt_tokens=4, num_computed_tokens=0)
    scheduler.requests = {"r": req}

    def advance(s, out):
        req.num_computed_tokens += out.num_scheduled_tokens.get("r", 0)

    monkeypatch.setattr(Scheduler, "_update_after_schedule", advance)
    for scheduled, expected in [
        ({"r": 2}, False),
        ({"r": 2}, False),
        ({"r": 1}, True),
        ({}, False),
    ]:
        scheduler._update_after_schedule(
            SimpleNamespace(num_scheduled_tokens=scheduled)
        )
        assert scheduler.collector.online is expected
    req.num_computed_tokens = 0
    scheduler.include_prefill = True
    scheduler._update_after_schedule(SimpleNamespace(num_scheduled_tokens={"r": 2}))
    assert scheduler.collector.online


@pytest.mark.parametrize("bad", [None, "completion", "steps"])
def test_request_collection(monkeypatch, bad):
    import os

    import vllm
    from vllm.model_executor.layers.fused_moe import wisp

    monkeypatch.setattr(os, "environ", os.environ.copy())
    layers = [
        SimpleNamespace(pager=SimpleNamespace(cap=2, num_experts=4, prefetch=Mock()))
        for _ in range(2)
    ]
    predictor = CoactivationPredictor(layers, collect_only=True)
    scheduler = SimpleNamespace(vllm_config=object())
    engine = SimpleNamespace(
        engine_core=SimpleNamespace(scheduler=scheduler), shutdown=Mock()
    )
    bind = Mock(return_value=predictor)
    monkeypatch.setattr(wisp, "bind_predictor", bind)

    def generate(prompts, params, use_tqdm):
        assert params.extra_args == {"kwai_reference": "[3, 4]"}
        assert not scheduler.include_prefill
        if bad != "steps":
            scheduler.collector.observe(0, {0})
            scheduler.collector.observe(1, {1, 3})
        ids = [4, 3] if bad == "completion" else [3, 4]
        return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids)])]

    llm = SimpleNamespace(
        llm_engine=SimpleNamespace(engine_core=engine), generate=generate
    )
    monkeypatch.setattr(vllm, "LLM", Mock(return_value=llm))
    args = SimpleNamespace(
        model="toy",
        cap=2,
        max_model_len=32,
        max_batched_tokens=8,
        util=0.4,
        include_prefill=False,
        trust_remote_code=False,
    )
    items = [("hello", 2, [3, 4])]
    if bad:
        with pytest.raises(ValueError, match="completion mismatch|routing steps"):
            collect_requests(args, items)
    else:
        table, count = collect_requests(args, items)
        assert count == table.steps == 1
        assert table.counts[0, 0, 1] == {1: 1, 3: 1}
        assert not predictor.layers
    bind.assert_called_once_with(scheduler.vllm_config, collect_only=True)
    engine.shutdown.assert_called_once()


def test_input_modes(tmp_path):
    path = tmp_path / "requests.jsonl.gz"
    row = {"prompt": [1, 2], "vllm_xargs": {"kwai_reference": "[3,4]"}}
    line = json.dumps(row).encode() + b"\n"
    with gzip.open(path, "wb") as stream:
        stream.write(line * 2)
    digest = hashlib.sha256()
    assert list(records(path, 1, digest)) == [row]
    assert digest.digest() == hashlib.sha256(line).digest()
    assert parse_request(row, "toy", 10) == ({"prompt_token_ids": [1, 2]}, 2, [3, 4])
    assert parse_request({"prompt": "hello"}, "toy", 10) == ("hello", 10, None)
    with pytest.raises(ValueError, match="Conflicting"):
        parse_request(dict(row, ref=[5]), "toy", 10)
    with pytest.raises(ValueError, match="No eligible"):
        collect_routes(ROUTES[:1], "toy", 4, False)
    with pytest.raises(ValueError, match="Bad routes"):
        collect_routes(ROUTES, "toy", 3, False)


def test_prefetch_settings(tmp_path):
    args = SimpleNamespace(
        prefetch_checkpoint=None, prefetch=False, freeze_prefetch=False, check_only=True
    )
    cap = {"moe_layers": 2, "experts_per_layer": 4}
    assert prefetch_settings(args, "toy", cap)["WISP_PREFETCH"] == "0"
    args.prefetch = True
    assert prefetch_settings(args, "toy", cap)["WISP_COOCCUR_ONLINE"] == "1"
    args.prefetch = False
    args.freeze_prefetch = True
    with pytest.raises(ValueError, match="requires"):
        prefetch_settings(args, "toy", cap)
    args.prefetch_checkpoint = tmp_path / "warm.json"
    digest = collect_routes(ROUTES, "toy", 4, False)[0].save(args.prefetch_checkpoint)
    for frozen in (False, True):
        args.freeze_prefetch = frozen
        env = prefetch_settings(args, "toy", cap)
        assert env["WISP_PREFETCH"] == "1"
        assert env["WISP_COOCCUR_SHA256"] == digest
        assert env["WISP_COOCCUR_ONLINE"] == str(int(not frozen))


def test_prefetch_accounting():
    metrics = PrefetchMetrics()
    metrics.predict(0, [])
    metrics.score(0, {1})
    metrics.predict(0, [2, 3])
    metrics.score(0, {1, 2})
    for e in (2, 3, 4):
        metrics.loaded_expert(0, e)
    metrics.consume(0, {2})
    metrics.consume(0, {2})
    metrics.discard(0, 3)
    counts = [
        dict(observed_steps=4),
        dict(observed_steps=4, pager={"prefetched": 3}, prefetch=metrics.snapshot()),
    ]
    setup = {"prefetch": True, "online": False}
    outcome = prefetch_summary(counts, setup, 100)
    assert outcome["prediction_precision"] == 0.5
    assert outcome["prediction_recall"] == outcome["useful_load_rate"] == 1 / 3
    assert outcome["unused_h2d_bytes"] == 200
    assert outcome["resident_unused"] == outcome["evicted_unused"] == 1
    counts[1]["observed_steps"] += 1
    with pytest.raises(ValueError, match="state drift"):
        prefetch_summary(counts, setup, 100)
    setup["online"] = True
    assert prefetch_summary(counts, setup, 100)["final_steps"] == 5


def test_compare_policy(monkeypatch):
    def collect(name):
        return dict(
            prefetch=True, prefetch_online=False, checkpoint_sha256=name, model="toy"
        ), {}

    monkeypatch.setattr(compare, "collect", collect)
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        compare.compare(["a", "b"])
    data = compare.compare(["a", "b"], allow_prefetch_difference=True)
    assert data["profile"] == {"model": "toy"}
    assert data["runs"]["a"]["checkpoint_sha256"] == "a"
