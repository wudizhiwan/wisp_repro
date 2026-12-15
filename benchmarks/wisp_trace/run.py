# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one isolated WiSP arm against an unpacked trace and a capacity record."""

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .client import load_inputs, replay, require

ROOT = Path(__file__).resolve().parents[2]
BACKENDS = {
    "Qwen3-30B-A3B-Instruct-2507": "FLASH_ATTN",
    "Qwen3.5-35B-A3B": "TRITON_ATTN",
}


def prefetch_settings(args, name, cap):
    path = args.prefetch_checkpoint
    enabled = args.prefetch or path is not None
    require(
        not args.freeze_prefetch or path is not None,
        "--freeze-prefetch requires --prefetch-checkpoint",
    )
    env = {
        "WISP_PREFETCH": str(int(enabled)),
        "WISP_COOCCUR_ONLINE": str(int(enabled and not args.freeze_prefetch)),
    }
    if path is not None:
        from vllm.v1.wisp_checkpoint import CoactivationTable, file_sha256

        checksum = file_sha256(path)
        env.update(WISP_COOCCUR_PATH=str(path.resolve()), WISP_COOCCUR_SHA256=checksum)
        if args.check_only:
            table = CoactivationTable(
                [cap["experts_per_layer"]] * cap["moe_layers"], name
            )
            table.load(path, checksum)
            print(f"Checkpoint {checksum}, {table.steps} steps")
    return env


def configuration(args, name, cap, port):
    require(name in BACKENDS, f"No frozen replay profile for {name}")
    require((args.model / "config.json").is_file(), "Missing local model")
    require(name == cap["model"] == args.model.name, "Capacity/model/trace mismatch")
    require(
        cap["gpu_blocks"] == cap["cpu_blocks"] >= 2
        and cap["gpu_bytes"]
        == cap["cpu_bytes"]
        == cap["gpu_blocks"] * cap["bytes_per_block"]
        and cap["static_slots"] == cap["static_slots_per_layer"] * cap["moe_layers"],
        "Invalid starting geometry",
    )
    backend = BACKENDS[name]
    connector = dict(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(exact_host_allocation=True),
    )
    cmd = (
        []
        if args.numa is None
        else ["numactl", f"--cpunodebind={args.numa}", f"--preferred={args.numa}"]
    )
    cmd += [
        sys.executable,
        "-B",
        "-m",
        "benchmarks.wisp_trace.serve",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model",
        str(args.model.absolute()),
        "--served-model-name",
        name,
        "--tensor-parallel-size",
        "1",
        "--distributed-executor-backend",
        "uni",
        "--no-async-scheduling",
        "--enforce-eager",
        "--dtype",
        "bfloat16",
        "--seed",
        "0",
        "--gpu-memory-utilization",
        str(args.util),
        "--max-model-len",
        "262144",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "2048",
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-request-id-headers",
        "--num-gpu-blocks-override",
        str(cap["gpu_blocks"]),
        "--kv-offloading-backend",
        "native",
        "--kv-offloading-size",
        str(cap["cpu_bytes"] / 2**30),
        "--scheduler-cls",
        "benchmarks.wisp_trace.observer.ReplayScheduler",
        "--kv-transfer-config",
        json.dumps(connector),
        "--attention-backend",
        backend,
        "--logits-processors",
        "vllm.v1.sample.logits_processor.reference:ReferenceTokenLogitsProcessor",
    ]
    if name == "Qwen3.5-35B-A3B":
        cmd += ["--language-model-only", "--mamba-cache-mode", "align"]
    settings = dict(
        PYTHONPATH=str(ROOT),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        VLLM_USE_SIMPLE_KV_OFFLOAD="0",
        VLLM_BATCH_INVARIANT="1",
        PYTHONHASHSEED="0",
        PYTHONUNBUFFERED="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        WISP_MODE="paged",
        WISP_CAP_EXPERTS=str(cap["static_slots_per_layer"]),
        WISP_DYNAMIC=str(int(args.arm == "dynamic")),
        WISP_TRACE_DIR=str(args.out.resolve()),
    )
    settings.update(prefetch_settings(args, name, cap))
    settings.update(
        {
            k: v
            for k, v in os.environ.items()
            if k.startswith("WISP_DYN_") and k != "WISP_DYN_LOG_FILE"
        }
    )
    return cmd, settings


def sources():
    # HEAD alone doesn't capture experiments run before local edits are committed.
    files = [
        *Path(__file__).resolve().parent.glob("*.py"),
        ROOT / "vllm/model_executor/layers/fused_moe/wisp.py",
        ROOT / "vllm/v1/engine/wisp.py",
        ROOT / "vllm/v1/wisp_checkpoint.py",
        ROOT / "vllm/v1/worker/gpu_worker.py",
        ROOT / "vllm/sampling_params.py",
        ROOT / "vllm/v1/sample/logits_processor/__init__.py",
        ROOT / "vllm/v1/sample/logits_processor/reference.py",
    ]
    return {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(files)
    }


def check_model(model, manifest):
    if manifest is None:
        return None
    contents = manifest.read_bytes()
    files = set()
    for line in contents.decode().splitlines():
        digest, name = line.split("  ", 1)
        require(Path(name).name == name and name not in files, "Invalid model manifest")
        with (model / name).open("rb") as stream:
            require(
                hashlib.file_digest(stream, "sha256").hexdigest() == digest,
                f"Model SHA256 mismatch for {name}",
            )
        files.add(name)
    require(
        {"config.json", "tokenizer.json"} <= files
        and {p.name for p in model.glob("*.safetensors")} <= files,
        "Incomplete checkpoint manifest",
    )
    return hashlib.sha256(contents).hexdigest()


def wait_until(server, check, seconds, label):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited during {label}, check server.log")
        if check():
            return
        time.sleep(0.5)
    raise TimeoutError(label)


def run(args):
    name, digest, sessions, requests, payloads = load_inputs(args.workload, args.mode)
    cap = json.loads(args.capacity.read_text())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd, settings = configuration(args, name, cap, port)
    checkpoint = check_model(args.model, args.model_manifest)
    print(name, args.mode, args.arm, len(requests), "requests", digest, flush=True)
    if args.check_only:
        print(shlex.join(cmd))
        return
    out = args.out
    out.mkdir(parents=True)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    (out / "run.json").write_text(
        json.dumps(
            dict(
                arm=args.arm,
                mode=args.mode,
                model=name,
                workload=str(args.workload.resolve()),
                pack_sha256=digest,
                model_manifest_sha256=checkpoint,
                capacity=cap,
                env=settings,
                command=cmd,
                revision=revision,
                source_sha256=sources(),
                util=args.util,
                requests=len(requests),
            ),
            indent=2,
        )
    )
    (out / "server-command.sh").write_text(shlex.join(cmd) + "\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("WISP_")}
    env.update(settings)
    url = f"http://127.0.0.1:{port}"

    def health():
        try:
            return httpx.get(url + "/health", trust_env=False, timeout=3).is_success
        except httpx.HTTPError:
            return False

    def drained():
        idle = out / "idle.jsonl"
        snapshots = out / "dynamic_slots.jsonl"
        if not idle.exists() or not snapshots.exists():
            return False
        # An earlier idle event can precede the final response and a long resize.
        last = idle.read_text().splitlines()
        if not last:
            return False
        completions = snapshots.read_text().splitlines()
        return (
            bool(completions)
            and json.loads(last[-1])["step"] >= json.loads(completions[-1])["step"]
        )

    with (out / "server.log").open("x") as logfile:
        server = subprocess.Popen(
            cmd,
            stdout=logfile,
            stderr=subprocess.STDOUT,
            cwd=ROOT,
            env=env,
            start_new_session=True,
        )
        try:
            wait_until(server, health, 1800, "startup")
            print("Ready", url, flush=True)
            asyncio.run(
                replay(url, out / "client", args.mode, sessions, requests, payloads)
            )
            wait_until(server, drained, 180, "final drain")
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(90)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()
    from .report import verify

    print(json.dumps(verify(out), indent=2))


if __name__ == "__main__":
    # Always tear down the dedicated server on a cancelled benchmark.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--model-manifest", type=Path, help="Verify checkpoint SHA256SUMS"
    )
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("mini", "short", "smoke", "full"), default="mini"
    )
    parser.add_argument("--arm", choices=("fixed", "dynamic"), default="dynamic")
    parser.add_argument("--util", type=float, default=0.475)
    parser.add_argument("--numa", type=int)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument(
        "--prefetch-checkpoint",
        type=Path,
        help="Load a WiSP v1 JSON or JSON.GZ table and enable prefetch",
    )
    parser.add_argument(
        "--freeze-prefetch",
        action="store_true",
        help="Keep the loaded prediction table fixed during replay",
    )
    parser.add_argument("--check-only", action="store_true")
    run(parser.parse_args())
