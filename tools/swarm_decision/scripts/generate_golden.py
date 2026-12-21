#!/usr/bin/env python3
"""Generate `golden_parity.json` for the Nemotron Decision swarm harness on a GX10.

Run this on the GB10/GX10 against a REFERENCE server for `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` (the default
`--model`). Pass `--model` when the reference serves another checkpoint, for example
`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`. It sends the deterministic 25-case suite in both attention layouts
(accurate and fast/packed) and records the complete response bodies plus per-request latency. Standard library only.
It never prints or requires API keys; use a local endpoint.

Two dialects, because the reference servers and REXL3 name the same read differently:

  --dialect systemone (default)  POST /v1/systemone with read_kwargs.decision_attention_layout: what the vLLM image
                                 (vllm/vllm-openai:nemotron-3.5-decision-8b) and SGLang serve.
  --dialect rexl3                POST /v1/decisions with mode: a REXL3 server, for example the CPU reference forward
                                 (REXL3_DECISION_HOST=1), to compare the device path with on the same box.

Either way each record stores the REXL3 request `verify_parity.py` replays.

Examples:
  python3 tools/swarm_decision/scripts/generate_golden.py \\
      --endpoint http://127.0.0.1:8000 --output tools/swarm_decision/golden_parity.json

  python3 tools/swarm_decision/scripts/generate_golden.py --dialect rexl3 \\
      --endpoint http://127.0.0.1:9201 --output tools/swarm_decision/golden_host_reference.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import cases, request_for, systemone_request_for  # noqa: E402
from verify_parity import checked_probabilities  # noqa: E402

ROUTES = {"systemone": "/v1/systemone", "rexl3": "/v1/decisions"}
DEFAULT_REFERENCE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"


def post_json(url: str, payload: dict, timeout: float) -> tuple[dict, float]:
    body = json.dumps(payload, separators=(",", ":")).encode()
    req = urllib.request.Request(url, data=body, headers={"content-type": "application/json"}, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
        elapsed = (time.perf_counter() - start) * 1000.0
        return data, elapsed
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"POST {url} failed with HTTP {e.code}: {detail}") from e


def probe_ready(url: str, timeout: float) -> None:
    """Treat any 2xx from a health path as ready. The body is ignored: some servers return HTTP 200 with no JSON."""
    with urllib.request.urlopen(url, timeout=timeout) as response:
        status = int(getattr(response, "status", None) or response.getcode() or 0)
        response.read()
    if status < 200 or status >= 300:
        raise RuntimeError(f"GET {url} returned HTTP {status}")


def wait_ready(endpoint: str, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    last = "not probed"
    while time.time() < deadline:
        for path in ("/health", "/health/ready"):
            try:
                probe_ready(endpoint + path, 3.0)
                return
            except Exception as e:  # the server may expose only one of these while loading
                last = f"{path}: {e}"
        time.sleep(2.0)
    raise RuntimeError(f"decision server at {endpoint} did not become ready ({last})")


def validate_response(case: dict, mode: str, response: dict) -> None:
    """Every question answered, with the field its type is read by."""
    where = f"{case['id']}/{mode}"
    answers = response.get("answers")
    usage = response.get("usage")
    if not isinstance(answers, dict) or not answers:
        raise RuntimeError(f"{where}: response has no answers object")
    if not isinstance(usage, dict) or "input_tokens" not in usage:
        raise RuntimeError(f"{where}: response has no usage.input_tokens")
    for qid, question in case["questions"].items():
        answer = answers.get(qid)
        if not isinstance(answer, dict):
            raise RuntimeError(f"{where}/{qid}: no answer")
        kind = question["type"]
        if answer.get("type") != kind:
            raise RuntimeError(f"{where}/{qid}: answer type {answer.get('type')!r}, not {kind!r}")
        if not isinstance(answer.get(kind), (int, float, str)):
            raise RuntimeError(f"{where}/{qid}: answer has no {kind!r} value")
        checked_probabilities(answer, f"{where}/{qid}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--endpoint", default=None, help="reference server base URL (default http://127.0.0.1:PORT)")
    p.add_argument(
        "--model",
        default=DEFAULT_REFERENCE_MODEL,
        help="the model name the reference serves (default: nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)",
    )
    p.add_argument("--dialect", choices=sorted(ROUTES), default="systemone")
    p.add_argument("--route", default=None, help="request path (default: the dialect's)")
    p.add_argument("--output", default="tools/swarm_decision/golden_parity.json")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--serve-vllm", action="store_true", help="start `vllm serve` from this Python and stop it when done (needs a vLLM build with NemotronForDecision support)")
    p.add_argument("--vllm-arg", action="append", default=[], help="extra argument passed to `vllm serve`; repeatable")
    p.add_argument("--ready-timeout", type=float, default=900.0)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--modes", default="accurate,fast", help="comma-separated subset of accurate,fast")
    args = p.parse_args()

    endpoint = (args.endpoint or f"http://127.0.0.1:{args.port}").rstrip("/")
    route = args.route or ROUTES[args.dialect]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not modes or any(m not in ("accurate", "fast") for m in modes):
        p.error("--modes must contain only accurate and/or fast")

    proc = None
    if args.serve_vllm:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", args.model, "--port", str(args.port)]
        if not any(a.startswith("--max-model-len") for a in args.vllm_arg):
            # the model card's example budget: 32,767 input tokens a read
            cmd += ["--max-model-len", "32768", "--max-num-batched-tokens", "32768"]
        cmd += args.vllm_arg
        # reproducible scores across batch compositions (model card, "Batch-Invariant Scoring")
        env = dict(os.environ, VLLM_BATCH_INVARIANT="1")
        print(f"starting reference server: VLLM_BATCH_INVARIANT=1 {' '.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, env=env)
    try:
        wait_ready(endpoint, args.ready_timeout)
        records = []
        suite = cases()
        for case in suite:
            for mode in modes:
                sent = systemone_request_for(case, mode, args.model) if args.dialect == "systemone" else request_for(case, mode, args.model)
                response, latency_ms = post_json(endpoint + route, sent, args.request_timeout)
                validate_response(case, mode, response)
                records.append(
                    {
                        "case_id": case["id"],
                        "kind": case["kind"],
                        "mode": mode,
                        # what verify_parity.py replays against REXL3 (no model name: the server's own)
                        "request": request_for(case, mode),
                        "reference_request": sent,
                        "response": response,
                        "latency_ms": latency_ms,
                    }
                )
                print(f"golden {case['id']} {mode}: {latency_ms:.1f} ms", flush=True)
        doc = {
            "schema": "rexl3.swarm_decision.golden.v1",
            "generator": "tools/swarm_decision/scripts/generate_golden.py",
            "reference_model": args.model,
            "reference_dialect": args.dialect,
            "reference_route": route,
            "endpoint": endpoint,
            "created_unix": time.time(),
            "case_count": len(suite),
            "read_count": len(records),
            "records": records,
        }
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        # No sort_keys: a choice's `criteria` is an ordered option list, and sorting its keys would replay a
        # different prompt (options in another order) to REXL3 than the one sent to the reference server.
        out.write_text(json.dumps(doc, indent=2) + "\n")
        print(f"wrote {out} ({len(records)} reads from {len(suite)} cases)")
        return 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
