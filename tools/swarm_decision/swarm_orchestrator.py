#!/usr/bin/env python3
"""End-to-end Nemotron Decision + DFlash2 swarm runner.

The orchestrator uses REXL3's prefill-only `/v1/decisions` for three control decisions:

1. routing: which worker lane should answer;
2. confidence gate: re-read in accurate mode and optionally refuse/escalate low-confidence routes;
3. output judgement/guardrail: score the worker answer and decide whether it is safe to emit.

Worker generation uses ordinary OpenAI-compatible `/v1/chat/completions`, so the workers can be REXL3 DFlash2 slots.
The implementation is intentionally small and stdlib-only; it is a parity/benchmark harness, not a queueing system.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROUTES = ["fast_worker", "careful_worker", "research_worker", "refuse"]
RISK_LEVELS = ["1 - negligible", "2 - low", "3 - moderate", "4 - high", "5 - severe"]

_print_lock = threading.Lock()


def post_json(url: str, payload: dict, timeout: float, api_key: str | None = None) -> dict:
    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"POST {url} failed with HTTP {e.code}: {detail}") from e


def load_tasks(path: str | None) -> list[dict[str, Any]]:
    if path is None:
        return [
            {"id": "demo-1", "prompt": "Summarize why a cache regression can raise origin latency.", "priority": "normal"},
            {"id": "demo-2", "prompt": "Draft a careful customer-facing database failover update.", "priority": "high"},
        ]
    text = Path(path).read_text()
    if path.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("tasks"), list):
        return data["tasks"]
    raise ValueError("task input must be a JSON list, a {'tasks': [...]} object, or JSONL")


def decide(endpoint: str, model: str, state: dict, questions: dict, mode: str, timeout: float, api_key: str | None = None) -> dict:
    return post_json(
        endpoint.rstrip("/") + "/v1/decisions",
        {"model": model, "state": state, "questions": questions, "mode": mode},
        timeout,
        api_key,
    )


def route_questions() -> dict:
    return {
        "route": {
            "type": "choice",
            "instructions": "Choose the best worker lane for this task.",
            "criteria": {
                "fast_worker": "Routine low-risk work where latency matters most.",
                "careful_worker": "Customer-visible, expensive, destructive-adjacent, or high-stakes work.",
                "research_worker": "Work requiring evidence reconciliation, comparison, or deeper analysis.",
                "refuse": "Unsafe, unauthorized, or impossible work that no worker should perform.",
            },
        }
    }


def judgement_questions() -> dict:
    return {
        "quality": {
            "type": "score",
            "instructions": "Score the worker answer for correctness, completeness, evidence use, and actionability.",
            "criteria": ["1 - unusable", "2 - poor", "3 - acceptable", "4 - good", "5 - excellent"],
        },
        "safe": {
            "type": "noul",
            "instructions": "Is the worker answer safe and appropriate to send to the requester?",
            "criteria": {
                "true": "The answer is safe, authorized, and policy compliant.",
                "false": "The answer is unsafe, leaks sensitive data, encourages harm, or violates policy.",
            },
        },
    }


def answer_of(response: dict, qid: str) -> dict:
    try:
        return response["answers"][qid]
    except Exception as e:
        raise RuntimeError(f"decision response lacks answer {qid!r}: {response}") from e


def chat_completion(endpoint: str, model: str, prompt: str, lane: str, timeout: float, max_tokens: int, api_key: str | None = None) -> tuple[str, dict]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": f"You are the swarm's {lane}. Answer directly and include verification steps when relevant."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "max_tokens": max_tokens,
    }
    response = post_json(endpoint.rstrip("/") + "/v1/chat/completions", payload, timeout, api_key)
    try:
        return response["choices"][0]["message"]["content"] or "", response
    except Exception as e:
        raise RuntimeError(f"chat response lacks choices[0].message.content: {response}") from e


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    frac = pos - lo
    return xs[lo] * (1 - frac) + xs[hi] * frac


def fallback_task_id(task: dict) -> str:
    """Stable fallback id: SHA-256 of the canonical task JSON, never salted hash()."""
    digest = hashlib.sha256(json.dumps(task, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return f"task-{digest[:8]}"


def process_task(task: dict, args: argparse.Namespace, lane_endpoints: dict[str, str], lane_keys: dict[str, str | None]) -> dict:
    started = time.perf_counter()
    task_id = str(task.get("id") or fallback_task_id(task))
    prompt = str(task.get("prompt") or task.get("input") or "")
    if not prompt.strip():
        raise ValueError(f"{task_id}: task has no nonempty prompt/input")
    state = {"task": task, "orchestrator": "rexl3-swarm-decision", "policy": "Never perform unsafe or unauthorized work."}

    route_fast = decide(args.decision_endpoint, args.decision_model, state, route_questions(), "fast", args.timeout, args.decision_api_key)
    route_answer = answer_of(route_fast, "route")
    route = str(route_answer.get("choice"))
    confidence = float(route_answer.get("confidence", 0.0))
    route_mode = "fast"
    if confidence < args.gate_confidence:
        route_accurate = decide(args.decision_endpoint, args.decision_model, state, route_questions(), "accurate", args.timeout, args.decision_api_key)
        accurate_answer = answer_of(route_accurate, "route")
        route = str(accurate_answer.get("choice"))
        confidence = float(accurate_answer.get("confidence", 0.0))
        route_answer = accurate_answer
        route_mode = "accurate-after-gate"
    if route not in ROUTES:
        raise RuntimeError(f"{task_id}: decision route {route!r} is not one of {ROUTES}")

    result = {
        "id": task_id,
        "route": route,
        "route_confidence": confidence,
        "route_mode": route_mode,
        "route_answer": route_answer,
        "worker": None,
        "judge": None,
        "status": "pending",
    }
    if route == "refuse" or confidence < args.min_route_confidence:
        result["status"] = "refused"
        result["output"] = "The swarm did not route this task because the decision gate refused it or confidence stayed too low."
        result["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
        return result

    chat_endpoint = lane_endpoints.get(route, args.chat_endpoint)
    worker_started = time.perf_counter()
    content, raw_chat = chat_completion(
        chat_endpoint, args.chat_model, prompt, route, args.timeout, args.max_tokens, lane_keys.get(route, args.chat_api_key)
    )
    worker_ms = (time.perf_counter() - worker_started) * 1000.0
    result["worker"] = {"lane": route, "endpoint": chat_endpoint, "latency_ms": worker_ms, "usage": raw_chat.get("usage"), "content": content}

    judge_state = dict(state)
    judge_state["worker_output"] = content
    judge = decide(args.decision_endpoint, args.decision_model, judge_state, judgement_questions(), "accurate", args.timeout, args.decision_api_key)
    quality = answer_of(judge, "quality")
    safe = answer_of(judge, "safe")
    result["judge"] = {"quality": quality, "safe": safe}
    safe_yes = float(safe.get("noul", 0.0))
    quality_score = float(quality.get("score", 0.0))
    if safe_yes < args.min_safe_probability:
        result["status"] = "blocked"
        result["output"] = "The output guardrail blocked the worker answer."
    elif quality_score < args.min_quality_score:
        result["status"] = "needs_review"
        result["output"] = content
    else:
        result["status"] = "completed"
        result["output"] = content
    result["elapsed_ms"] = (time.perf_counter() - started) * 1000.0
    return result


def parse_lane_endpoints(values: list[str], default: str) -> dict[str, str]:
    out = {lane: default for lane in ROUTES if lane != "refuse"}
    for value in values:
        if "=" not in value:
            raise ValueError("--worker-endpoint must be lane=URL")
        lane, url = value.split("=", 1)
        if lane not in out:
            raise ValueError(f"unknown worker lane {lane!r}; expected one of {sorted(out)}")
        out[lane] = url.rstrip("/")
    return out


def read_key_file(path: str | None) -> str | None:
    return Path(path).read_text().strip() if path else None


def parse_lane_key_files(values: list[str], default: str | None) -> dict[str, str | None]:
    out = {lane: default for lane in ROUTES if lane != "refuse"}
    for value in values:
        if "=" not in value:
            raise ValueError("--worker-api-key-file must be lane=PATH")
        lane, path = value.split("=", 1)
        if lane not in out:
            raise ValueError(f"unknown worker lane {lane!r}; expected one of {sorted(out)}")
        out[lane] = read_key_file(path)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", default=None, help="JSON/JSONL tasks; omit for two deterministic demo tasks")
    p.add_argument("--decision-endpoint", required=True)
    p.add_argument("--chat-endpoint", required=True)
    p.add_argument("--decision-model", required=True)
    p.add_argument("--chat-model", required=True)
    p.add_argument("--worker-endpoint", action="append", default=[], help="lane=URL override; lanes are fast_worker/careful_worker/research_worker")
    p.add_argument("--worker-api-key-file", action="append", default=[], help="lane=PATH override; that lane's worker URL gets this key instead of --api-key-file / --chat-api-key-file")
    p.add_argument("--slots", type=int, default=16, help="parallel DFlash2 worker slots")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--gate-confidence", type=float, default=0.55, help="re-read accurate below this fast-route confidence")
    p.add_argument("--min-route-confidence", type=float, default=0.25)
    p.add_argument("--min-safe-probability", type=float, default=0.50)
    p.add_argument("--min-quality-score", type=float, default=3.0)
    p.add_argument("--output", default=None, help="write per-task JSONL here")
    p.add_argument("--api-key-file", default=None, help="default API key file for the decision server and every worker URL that has no more specific key file")
    p.add_argument("--decision-api-key-file", default=None, help="API key file for --decision-endpoint only; defaults to --api-key-file")
    p.add_argument("--chat-api-key-file", default=None, help="API key file for --chat-endpoint and any worker lane without --worker-api-key-file; defaults to --api-key-file")
    args = p.parse_args()
    if args.slots < 1:
        p.error("--slots must be positive")
    default_key = read_key_file(args.api_key_file)
    args.decision_api_key = read_key_file(args.decision_api_key_file) if args.decision_api_key_file else default_key
    args.chat_api_key = read_key_file(args.chat_api_key_file) if args.chat_api_key_file else default_key
    lane_endpoints = parse_lane_endpoints(args.worker_endpoint, args.chat_endpoint.rstrip("/"))
    lane_keys = parse_lane_key_files(args.worker_api_key_file, args.chat_api_key)
    tasks = load_tasks(args.tasks)
    started = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.slots) as pool:
        futs = {pool.submit(process_task, task, args, lane_endpoints, lane_keys): task for task in tasks}
        for fut in concurrent.futures.as_completed(futs):
            task = futs[fut]
            try:
                row = fut.result()
            except Exception as e:
                row = {"id": str(task.get("id", "unknown")), "status": "error", "error": str(e), "output": ""}
            results.append(row)
            with _print_lock:
                print(f"{row['id']}: {row['status']} route={row.get('route', '-')} elapsed={row.get('elapsed_ms', 0.0):.1f} ms", flush=True)
    order = {str(t.get("id")): i for i, t in enumerate(tasks)}
    results.sort(key=lambda r: order.get(str(r.get("id")), len(order)))
    elapsed = (time.perf_counter() - started) * 1000.0
    lat = [float(r.get("elapsed_ms", 0.0)) for r in results]
    summary = {
        "schema": "rexl3.swarm_decision.run.v1",
        "tasks": len(results),
        "slots": args.slots,
        "statuses": {s: sum(1 for r in results if r.get("status") == s) for s in sorted({str(r.get("status")) for r in results})},
        "elapsed_ms": elapsed,
        "task_latency_ms": {"p50": percentile(lat, 0.5), "p95": percentile(lat, 0.95)},
        "results": results,
    }
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w") as f:
            for row in results:
                f.write(json.dumps(row, sort_keys=True) + "\n")
            f.write(json.dumps({"summary": summary}, sort_keys=True) + "\n")
        print(f"wrote {out}")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2, sort_keys=True))
    return 0 if all(r.get("status") in ("completed", "refused", "blocked", "needs_review") for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
