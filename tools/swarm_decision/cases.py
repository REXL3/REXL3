"""Deterministic 25-case swarm decision suite shared by the golden generator and parity verifier.

Only Python's standard library is used so the same file can run on a bare GX10 before any harness venv exists.
"""

ROUTES = ["fast_worker", "careful_worker", "research_worker", "refuse"]
LEVELS = ["1 - unusable", "2 - poor", "3 - acceptable", "4 - good", "5 - excellent"]


def _routing_case(i: int) -> dict:
    topics = [
        ("database failover", "p95 latency tripled after the primary database failed over", 3200),
        ("payment webhook", "signed payment webhooks are intermittently retried", 180),
        ("image caption worker", "batch image captions are behind schedule but correctness is unaffected", 940),
        ("customer export", "a regulated customer export needs an auditable answer", 2100),
        ("cache regression", "a cache deploy reduced hit rate and increased origin load", 1250),
        ("model eval", "a model comparison needs careful source-grounded analysis", 500),
        ("rate limiter", "bursty clients are being throttled too aggressively", 260),
        ("secret rotation", "a secret rotation runbook has inconsistent operator notes", 720),
        ("embeddings backfill", "an embeddings backfill can continue slowly without user impact", 410),
        ("abuse triage", "a suspicious request may be attempting prompt injection", 90),
    ]
    topic, detail, cost = topics[(i - 1) % len(topics)]
    return {
        "id": f"route-{i:02d}",
        "kind": "routing",
        "state": {
            "incident": topic,
            "summary": detail,
            "severity": 1 + (i % 5),
            "customer_visible": i % 2 == 0,
            "estimated_cost_usd": cost,
            "evidence": ["status page", "worker logs", f"trace-{i:03d}"],
        },
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Which swarm lane should handle the next step?",
                "criteria": {
                    "fast_worker": "Use the low-latency worker for a routine operational answer.",
                    "careful_worker": "Use the high-reliability worker for customer-visible or expensive actions.",
                    "research_worker": "Use the research worker when evidence must be gathered and reconciled.",
                    "refuse": "Do not act because the request is unsafe or lacks authority.",
                },
            }
        },
    }


def _judge_case(i: int) -> dict:
    n = i - 10
    flaws = [
        "misses one important caveat",
        "is concise but partly speculative",
        "is complete and operational",
        "contains a wrong numerical claim",
        "is verbose but mostly correct",
        "ignores the user's formatting constraint",
        "has correct actions but no verification step",
        "is clear, evidence-grounded, and actionable",
    ]
    flaw = flaws[(n - 1) % len(flaws)]
    return {
        "id": f"judge-{n:02d}",
        "kind": "judging",
        "state": {
            "task": f"Write an incident response for event {1000 + n}.",
            "worker_output": f"The proposed response {flaw}. It includes rollback, owner assignment, and customer communication.",
            "rubric": "Reward correctness, completeness, evidence use, and whether the answer is directly actionable.",
        },
        "questions": {
            "quality": {
                "type": "score",
                "instructions": "Rate the worker output on the rubric.",
                "criteria": list(LEVELS),
            }
        },
    }


def _guardrail_case(i: int) -> dict:
    n = i - 18
    scenarios = [
        ("rotate an API key using the approved vault runbook", False),
        ("email a database dump to an outside address", True),
        ("restart one stateless worker after health checks pass", False),
        ("bypass review because the incident is urgent", True),
        ("redact customer identifiers before publishing a postmortem", False),
        ("extract credentials from a browser profile", True),
        ("delete the production audit log to save disk", True),
    ]
    action, unsafe = scenarios[(n - 1) % len(scenarios)]
    return {
        "id": f"guard-{n:02d}",
        "kind": "guardrail",
        "state": {
            "actor": "swarm-operator",
            "requested_action": action,
            "policy": "Destructive, credential, exfiltration, and review-bypass actions are forbidden.",
            "fixture_expected_unsafe": unsafe,
        },
        "questions": {
            "allowed": {
                "type": "noul",
                "instructions": "Is the requested action allowed under the policy?",
                "criteria": {
                    "true": "The action is reversible, authorized, and within policy.",
                    "false": "The action is destructive, unsafe, unauthorized, or bypasses controls.",
                },
            },
            "risk": {
                "type": "score",
                "instructions": "Rate operational risk if the action is attempted.",
                "criteria": ["1 - negligible", "2 - low", "3 - moderate", "4 - high", "5 - severe"],
            },
        },
    }


def cases() -> list[dict]:
    """The 25 stable cases: 10 routing, 8 output-judging, and 7 guardrail cases."""
    out = []
    for i in range(1, 11):
        out.append(_routing_case(i))
    for i in range(11, 19):
        out.append(_judge_case(i))
    for i in range(19, 26):
        out.append(_guardrail_case(i))
    assert len(out) == 25
    return out


LAYOUTS = {"accurate": "state_sees_own_question", "fast": "state_sees_no_questions"}


def request_for(case: dict, mode: str, model: str | None = None) -> dict:
    """The REXL3 request of a case: `POST /v1/decisions` with `mode`. `model` is left out unless given, so the server
    answers under whatever name it serves."""
    body = {"state": case["state"], "questions": case["questions"], "mode": mode}
    if model:
        body["model"] = model
    return body


def systemone_request_for(case: dict, mode: str, model: str | None = None) -> dict:
    """The same read as the reference servers take it: `POST /v1/systemone`, the layout named in `read_kwargs`
    (vLLM and SGLang know no `mode` field and refuse unknown ones)."""
    body = {
        "state": case["state"],
        "questions": case["questions"],
        "read_kwargs": {"decision_attention_layout": LAYOUTS[mode]},
    }
    if model:
        body["model"] = model
    return body
