#!/usr/bin/env python3
"""Replay `golden_parity.json` against REXL3 `POST /v1/decisions` and report parity and latency.

Reports the maximum absolute probability delta, the selected-answer (argmax) match rate, the type match rate, the
largest score delta, and live p50/p95 latency, overall and per mode. Standard library only, so it runs beside the
server on a GX10 without a venv.

What is compared, per question type (the fields every reference server returns):

  choice  `probabilities` by option name; selected = `choice`
  score   `probabilities` by level index, and `score`; selected = the most probable level
  noul    `noul`, the probability of true; selected = whether it is at least 0.5

The exit status is 0 only for PARITY PASS: the golden matches the current suite, every type and input-token count is
equal, the gated argmax rate is at least --min-argmax-match, and no probability is further than --max-prob-delta.
A real mismatch prints PARITY FAIL and exits 2. A runner, environment, network, file, or JSON error prints
PARITY ERROR and exits 1. An all-error comparison still writes the JSON report and exits PARITY FAIL.

The strict defaults (`--max-prob-delta 0.02`, `--min-argmax-match 1.0`) are the starting-point contract for this
harness, not a bound fitted to a passing run. Argmax 1.0 means every question keeps the same selected answer,
except a near-tie flip: when the selected labels differ and the reference probability of the live selected
label is within --near-tie-margin (default 0.02) of the reference top label, the flip is reported separately
and is not counted against the gate. A flip to a label farther below the reference top still fails, even when
the reference top two labels themselves sit inside that margin. A negative --near-tie-margin turns the
exemption off; 1.0 makes argmax match reported-only. The 0.02 figure is a parity bar between implementations
at the same precision, not a bound for comparing a quantized model. Issue #239 is still open on whether a
wider numeric contract is acceptable; until that is settled these defaults stay strict.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cases import LAYOUTS, cases, request_for  # noqa: E402

# Shared with decision_regression_gate.py. Keep these numbers identical until #239 is settled.
DEFAULT_MAX_PROB_DELTA = 0.02
DEFAULT_MIN_ARGMAX_MATCH = 1.0
DEFAULT_NEAR_TIE_MARGIN = 0.02


def post_json(url: str, payload: dict, timeout: float, api_key: str | None = None) -> tuple[dict, float]:
    body = json.dumps(payload, separators=(",", ":")).encode()
    headers = {"content-type": "application/json"}
    if api_key:
        headers["authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
        return data, (time.perf_counter() - start) * 1000.0
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"POST {url} failed with HTTP {e.code}: {detail}") from e


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return math.nan
    xs = sorted(xs)
    pos = (len(xs) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def same_ordered_json(a, b) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return list(a) == list(b) and all(same_ordered_json(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same_ordered_json(x, y) for x, y in zip(a, b))
    return a == b


def validate_golden(golden: dict) -> None:
    def fail(message: str) -> None:
        raise SystemExit(f"golden file failed validation: {message}")

    suite = cases()
    by_id = {case["id"]: case for case in suite}
    records = golden.get("records")
    if not isinstance(records, list) or not records:
        fail("records is missing or empty")
    if golden.get("case_count") != len(suite):
        fail(f"case_count is {golden.get('case_count')!r}, not {len(suite)}")
    if golden.get("read_count") != len(records):
        fail(f"read_count is {golden.get('read_count')!r}, not {len(records)}")
    seen = set()
    modes = set()
    for i, record in enumerate(records):
        where = f"record {i} ({record.get('case_id')!r}/{record.get('mode')!r})"
        case = by_id.get(record.get("case_id"))
        mode = record.get("mode")
        if case is None or mode not in LAYOUTS:
            fail(f"{where}: unknown case or mode")
        pair = (record["case_id"], mode)
        if pair in seen:
            fail(f"{where}: duplicate case/mode record")
        seen.add(pair)
        modes.add(mode)
        request = request_for(case, mode)
        if not same_ordered_json(record.get("request"), request):
            fail(f"{where}: request is not the current cases.py request in order")
        reference = record.get("reference_request")
        if not isinstance(reference, dict):
            fail(f"{where}: reference_request is missing")
        if not same_ordered_json(reference.get("state"), request["state"]) or not same_ordered_json(
            reference.get("questions"), request["questions"]
        ):
            fail(f"{where}: reference_request does not carry the replayed state/questions in order")
        dialect = golden.get("reference_dialect")
        if dialect == "systemone":
            read_kwargs = reference.get("read_kwargs") or {}
            layout = read_kwargs.get("decision_attention_layout") if isinstance(read_kwargs, dict) else None
            if layout != LAYOUTS[mode]:
                fail(f"{where}: reference layout is {layout!r}, not {LAYOUTS[mode]!r}")
        elif dialect == "rexl3":
            if reference.get("mode") != mode:
                fail(f"{where}: reference mode is {reference.get('mode')!r}, not {mode!r}")
        else:
            fail(f"reference_dialect is {dialect!r}")
        answers = record.get("response", {}).get("answers")
        if not isinstance(answers, dict) or list(answers) != list(request["questions"]):
            fail(f"{where}: response answers do not match the request's questions")
    expected = {(case["id"], mode) for case in suite for mode in modes}
    if seen != expected:
        fail(f"records do not cover every case for modes {sorted(modes)}; missing {sorted(expected - seen)}")


def probability_map(answer: dict) -> dict[str, float]:
    """The probabilities two servers can be compared on. A noul is normalized to true/false because the System One
    response names its two options yes/no while REXL3 names them false/true."""
    if answer.get("type") == "noul":
        probs = answer.get("probabilities")
        if isinstance(probs, dict):
            if "yes" in probs and "no" in probs:
                return {"true": float(probs["yes"]), "false": float(probs["no"])}
            if "true" in probs and "false" in probs:
                return {"true": float(probs["true"]), "false": float(probs["false"])}
        value = answer.get("noul")
        return {"true": float(value), "false": 1.0 - float(value)} if isinstance(value, (int, float)) else {}
    probs = answer.get("probabilities")
    return {str(k): float(v) for k, v in probs.items()} if isinstance(probs, dict) else {}


def top_two_margin(probs: dict[str, float]) -> float:
    """Gap between the most and second-most probable labels. A single-label map is never a near-tie."""
    if len(probs) < 2:
        return 1.0
    ordered = sorted(probs.values(), reverse=True)
    return ordered[0] - ordered[1]


def live_label_gap(reference_probs: dict[str, float], ref_top: str | None, live_label: str | None) -> float:
    """Gap from the reference top label to the live selected label.

    A missing label, or a live label that is absent from the reference map, is never a near-tie.
    """
    if not reference_probs or ref_top is None or live_label is None:
        return 1.0
    if ref_top not in reference_probs or live_label not in reference_probs:
        return 1.0
    return reference_probs[ref_top] - reference_probs[live_label]


def selected_label(answer: dict) -> str | None:
    kind = answer.get("type")
    if kind == "choice":
        return str(answer.get("choice"))
    probs = probability_map(answer)
    if kind == "noul":
        return ("true" if probs["true"] >= 0.5 else "false") if probs else None
    if kind == "score":
        if probs:
            # the most probable level, the lowest of equals
            return max(sorted(probs, key=lambda k: int(k) if k.isdigit() else 0), key=lambda k: probs[k])
        score = answer.get("score")
        return str(int(round(float(score)))) if isinstance(score, (int, float)) else None
    return None


def checked_probabilities(answer: dict, where: str) -> dict[str, float]:
    probs = probability_map(answer)
    if not probs:
        raise RuntimeError(f"{where}: answer has no probabilities to compare")
    total = 0.0
    for name, value in probs.items():
        if not math.isfinite(value) or value < -1e-12 or value > 1.0 + 1e-12:
            raise RuntimeError(f"{where}: probability {name!r} is {value!r}")
        total += value
    if abs(total - 1.0) > 1e-6:
        raise RuntimeError(f"{where}: probabilities sum to {total!r}")
    return probs


def compare_record(record: dict, live: dict, near_tie_margin: float = DEFAULT_NEAR_TIE_MARGIN) -> dict:
    """Compare one golden record with a live response.

    Key, type and value mismatches are returned as a row with ``error`` set, so the caller can print
    ``PARITY FAIL`` instead of ending the run with a traceback.
    """
    try:
        return _compare_record(record, live, near_tie_margin)
    except (RuntimeError, KeyError, TypeError, ValueError, AttributeError) as e:
        case_id = record.get("case_id") if isinstance(record, dict) else None
        mode = record.get("mode") if isinstance(record, dict) else None
        return {
            "case_id": case_id,
            "mode": mode,
            "probability_delta": 1.0,
            "score_delta": 0.0,
            "type_matches": 0,
            "argmax_matches": 0,
            "near_tie_argmax_flips": 0,
            "gated_argmax_matches": 0,
            "near_tie_flips": [],
            "questions": 0,
            "error": str(e),
        }


def _compare_record(record: dict, live: dict, near_tie_margin: float) -> dict:
    if not isinstance(record, dict):
        raise RuntimeError("golden record is not an object")
    if not isinstance(live, dict):
        raise RuntimeError("live response is not an object")
    golden = record["response"]
    if not isinstance(golden, dict):
        raise RuntimeError("golden response is not an object")
    where = f"{record['case_id']}/{record['mode']}"
    out = {
        "case_id": record["case_id"],
        "mode": record["mode"],
        "probability_delta": 0.0,
        "score_delta": 0.0,
        "type_matches": 0,
        "argmax_matches": 0,
        "near_tie_argmax_flips": 0,
        "gated_argmax_matches": 0,
        "near_tie_flips": [],
        "questions": 0,
    }
    request_questions = record.get("request", {}).get("questions", {})
    if not isinstance(request_questions, dict):
        raise RuntimeError(f"{where}: request questions are not an object")
    golden_answers = golden.get("answers", {})
    if not isinstance(golden_answers, dict):
        raise RuntimeError(f"{where}: golden answers are not an object")
    if list(golden_answers) != list(request_questions):
        raise RuntimeError(f"{where}: golden answers do not match the request's questions")
    live_answers = live.get("answers", {})
    if not isinstance(live_answers, dict):
        raise RuntimeError(f"{where}: live answers are not an object")
    for qid in request_questions:
        gold_answer = golden_answers[qid]
        live_answer = live_answers.get(qid)
        if not isinstance(gold_answer, dict):
            raise RuntimeError(f"{where}/{qid}: golden answer is not an object")
        if not isinstance(live_answer, dict):
            raise RuntimeError(f"{where}/{qid}: missing live answer")
        out["questions"] += 1
        gp = checked_probabilities(gold_answer, f"{where}/{qid} golden")
        lp = checked_probabilities(live_answer, f"{where}/{qid} live")
        if live_answer.get("type") == gold_answer.get("type"):
            out["type_matches"] += 1
            gold_label = selected_label(gold_answer)
            live_label = selected_label(live_answer)
            if live_label == gold_label:
                out["argmax_matches"] += 1
                out["gated_argmax_matches"] += 1
            else:
                margin = live_label_gap(gp, gold_label, live_label)
                if margin <= near_tie_margin:
                    out["near_tie_argmax_flips"] += 1
                    out["gated_argmax_matches"] += 1
                    out["near_tie_flips"].append(
                        {
                            "question": qid,
                            "golden": gold_label,
                            "live": live_label,
                            "margin": margin,
                        }
                    )
        if lp.keys() != gp.keys():
            raise RuntimeError(f"{where}/{qid}: probability keys {sorted(lp)} != {sorted(gp)}")
        if gold_answer.get("type") == "choice" and live_answer.get("type") == "choice":
            criteria = request_questions[qid].get("criteria")
            if not isinstance(criteria, dict) or not criteria:
                raise RuntimeError(f"{where}/{qid}: choice request criteria are missing")
            for label, answer, probs in (("golden", gold_answer, gp), ("live", live_answer, lp)):
                if not isinstance(answer.get("choice"), str):
                    raise RuntimeError(f"{where}/{qid}: {label} choice is missing or not a string")
                if set(probs) != set(criteria):
                    raise RuntimeError(f"{where}/{qid}: {label} probability keys do not match the request criteria")
                expected = max(criteria, key=lambda k: probs[k])
                if answer["choice"] != expected:
                    raise RuntimeError(f"{where}/{qid}: {label} choice {answer['choice']!r} is not the first most probable option {expected!r}")
        if gold_answer.get("type") == "noul" and live_answer.get("type") == "noul":
            for label, answer, probs in (("golden", gold_answer, gp), ("live", live_answer, lp)):
                value = answer.get("noul")
                if not isinstance(value, (int, float)) or abs(probs["true"] - float(value)) > 1e-6:
                    raise RuntimeError(f"{where}/{qid}: {label} noul does not match its true probability")
        if gold_answer.get("type") == "score" and live_answer.get("type") == "score":
            for label, answer in (("golden", gold_answer), ("live", live_answer)):
                if not isinstance(answer.get("score"), (int, float)) or not math.isfinite(float(answer["score"])):
                    raise RuntimeError(f"{where}/{qid}: {label} score is missing or non-finite")
            if live_answer.get("legend") != gold_answer.get("legend"):
                raise RuntimeError(f"{where}/{qid}: live score legend differs")
            out["score_delta"] = max(out["score_delta"], abs(float(live_answer["score"]) - float(gold_answer["score"])))
        for name, gv in gp.items():
            out["probability_delta"] = max(out["probability_delta"], abs(lp[name] - gv))
    return out


def _rate(matches: int, questions: int) -> float:
    return matches / questions if questions else math.nan


def _fmt(value: float, spec: str) -> str:
    return format(value, spec) if isinstance(value, (int, float)) and math.isfinite(value) else "nan"


def main() -> int:
    try:
        return _run_parity()
    except SystemExit:
        raise
    except (RuntimeError, urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError, KeyError, TypeError, ValueError) as e:
        print(f"PARITY ERROR: {e}")
        return 1


def _run_parity() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--golden", default="tools/swarm_decision/golden_parity.json")
    p.add_argument("--endpoint", required=True, help="REXL3 base URL, for example http://127.0.0.1:9200")
    p.add_argument("--model", default=None, help="send this model name (default: none, the server's own)")
    p.add_argument("--api-key-file", default=None, help="a file holding the server's API key, when it requires one")
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--max-prob-delta", type=float, default=DEFAULT_MAX_PROB_DELTA)
    p.add_argument("--min-argmax-match", type=float, default=DEFAULT_MIN_ARGMAX_MATCH)
    p.add_argument(
        "--near-tie-margin",
        type=float,
        default=DEFAULT_NEAR_TIE_MARGIN,
        help=(
            "reference probability gap from the top label to the live selected label at or below which an "
            "argmax flip is reported separately and not gated (default: 0.02). A negative value turns the "
            "exemption off; 1.0 makes argmax match reported-only"
        ),
    )
    p.add_argument("--report", default=None, help="optional JSON report output path")
    args = p.parse_args()

    golden = json.loads(Path(args.golden).read_text())
    if golden.get("schema") != "rexl3.swarm_decision.golden.v1":
        raise RuntimeError("golden file schema is not rexl3.swarm_decision.golden.v1")
    validate_golden(golden)
    api_key = Path(args.api_key_file).read_text().strip() if args.api_key_file else None
    endpoint = args.endpoint.rstrip("/")
    results = []
    latencies = []
    for record in golden["records"]:
        request = {k: v for k, v in record["request"].items() if k != "model"}
        if args.model:
            request["model"] = args.model
        live, latency = post_json(endpoint + "/v1/decisions", request, args.request_timeout, api_key)
        row = compare_record(record, live, args.near_tie_margin)
        row["latency_ms"] = latency
        live_usage = live.get("usage") if isinstance(live, dict) else None
        golden_usage = record.get("response", {}).get("usage") if isinstance(record.get("response"), dict) else None
        row["input_tokens"] = live_usage.get("input_tokens") if isinstance(live_usage, dict) else None
        row["golden_input_tokens"] = golden_usage.get("input_tokens") if isinstance(golden_usage, dict) else None
        results.append(row)
        latencies.append(latency)

    max_delta = max((r["probability_delta"] for r in results), default=math.nan)
    max_score_delta = max((r["score_delta"] for r in results), default=math.nan)
    total_q = sum(r["questions"] for r in results)
    argmax_match = _rate(sum(r["argmax_matches"] for r in results), total_q)
    gated_argmax_match = _rate(sum(r.get("gated_argmax_matches", 0) for r in results), total_q)
    near_tie_flips = [flip | {"case_id": r["case_id"], "mode": r["mode"]} for r in results for flip in r.get("near_tie_flips", [])]
    near_tie_count = sum(r.get("near_tie_argmax_flips", 0) for r in results)
    type_match = _rate(sum(r["type_matches"] for r in results), total_q)
    # the same prompt on both servers has the same token count: a difference is a prompt difference, found before any number is
    token_mismatches = [r["case_id"] + "/" + r["mode"] for r in results if r["input_tokens"] != r["golden_input_tokens"]]
    p50 = percentile(latencies, 0.50)
    p95 = percentile(latencies, 0.95)
    mean = statistics.fmean(latencies) if latencies else math.nan
    by_mode = {}
    for mode in sorted({r["mode"] for r in results}):
        rows = [r for r in results if r["mode"] == mode]
        qs = sum(r["questions"] for r in rows)
        by_mode[mode] = {
            "reads": len(rows),
            "max_probability_delta": max(r["probability_delta"] for r in rows),
            "argmax_match_rate": _rate(sum(r["argmax_matches"] for r in rows), qs),
            "gated_argmax_match_rate": _rate(sum(r.get("gated_argmax_matches", 0) for r in rows), qs),
            "near_tie_argmax_flips": sum(r.get("near_tie_argmax_flips", 0) for r in rows),
            "p50_ms": percentile([r["latency_ms"] for r in rows], 0.50),
            "p95_ms": percentile([r["latency_ms"] for r in rows], 0.95),
        }

    report = {
        "schema": "rexl3.swarm_decision.parity_report.v1",
        "endpoint": endpoint,
        "golden": args.golden,
        "reads": len(results),
        "questions": total_q,
        "max_probability_delta": max_delta,
        "max_score_delta": max_score_delta,
        "argmax_match_rate": argmax_match,
        "gated_argmax_match_rate": gated_argmax_match,
        "near_tie_margin": args.near_tie_margin,
        "near_tie_argmax_flips": near_tie_count,
        "near_tie_flips": near_tie_flips,
        "type_match_rate": type_match,
        "input_token_mismatches": token_mismatches,
        "latency_ms": {"mean": mean, "p50": p50, "p95": p95},
        "by_mode": by_mode,
        "records": results,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(text + "\n")
    print(f"reads={len(results)} questions={total_q}")
    print(f"max_probability_delta={_fmt(max_delta, '.6f')} max_score_delta={_fmt(max_score_delta, '.6f')}")
    print(f"argmax_match_rate={_fmt(argmax_match, '.4f')} type_match_rate={_fmt(type_match, '.4f')}")
    print(
        f"near_tie_argmax_flips={near_tie_count} gated_argmax_match_rate={_fmt(gated_argmax_match, '.4f')} "
        f"near_tie_margin={args.near_tie_margin:.4f}"
        + (f" (first: {near_tie_flips[0]['case_id']}/{near_tie_flips[0]['mode']}/{near_tie_flips[0]['question']})" if near_tie_flips else "")
    )
    print(f"input_token_mismatches={len(token_mismatches)}" + (f" (first: {token_mismatches[0]}; the two servers built different prompts)" if token_mismatches else ""))
    print(f"latency_ms mean={_fmt(mean, '.1f')} p50={_fmt(p50, '.1f')} p95={_fmt(p95, '.1f')}")
    for mode, row in by_mode.items():
        print(
            f"mode={mode} reads={row['reads']} max_delta={_fmt(row['max_probability_delta'], '.6f')} "
            f"argmax={_fmt(row['argmax_match_rate'], '.4f')} gated_argmax={_fmt(row['gated_argmax_match_rate'], '.4f')} "
            f"near_tie={row['near_tie_argmax_flips']} p50={_fmt(row['p50_ms'], '.1f')}ms p95={_fmt(row['p95_ms'], '.1f')}ms"
        )

    compare_errors = [r["error"] for r in results if r.get("error")]
    if compare_errors:
        print(f"compare_errors={len(compare_errors)} (first: {compare_errors[0]})")
    ok = (
        math.isfinite(max_delta)
        and max_delta <= args.max_prob_delta
        and math.isfinite(gated_argmax_match)
        and gated_argmax_match >= args.min_argmax_match
        and type_match == 1.0
        and not token_mismatches
        and not compare_errors
        and total_q > 0
    )
    print("PARITY PASS" if ok else "PARITY FAIL")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
