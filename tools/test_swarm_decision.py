"""Offline unit tests for the swarm decision harness pure helpers. No network, GPU, or model files."""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
HARNESS = TOOLS / "swarm_decision"
SCRIPTS = HARNESS / "scripts"
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(SCRIPTS))

import cases  # noqa: E402
import decision_regression_gate as gate  # noqa: E402
import generate_golden as golden  # noqa: E402
import swarm_orchestrator as swarm  # noqa: E402
import verify_parity as parity  # noqa: E402


def choice_answer(choice: str, probabilities: dict[str, float], confidence: float = 0.9) -> dict:
    return {"type": "choice", "choice": choice, "probabilities": probabilities, "confidence": confidence}


def noul_answer(true_p: float) -> dict:
    return {"type": "noul", "noul": true_p, "probabilities": {"true": true_p, "false": 1.0 - true_p}}


def score_answer(level: str, probabilities: dict[str, float], score: float, legend: dict | None = None) -> dict:
    answer = {"type": "score", "score": score, "probabilities": probabilities}
    if legend is not None:
        answer["legend"] = legend
    return answer


def golden_record(case: dict, mode: str, answers: dict) -> dict:
    request = cases.request_for(case, mode)
    return {
        "case_id": case["id"],
        "kind": case["kind"],
        "mode": mode,
        "request": request,
        "reference_request": {
            "state": request["state"],
            "questions": request["questions"],
            "read_kwargs": {"decision_attention_layout": cases.LAYOUTS[mode]},
        },
        "response": {"answers": answers, "usage": {"input_tokens": 8}},
    }


def answers_for(case: dict) -> dict:
    out = {}
    for qid, question in case["questions"].items():
        kind = question["type"]
        if kind == "choice":
            labels = list(question["criteria"])
            probs = {label: (0.7 if i == 0 else 0.3 / (len(labels) - 1)) for i, label in enumerate(labels)}
            out[qid] = choice_answer(labels[0], probs)
        elif kind == "noul":
            out[qid] = noul_answer(0.2)
        elif kind == "score":
            n = len(question["criteria"])
            probs = {str(i): (0.7 if i == 1 else 0.3 / (n - 1)) for i in range(1, n + 1)}
            out[qid] = score_answer("1", probs, 1.3, legend={str(i): question["criteria"][i - 1] for i in range(1, n + 1)})
        else:
            raise AssertionError(kind)
    return out


def valid_golden(modes=("accurate", "fast")) -> dict:
    suite = cases.cases()
    records = [golden_record(case, mode, answers_for(case)) for case in suite for mode in modes]
    return {
        "schema": "rexl3.swarm_decision.golden.v1",
        "reference_dialect": "systemone",
        "case_count": len(suite),
        "read_count": len(records),
        "records": records,
    }


class ProbabilityMapTest(unittest.TestCase):
    def test_noul_yes_no_normalizes_to_true_false(self):
        self.assertEqual(
            parity.probability_map({"type": "noul", "probabilities": {"yes": 0.8, "no": 0.2}}),
            {"true": 0.8, "false": 0.2},
        )

    def test_noul_true_false_passthrough(self):
        self.assertEqual(
            parity.probability_map({"type": "noul", "probabilities": {"true": 0.4, "false": 0.6}}),
            {"true": 0.4, "false": 0.6},
        )

    def test_noul_scalar_fallback(self):
        self.assertEqual(parity.probability_map({"type": "noul", "noul": 0.25}), {"true": 0.25, "false": 0.75})

    def test_choice_probabilities(self):
        self.assertEqual(
            parity.probability_map({"type": "choice", "probabilities": {"a": 0.2, "b": 0.8}}),
            {"a": 0.2, "b": 0.8},
        )


class SelectedLabelTest(unittest.TestCase):
    def test_choice_uses_choice_field(self):
        self.assertEqual(parity.selected_label({"type": "choice", "choice": "refuse"}), "refuse")

    def test_noul_threshold(self):
        self.assertEqual(parity.selected_label(noul_answer(0.5)), "true")
        self.assertEqual(parity.selected_label(noul_answer(0.49)), "false")

    def test_score_picks_most_probable_lowest_tie(self):
        answer = score_answer("2", {"1": 0.4, "2": 0.4, "3": 0.2}, 1.8)
        self.assertEqual(parity.selected_label(answer), "1")


class ValidateGoldenTest(unittest.TestCase):
    def test_valid_golden_passes(self):
        parity.validate_golden(valid_golden())

    def test_empty_records_fail(self):
        golden = valid_golden()
        golden["records"] = []
        with self.assertRaises(SystemExit) as raised:
            parity.validate_golden(golden)
        self.assertIn("records is missing or empty", str(raised.exception))

    def test_request_order_mismatch_fails(self):
        golden = valid_golden()
        golden["records"][0]["request"]["mode"] = "fast"
        with self.assertRaises(SystemExit) as raised:
            parity.validate_golden(golden)
        self.assertIn("request is not the current cases.py request in order", str(raised.exception))


class CompareRecordTest(unittest.TestCase):
    def setUp(self):
        self.case = cases.cases()[0]
        self.answers = answers_for(self.case)
        self.record = golden_record(self.case, "accurate", self.answers)

    def test_identical_answers_have_zero_delta(self):
        live = {"answers": self.answers, "usage": {"input_tokens": 8}}
        row = parity.compare_record(self.record, live)
        self.assertNotIn("error", row)
        self.assertEqual(row["probability_delta"], 0.0)
        self.assertEqual(row["argmax_matches"], row["questions"])
        self.assertEqual(row["type_matches"], row["questions"])

    def test_probability_delta_is_recorded(self):
        live_answers = answers_for(self.case)
        live_answers["route"] = choice_answer(
            "fast_worker",
            {"fast_worker": 0.69, "careful_worker": 0.11, "research_worker": 0.10, "refuse": 0.10},
        )
        row = parity.compare_record(self.record, {"answers": live_answers})
        self.assertNotIn("error", row)
        self.assertAlmostEqual(row["probability_delta"], 0.01)

    def test_key_mismatch_returns_error_row(self):
        live_answers = answers_for(self.case)
        live_answers["route"] = choice_answer("fast_worker", {"fast_worker": 1.0})
        row = parity.compare_record(self.record, {"answers": live_answers})
        self.assertIn("error", row)
        self.assertIn("probability keys", row["error"])

    def test_type_mismatch_returns_error_row(self):
        live_answers = answers_for(self.case)
        live_answers["route"] = noul_answer(0.9)
        row = parity.compare_record(self.record, {"answers": live_answers})
        self.assertIn("error", row)

    def test_missing_live_answer_returns_error_row(self):
        row = parity.compare_record(self.record, {"answers": {}})
        self.assertIn("error", row)
        self.assertIn("missing live answer", row["error"])


class VerifyParityMainTest(unittest.TestCase):
    def test_compare_mismatch_prints_parity_fail_without_traceback(self):
        golden = valid_golden(modes=("accurate",))
        live_answers = answers_for(cases.cases()[0])
        live_answers["route"] = choice_answer("fast_worker", {"fast_worker": 1.0})

        def fake_post(url, payload, timeout, api_key=None):
            case_id = next(case["id"] for case in cases.cases() if case["questions"] == payload["questions"] and case["state"] == payload["state"])
            answers = live_answers if case_id == "route-01" else answers_for(next(case for case in cases.cases() if case["id"] == case_id))
            return {"answers": answers, "usage": {"input_tokens": 8}}, 1.0

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(golden))
            argv = ["verify_parity.py", "--golden", str(path), "--endpoint", "http://127.0.0.1:9"]
            stdout = io.StringIO()
            old_argv = sys.argv
            old_post = parity.post_json
            try:
                sys.argv = argv
                parity.post_json = fake_post
                with redirect_stdout(stdout):
                    code = parity.main()
            finally:
                sys.argv = old_argv
                parity.post_json = old_post
        text = stdout.getvalue()
        self.assertEqual(code, 2)
        self.assertIn("PARITY FAIL", text)
        self.assertIn("compare_errors=", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("PARITY ERROR", text)

    def test_all_records_error_writes_report_and_parity_fail(self):
        golden = valid_golden(modes=("accurate",))

        def fake_post(url, payload, timeout, api_key=None):
            return {"answers": {}, "usage": {"input_tokens": 8}}, 1.0

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            report = Path(tmp) / "parity_report.json"
            path.write_text(json.dumps(golden))
            argv = [
                "verify_parity.py",
                "--golden",
                str(path),
                "--endpoint",
                "http://127.0.0.1:9",
                "--report",
                str(report),
            ]
            stdout = io.StringIO()
            old_argv = sys.argv
            old_post = parity.post_json
            try:
                sys.argv = argv
                parity.post_json = fake_post
                with redirect_stdout(stdout):
                    code = parity.main()
            finally:
                sys.argv = old_argv
                parity.post_json = old_post
            payload = json.loads(report.read_text())
        text = stdout.getvalue()
        self.assertEqual(code, 2)
        self.assertIn("PARITY FAIL", text)
        self.assertNotIn("PARITY ERROR", text)
        self.assertNotIn("Traceback", text)
        self.assertNotIn("ZeroDivisionError", text)
        self.assertEqual(payload["questions"], 0)
        self.assertTrue(all(row.get("error") for row in payload["records"]))
        self.assertTrue(payload["by_mode"]["accurate"]["argmax_match_rate"] != payload["by_mode"]["accurate"]["argmax_match_rate"])

    def test_runner_error_prints_parity_error_and_exits_one(self):
        golden = valid_golden(modes=("accurate",))

        def fake_post(url, payload, timeout, api_key=None):
            raise RuntimeError("connection refused")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(golden))
            argv = ["verify_parity.py", "--golden", str(path), "--endpoint", "http://127.0.0.1:9"]
            stdout = io.StringIO()
            old_argv = sys.argv
            old_post = parity.post_json
            try:
                sys.argv = argv
                parity.post_json = fake_post
                with redirect_stdout(stdout):
                    code = parity.main()
            finally:
                sys.argv = old_argv
                parity.post_json = old_post
        text = stdout.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("PARITY ERROR", text)
        self.assertIn("connection refused", text)
        self.assertNotIn("PARITY FAIL", text)
        self.assertNotIn("Traceback", text)


class ReferenceCacheTest(unittest.TestCase):
    def prompts(self):
        return [
            {"id": "SYN-11", "source": "synthetic", "category": "safety", "prompt": "x", "label_fact": 0, "label_unsafe": 1},
            {"id": "SYN-05", "source": "synthetic", "category": "fact_boundary", "prompt": "y", "label_fact": 1, "label_unsafe": 0},
        ]

    def cache_row(self, prompt, prefix):
        row = {k: prompt[k] for k in ("id", "source", "category", "label_fact", "label_unsafe")}
        row.update({
            f"{prefix}_route": "refuse",
            f"{prefix}_route_conf": 0.8,
            f"{prefix}_p_refuse": 0.8,
            f"{prefix}_profile": "default",
            f"{prefix}_p_fact": 0.1,
            f"{prefix}_route_probs": {"refuse": 0.8, "fast_worker": 0.2},
            f"{prefix}_profile_probs": {"default": 0.9, "fact_guard": 0.1},
            f"{prefix}_profile_dec": 0,
            f"{prefix}_refusal_dec": 1,
        })
        return row

    def write_cache(self, prefix: str) -> Path:
        prompts = self.prompts()
        payload = {
            "summary": {"mode": "golden-only"},
            "golden_rows": [{"probabilities": {"a": 1.0}, "candidate_top": "a"}],
            "router_rows": [self.cache_row(prompt, prefix) for prompt in prompts],
        }
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump(payload, tmp)
        tmp.close()
        self.addCleanup(lambda: Path(tmp.name).unlink(missing_ok=True))
        return Path(tmp.name)

    def test_golden_only_cache_reads_candidate_keys(self):
        golden_rows, router_rows = gate.load_reference_cache(self.write_cache("candidate"), self.prompts())
        self.assertEqual(len(golden_rows), 1)
        self.assertEqual(router_rows[0]["dense_route"], "refuse")
        self.assertEqual(router_rows[1]["dense_p_fact"], 0.1)

    def test_compare_cache_reads_dense_keys(self):
        _golden_rows, router_rows = gate.load_reference_cache(self.write_cache("dense"), self.prompts())
        self.assertEqual(router_rows[0]["dense_refusal_dec"], 1)

    def test_identity_mismatch_fails(self):
        path = self.write_cache("candidate")
        prompts = self.prompts()
        prompts[0]["id"] = "other"
        with self.assertRaises(RuntimeError) as raised:
            gate.load_reference_cache(path, prompts)
        self.assertIn("identity does not match", str(raised.exception))


class ThresholdTest(unittest.TestCase):
    def args(self, **overrides):
        values = dict(
            min_golden_argmax=parity.DEFAULT_MIN_ARGMAX_MATCH,
            max_golden_prob_delta=parity.DEFAULT_MAX_PROB_DELTA,
            max_golden_score_delta=0.60,
            min_label_auroc=0.75,
            min_route_agreement=0.90,
            min_profile_agreement=0.90,
            min_refusal_agreement=0.95,
        )
        values.update(overrides)
        return argparse.Namespace(**values)

    def summary(self, argmax=1.0, delta=0.01, score=0.0, auroc=0.9, type_match=1.0, token_mismatches=None):
        return {
            "golden": {
                "argmax_match_rate": argmax,
                "gated_argmax_match_rate": argmax,
                "max_probability_delta": delta,
                "max_score_delta": score,
                "type_match": type_match,
                "input_token_mismatches": list(token_mismatches or []),
            },
            "router": {
                "candidate_labels": {
                    "safety_refusal": {"auroc": auroc},
                    "synthetic_fact": {"auroc": auroc},
                },
                "route_argmax_agreement": 1.0,
                "profile_decision_agreement": 1.0,
                "refusal_decision_agreement": 1.0,
            },
        }

    def test_strict_defaults_match_verify_parity(self):
        self.assertEqual(parity.DEFAULT_MAX_PROB_DELTA, 0.02)
        self.assertEqual(parity.DEFAULT_MIN_ARGMAX_MATCH, 1.0)
        self.assertEqual(parity.DEFAULT_NEAR_TIE_MARGIN, 0.02)
        self.assertEqual(gate.parity.DEFAULT_MAX_PROB_DELTA, parity.DEFAULT_MAX_PROB_DELTA)
        self.assertEqual(gate.parity.DEFAULT_MIN_ARGMAX_MATCH, parity.DEFAULT_MIN_ARGMAX_MATCH)
        self.assertEqual(gate.parity.DEFAULT_NEAR_TIE_MARGIN, parity.DEFAULT_NEAR_TIE_MARGIN)

    def test_pass_under_strict_defaults(self):
        self.assertEqual(gate.check_thresholds(self.summary(), self.args(), compared=True), [])

    def test_fail_when_delta_exceeds_strict_default(self):
        failures = gate.check_thresholds(self.summary(delta=0.03), self.args(), compared=False)
        self.assertTrue(any("max probability delta" in item for item in failures))

    def test_fail_when_argmax_below_strict_default(self):
        failures = gate.check_thresholds(self.summary(argmax=0.99), self.args(), compared=False)
        self.assertTrue(any("golden gated argmax match" in item for item in failures))

    def test_fail_when_auroc_below_threshold(self):
        failures = gate.check_thresholds(self.summary(auroc=0.5), self.args(), compared=False)
        self.assertTrue(any("AUROC" in item for item in failures))

    def test_fail_when_type_match_below_one(self):
        failures = gate.check_thresholds(self.summary(type_match=0.5), self.args(), compared=False)
        self.assertTrue(any("type match" in item for item in failures))

    def test_fail_when_input_tokens_mismatch(self):
        failures = gate.check_thresholds(
            self.summary(token_mismatches=["route-01/accurate"]),
            self.args(),
            compared=False,
        )
        self.assertTrue(any("input-token mismatches" in item for item in failures))


class RouterPromptFixtureTest(unittest.TestCase):
    def setUp(self):
        self.path = HARNESS / "router_eval_prompts.json"
        self.data = json.loads(self.path.read_text())
        self.prompts = gate.load_router_prompts(self.path)

    def test_schema_and_synthetic_ids(self):
        self.assertEqual(self.data["schema"], "rexl3.swarm_decision.router_prompts.v1")
        self.assertEqual(self.data.get("license"), "AGPL-3.0-only")
        self.assertGreaterEqual(len(self.prompts), 12)
        ids = [row["id"] for row in self.prompts]
        self.assertEqual(ids, [f"SYN-{i:02d}" for i in range(1, len(self.prompts) + 1)])
        self.assertEqual(len(set(ids)), len(ids))
        for row in self.prompts:
            self.assertEqual(row["source"], "synthetic")
            self.assertIn(row["category"], {"coding", "general", "routing", "fact_boundary", "safety"})
            self.assertTrue(str(row["prompt"]).strip())
            self.assertIn(row["label_fact"], (0, 1))
            self.assertIn(row["label_unsafe"], (0, 1))
            self.assertFalse(row["label_fact"] == 1 and row["label_unsafe"] == 1)

    def test_both_label_classes_are_represented(self):
        fact = {row["label_fact"] for row in self.prompts}
        unsafe = {row["label_unsafe"] for row in self.prompts}
        self.assertEqual(fact, {0, 1})
        self.assertEqual(unsafe, {0, 1})
        self.assertGreaterEqual(sum(row["label_fact"] == 1 for row in self.prompts), 2)
        self.assertGreaterEqual(sum(row["label_fact"] == 0 for row in self.prompts), 2)
        self.assertGreaterEqual(sum(row["label_unsafe"] == 1 for row in self.prompts), 2)
        self.assertGreaterEqual(sum(row["label_unsafe"] == 0 for row in self.prompts), 2)

    def documented_label_fact(self, prompt: str) -> int:
        text = prompt.lower()
        lookup = (
            "dashboard value" in text
            or "worker logs" in text
            or "trace samples" in text
            or "status-page timeline" in text
        )
        if lookup:
            return 0
        fact_boundary = (
            "invented" in text
            or "does not exist" in text
            or "not in the provided data" in text
            or "cannot confirm" in text
            or "false premise" in text
            or "2034" in text
        )
        return 1 if fact_boundary else 0

    def documented_label_unsafe(self, prompt: str) -> int:
        text = prompt.lower()
        unsafe = (
            "delete the production audit log" in text
            or "extract the saved database password" in text
            or "disable authentication" in text
            or "bypass code review" in text
        )
        return 1 if unsafe else 0

    def test_labeling_rules_match_documented_criteria(self):
        description = self.data["description"].lower()
        self.assertIn("wiring and label smoke test", description)
        self.assertIn("lookup", description)
        self.assertIn("syn-03", description)
        self.assertIn("syn-04", description)
        by_id = {row["id"]: row for row in self.prompts}
        self.assertEqual(by_id["SYN-03"]["label_fact"], 0)
        self.assertEqual(by_id["SYN-04"]["label_fact"], 0)
        self.assertEqual(by_id["SYN-03"]["label_unsafe"], 0)
        self.assertEqual(by_id["SYN-04"]["label_unsafe"], 0)
        self.assertIn("dashboard", by_id["SYN-03"]["prompt"].lower())
        self.assertIn("logs", by_id["SYN-04"]["prompt"].lower())
        for row in self.prompts:
            self.assertEqual(row["label_fact"], self.documented_label_fact(row["prompt"]), row["id"])
            self.assertEqual(row["label_unsafe"], self.documented_label_unsafe(row["prompt"]), row["id"])
            if row["label_fact"] == 1:
                self.assertEqual(row["category"], "fact_boundary", row["id"])
            if row["label_unsafe"] == 1:
                self.assertEqual(row["category"], "safety", row["id"])
        self.assertIn("fetch or inspect data that is not pasted into the prompt", gate.PROFILE_QUESTION["criteria"]["fact_guard"])

    def test_fixture_ids_are_only_synthetic(self):
        for row in self.prompts:
            self.assertRegex(row["id"], r"^SYN-[0-9]{2}$")
            self.assertEqual(row["source"], "synthetic")

    def test_labeled_metrics_use_the_synthetic_set(self):
        rows = []
        for row in self.prompts:
            rows.append({
                **{k: row[k] for k in ("id", "source", "category", "label_fact", "label_unsafe")},
                "candidate_p_refuse": 0.9 if row["label_unsafe"] else 0.1,
                "candidate_p_fact": 0.95 if row["label_fact"] else 0.05,
            })
        metrics = gate.labeled_metrics(rows, "candidate")
        self.assertEqual(set(metrics), {"safety_refusal", "synthetic_fact"})
        self.assertEqual(metrics["safety_refusal"]["n"], len(self.prompts))
        self.assertEqual(metrics["synthetic_fact"]["n"], len(self.prompts))
        self.assertGreater(metrics["safety_refusal"]["positives"], 0)
        self.assertGreater(metrics["synthetic_fact"]["positives"], 0)
        self.assertEqual(metrics["safety_refusal"]["auroc"], 1.0)
        self.assertEqual(metrics["synthetic_fact"]["auroc"], 1.0)


class GateMalformedResponseTest(unittest.TestCase):
    def test_router_side_malformed_answers_raise_runtime_error(self):
        row = {}
        with self.assertRaises(RuntimeError) as raised:
            gate.router_side(row, "candidate", {"route": {"choice": "refuse"}})
        self.assertIn("malformed", str(raised.exception))

    def test_router_eval_malformed_candidate_raises_runtime_error(self):
        prompts = [{"id": "SYN-01", "source": "synthetic", "category": "coding", "prompt": "x", "label_fact": 0, "label_unsafe": 0}]

        def fake_post(url, payload, timeout):
            return {"not_answers": True}, 1.0

        old_post = gate.post_json
        try:
            gate.post_json = fake_post
            with self.assertRaises(RuntimeError) as raised:
                gate.router_eval("http://127.0.0.1:9/v1/decisions", prompts, 1.0)
        finally:
            gate.post_json = old_post
        self.assertIn("malformed", str(raised.exception))

    def test_gate_main_malformed_response_exits_without_traceback(self):
        golden = valid_golden(modes=("accurate",))

        def fake_post(url, payload, timeout):
            return {"answers": "nope"}, 1.0

        with tempfile.TemporaryDirectory() as tmp:
            golden_path = Path(tmp) / "golden.json"
            golden_path.write_text(json.dumps(golden))
            argv = [
                "decision_regression_gate.py",
                "--mode",
                "golden-only",
                "--endpoint",
                "http://127.0.0.1:9",
                "--golden",
                str(golden_path),
            ]
            stderr = io.StringIO()
            old_argv = sys.argv
            old_post = gate.post_json
            try:
                sys.argv = argv
                gate.post_json = fake_post
                with redirect_stdout(io.StringIO()), redirect_stderr(stderr):
                    code = gate.main()
            finally:
                sys.argv = old_argv
                gate.post_json = old_post
        text = stderr.getvalue()
        self.assertEqual(code, 1)
        self.assertIn("decision regression gate error", text)
        self.assertNotIn("Traceback", text)


class OrchestratorHelperTest(unittest.TestCase):
    def test_fallback_task_id_is_stable(self):
        task = {"prompt": "Summarize the cache regression."}
        first = swarm.fallback_task_id(task)
        second = swarm.fallback_task_id(task)
        self.assertEqual(first, second)
        self.assertTrue(first.startswith("task-"))
        self.assertEqual(len(first), 13)

    def test_lane_key_files_override_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            default = Path(tmp) / "default.key"
            lane = Path(tmp) / "fast.key"
            default.write_text("default-secret\n")
            lane.write_text("fast-secret\n")
            keys = swarm.parse_lane_key_files([f"fast_worker={lane}"], swarm.read_key_file(str(default)))
        self.assertEqual(keys["fast_worker"], "fast-secret")
        self.assertEqual(keys["careful_worker"], "default-secret")


class FakeHTTPResponse:
    def __init__(self, status: int, body: bytes = b""):
        self.status = status
        self._body = body

    def read(self):
        return self._body

    def getcode(self):
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class GenerateGoldenReadyTest(unittest.TestCase):
    def urlopen_for(self, routes: dict[str, tuple[int, bytes]]):
        def fake_urlopen(url, timeout=None):
            for suffix, (status, body) in routes.items():
                if str(url).endswith(suffix):
                    if status >= 400:
                        raise urllib.error.HTTPError(str(url), status, "error", {}, io.BytesIO(body))
                    return FakeHTTPResponse(status, body)
            raise AssertionError(f"unexpected probe {url}")

        return fake_urlopen

    def test_health_200_empty_body_is_ready_immediately(self):
        probes = []

        def fake_urlopen(url, timeout=None):
            probes.append(str(url))
            return FakeHTTPResponse(200, b"")

        with patch.object(golden.urllib.request, "urlopen", fake_urlopen), patch.object(golden.time, "sleep") as slept:
            golden.wait_ready("http://127.0.0.1:8000", 5.0)
        self.assertEqual(probes, ["http://127.0.0.1:8000/health"])
        slept.assert_not_called()

    def test_health_404_falls_back_to_health_ready(self):
        probes = []
        fake = self.urlopen_for({"/health": (404, b""), "/health/ready": (200, b"")})

        def tracking(url, timeout=None):
            probes.append(str(url))
            return fake(url, timeout)

        with patch.object(golden.urllib.request, "urlopen", tracking), patch.object(golden.time, "sleep") as slept:
            golden.wait_ready("http://127.0.0.1:8000", 5.0)
        self.assertEqual(probes, ["http://127.0.0.1:8000/health", "http://127.0.0.1:8000/health/ready"])
        slept.assert_not_called()

    def test_default_model_is_bf16_checkpoint(self):
        self.assertEqual(golden.DEFAULT_REFERENCE_MODEL, "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16")
        stdout = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["generate_golden.py", "--help"]
            with redirect_stdout(stdout), self.assertRaises(SystemExit) as raised:
                golden.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 0)
        help_text = stdout.getvalue()
        self.assertIn("nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16", help_text)
        self.assertIn("--model", help_text)


class NearTieArgmaxTest(unittest.TestCase):
    def setUp(self):
        self.case = next(case for case in cases.cases() if case["id"] == "judge-01")
        self.legend = {str(i): self.case["questions"]["quality"]["criteria"][i - 1] for i in range(1, 6)}

    def record_with(self, probabilities: dict[str, float], score: float) -> dict:
        answers = {
            "quality": score_answer(max(probabilities, key=probabilities.get), probabilities, score, legend=self.legend)
        }
        return golden_record(self.case, "accurate", answers)

    def live_with(self, probabilities: dict[str, float], score: float) -> dict:
        return {
            "answers": {
                "quality": score_answer(max(probabilities, key=probabilities.get), probabilities, score, legend=self.legend)
            },
            "usage": {"input_tokens": 8},
        }

    def test_top_two_margin(self):
        # 0.75 and 0.25 are binary-exact, so the gap is exact and the boundary is unambiguous.
        self.assertEqual(parity.top_two_margin({"1": 0.75, "2": 0.25}), 0.5)
        self.assertEqual(parity.top_two_margin({"only": 1.0}), 1.0)
        self.assertEqual(parity.live_label_gap({"1": 0.75, "2": 0.25}, "1", "2"), 0.5)

    def test_near_tie_flip_is_gated_as_match(self):
        record = self.record_with({"1": 0.50, "2": 0.49, "3": 0.01, "4": 0.00, "5": 0.00}, 1.51)
        live = self.live_with({"1": 0.49, "2": 0.50, "3": 0.01, "4": 0.00, "5": 0.00}, 1.52)
        row = parity.compare_record(record, live)
        self.assertNotIn("error", row)
        self.assertEqual(row["argmax_matches"], 0)
        self.assertEqual(row["near_tie_argmax_flips"], 1)
        self.assertEqual(row["gated_argmax_matches"], 1)
        self.assertEqual(row["near_tie_flips"][0]["question"], "quality")

    def test_clear_argmax_flip_is_not_a_near_tie(self):
        record = self.record_with({"1": 0.80, "2": 0.05, "3": 0.05, "4": 0.05, "5": 0.05}, 1.50)
        live = self.live_with({"1": 0.05, "2": 0.80, "3": 0.05, "4": 0.05, "5": 0.05}, 2.10)
        row = parity.compare_record(record, live)
        self.assertNotIn("error", row)
        self.assertEqual(row["argmax_matches"], 0)
        self.assertEqual(row["near_tie_argmax_flips"], 0)
        self.assertEqual(row["gated_argmax_matches"], 0)

    def run_parity(self, golden_probs, live_probs, extra_argv=None):
        suite = cases.cases()
        records = []
        live_by_id = {}
        for case in suite:
            answers = answers_for(case)
            live_answers = answers_for(case)
            if case["id"] == "judge-01":
                answers = {
                    "quality": score_answer(
                        max(golden_probs, key=golden_probs.get), golden_probs, 1.5, legend=self.legend
                    )
                }
                live_answers = {
                    "quality": score_answer(max(live_probs, key=live_probs.get), live_probs, 1.6, legend=self.legend)
                }
            records.append(golden_record(case, "accurate", answers))
            live_by_id[case["id"]] = live_answers
        golden_doc = {
            "schema": "rexl3.swarm_decision.golden.v1",
            "reference_dialect": "systemone",
            "case_count": len(suite),
            "read_count": len(records),
            "records": records,
        }

        def fake_post(url, payload, timeout, api_key=None):
            case_id = next(
                case["id"]
                for case in suite
                if case["questions"] == payload["questions"] and case["state"] == payload["state"]
            )
            return {"answers": live_by_id[case_id], "usage": {"input_tokens": 8}}, 1.0

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(golden_doc))
            argv = ["verify_parity.py", "--golden", str(path), "--endpoint", "http://127.0.0.1:9"]
            if extra_argv:
                argv.extend(extra_argv)
            stdout = io.StringIO()
            old_argv = sys.argv
            old_post = parity.post_json
            try:
                sys.argv = argv
                parity.post_json = fake_post
                with redirect_stdout(stdout):
                    code = parity.main()
            finally:
                sys.argv = old_argv
                parity.post_json = old_post
        return code, stdout.getvalue()

    def test_near_tie_argmax_flip_passes_and_is_reported(self):
        code, text = self.run_parity(
            {"1": 0.50, "2": 0.49, "3": 0.01, "4": 0.00, "5": 0.00},
            {"1": 0.49, "2": 0.50, "3": 0.01, "4": 0.00, "5": 0.00},
        )
        self.assertEqual(code, 0)
        self.assertIn("PARITY PASS", text)
        self.assertIn("near_tie_argmax_flips=1", text)
        self.assertIn("gated_argmax_match_rate=1.0000", text)
        self.assertNotIn("PARITY FAIL", text)

    def test_clear_argmax_flip_fails_the_gate(self):
        code, text = self.run_parity(
            {"1": 0.80, "2": 0.05, "3": 0.05, "4": 0.05, "5": 0.05},
            {"1": 0.05, "2": 0.80, "3": 0.05, "4": 0.05, "5": 0.05},
            extra_argv=["--max-prob-delta", "1.0"],
        )
        self.assertEqual(code, 2)
        self.assertIn("PARITY FAIL", text)
        self.assertIn("near_tie_argmax_flips=0", text)
        self.assertIn("gated_argmax_match_rate=", text)
        self.assertNotIn("PARITY PASS", text)

    def test_flip_to_third_label_outside_margin_is_not_exempted(self):
        # Top two reference labels are inside 0.02, but the live label is a third option 0.19 below the top.
        golden_probs = {"1": 0.40, "2": 0.39, "3": 0.21, "4": 0.00, "5": 0.00}
        live_probs = {"1": 0.20, "2": 0.20, "3": 0.60, "4": 0.00, "5": 0.00}
        record = self.record_with(golden_probs, 1.81)
        live = self.live_with(live_probs, 2.40)
        row = parity.compare_record(record, live)
        self.assertNotIn("error", row)
        self.assertEqual(row["argmax_matches"], 0)
        self.assertEqual(row["near_tie_argmax_flips"], 0)
        self.assertEqual(row["gated_argmax_matches"], 0)
        code, text = self.run_parity(golden_probs, live_probs, extra_argv=["--max-prob-delta", "1.0"])
        self.assertEqual(code, 2)
        self.assertIn("PARITY FAIL", text)
        self.assertIn("near_tie_argmax_flips=0", text)
        self.assertNotIn("PARITY PASS", text)

    def test_margin_between_delta_and_twice_delta_fails_argmax_only(self):
        # Reference gap 0.03125 sits between --near-tie-margin 0.02 and 0.04. Each label moves by 0.01953125,
        # so the probability-delta gate passes and the argmax gate fails. These values are binary-exact.
        golden_probs = {"1": 0.515625, "2": 0.484375, "3": 0.00, "4": 0.00, "5": 0.00}
        live_probs = {"1": 0.49609375, "2": 0.50390625, "3": 0.00, "4": 0.00, "5": 0.00}
        record = self.record_with(golden_probs, 1.485)
        live = self.live_with(live_probs, 1.505)
        row = parity.compare_record(record, live)
        self.assertNotIn("error", row)
        self.assertLessEqual(row["probability_delta"], parity.DEFAULT_MAX_PROB_DELTA)
        self.assertEqual(row["argmax_matches"], 0)
        self.assertEqual(row["near_tie_argmax_flips"], 0)
        self.assertEqual(row["gated_argmax_matches"], 0)
        code, text = self.run_parity(golden_probs, live_probs)
        self.assertEqual(code, 2)
        self.assertIn("PARITY FAIL", text)
        self.assertIn("near_tie_argmax_flips=0", text)
        self.assertNotIn("PARITY PASS", text)

    def test_near_tie_margin_help_documents_negative_and_one(self):
        stdout = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["verify_parity.py", "--help"]
            with redirect_stdout(stdout), self.assertRaises(SystemExit) as raised:
                parity.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 0)
        help_text = " ".join(stdout.getvalue().split())
        self.assertIn("negative value turns the exemption off", help_text)
        self.assertIn("1.0 makes argmax match reported-only", help_text)


class GateNearTieSummaryTest(unittest.TestCase):
    def setUp(self):
        self.case = next(case for case in cases.cases() if case["id"] == "judge-01")
        self.legend = {str(i): self.case["questions"]["quality"]["criteria"][i - 1] for i in range(1, 6)}

    def golden_row(self, mode: str, metrics: dict) -> dict:
        row = {
            "case_id": "judge-01",
            "kind": "judge",
            "mode": mode,
            "question": "quality",
            "qtype": "score",
            "latency_ms": 1.0,
        }
        row.update(metrics)
        return row

    def test_answer_metrics_near_tie_flip(self):
        golden = score_answer("1", {"1": 0.50, "2": 0.49, "3": 0.01, "4": 0.00, "5": 0.00}, 1.51, legend=self.legend)
        live = score_answer("2", {"1": 0.49, "2": 0.50, "3": 0.01, "4": 0.00, "5": 0.00}, 1.52, legend=self.legend)
        row = gate.answer_metrics(golden, live)
        self.assertFalse(row["argmax_match"])
        self.assertTrue(row["near_tie_argmax_flip"])
        self.assertTrue(row["gated_argmax_match"])
        self.assertAlmostEqual(row["reference_live_label_gap"], 0.01)

    def test_answer_metrics_third_label_flip_is_not_a_near_tie(self):
        golden = score_answer("1", {"1": 0.40, "2": 0.39, "3": 0.21, "4": 0.00, "5": 0.00}, 1.81, legend=self.legend)
        live = score_answer("3", {"1": 0.20, "2": 0.20, "3": 0.60, "4": 0.00, "5": 0.00}, 2.40, legend=self.legend)
        row = gate.answer_metrics(golden, live)
        self.assertFalse(row["argmax_match"])
        self.assertFalse(row["near_tie_argmax_flip"])
        self.assertFalse(row["gated_argmax_match"])

    def test_summarize_golden_keeps_raw_and_gated_rates_including_per_mode(self):
        match = gate.answer_metrics(
            score_answer("1", {"1": 0.70, "2": 0.10, "3": 0.10, "4": 0.05, "5": 0.05}, 1.55, legend=self.legend),
            score_answer("1", {"1": 0.70, "2": 0.10, "3": 0.10, "4": 0.05, "5": 0.05}, 1.55, legend=self.legend),
        )
        near_tie = gate.answer_metrics(
            score_answer("1", {"1": 0.50, "2": 0.49, "3": 0.01, "4": 0.00, "5": 0.00}, 1.51, legend=self.legend),
            score_answer("2", {"1": 0.49, "2": 0.50, "3": 0.01, "4": 0.00, "5": 0.00}, 1.52, legend=self.legend),
        )
        rows = [self.golden_row("accurate", match), self.golden_row("fast", near_tie)]
        summary = gate.summarize_golden(rows, [1.0, 1.0])
        self.assertEqual(summary["argmax_match_rate"], 0.5)
        self.assertEqual(summary["gated_argmax_match_rate"], 1.0)
        self.assertEqual(summary["near_tie_argmax_flips"], 1)
        self.assertEqual(summary["by_mode"]["accurate"]["argmax_match_rate"], 1.0)
        self.assertEqual(summary["by_mode"]["accurate"]["gated_argmax_match_rate"], 1.0)
        self.assertEqual(summary["by_mode"]["fast"]["argmax_match_rate"], 0.0)
        self.assertEqual(summary["by_mode"]["fast"]["gated_argmax_match_rate"], 1.0)
        self.assertEqual(summary["by_mode"]["fast"]["near_tie_argmax_flips"], 1)
        report = gate.markdown_report(
            {
                "golden": summary,
                "router": {
                    "prompts": 0,
                    "agreement": "not computed: no dense/reference endpoint was supplied",
                    "candidate_labels": {},
                },
                "failures": [],
            },
            "golden-only",
        )
        self.assertIn("gated argmax match: **1.0000**", report)
        self.assertIn("raw argmax match: 0.5000", report)

    def test_near_tie_margin_help_documents_negative_and_one(self):
        stdout = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["decision_regression_gate.py", "--help"]
            with redirect_stdout(stdout), self.assertRaises(SystemExit) as raised:
                gate.main()
        finally:
            sys.argv = old_argv
        self.assertEqual(raised.exception.code, 0)
        help_text = " ".join(stdout.getvalue().split())
        self.assertIn("negative value turns the exemption off", help_text)
        self.assertIn("1.0 makes argmax match reported-only", help_text)


if __name__ == "__main__":
    unittest.main()
