## New features and improvements

- Added `tools/swarm_decision/`, a standard-library Python harness for Nemotron 3.5 Decision 8B on REXL3's
  `POST /v1/decisions`: 25 fixed routing, output-judging and guardrail cases, a golden generator that records the
  reference server's answers, a parity check that replays them against REXL3 and reports probability delta, argmax
  match and p50/p95 latency (near-tie argmax flips whose live selected label sits within 0.02 of the reference
  top label are reported separately and do not fail the gate), a decision regression gate with a 16-row
  AGPL-3.0-only synthetic router prompt fixture written for REXL3, and a small decision-routed swarm
  orchestrator. The 16-row fixture is a wiring and
  label smoke test, not evidence of router quality; with 16 rows the `0.90` and `0.95` agreement defaults allow
  one flip and zero flips. This is the tools half of the Nemotron 3.5 Decision series tracked in #239. The engine
  work it calls is #243 (part (a), shared decision-read) plus the upcoming part (b) `nemotron_decision` family
  and `/v1/decisions` endpoint pull request. Engine source and tools stay in separate pull requests.
