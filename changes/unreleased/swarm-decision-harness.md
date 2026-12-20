## New features and improvements

- Added `tools/swarm_decision/`, a standard-library Python harness for Nemotron 3.5 Decision 8B on REXL3's
  `POST /v1/decisions`: 25 fixed routing, output-judging and guardrail cases, a golden generator that records the
  reference server's answers, a parity check that replays them against REXL3 and reports probability delta, argmax
  match and p50/p95 latency, a decision regression gate with a 16-row synthetic router prompt fixture written for
  REXL3, and a small decision-routed swarm orchestrator. This is the tools half of the native Nemotron 3.5 Decision
  8B engine change (PR #240), split out so engine source and tools stay in separate pull requests.
