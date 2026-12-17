## Provenance

`tools/release_evidence.py` now accepts optional `tiered-canary` release-validation provenance: a
strict 64-hex `choice_closure_sha256` on a qualification receipt, `topology_carried_from` on a
carried harness gate (`capability`, `doctor`, `lifecycle` only, never the receipt's own profile),
and optional `validation_policy` / `release_canary` / `canary_covered` records proving a non-canary
T1 choice was covered by a real, all-PASS archetype canary receipt on the same engine build. Every
field is optional and fail-closed: approvals and trees sealed for v0.1.0 to v0.1.4 (with no
provenance) verify identically, and any forged, cross-build, or contradictory provenance is refused.
