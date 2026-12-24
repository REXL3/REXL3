# DeepSeek-V4.1-Flash-1214 — 1.55 bpw (single)

Runtime `dsv41-flash-1214-sage-1.55` (profile `dsv41-1214-single-262k`) serves `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-1.55bpw` at revision `943a30c66b391db14b70bf01efdeffde23d45a90` with `262,144` context, Q4 MLA KV cache, native DSpark speculation (`--spec auto`), text, SSE, reasoning, tools, prefix cache, and constrained JSON (`json_object` / `json_schema`).

SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

## Vision

Vision is off in this profile (`--no-vision`, not qualified); image inputs are refused cleanly with HTTP 4xx. Audio and video inputs are unsupported.

## Memory headroom

Measured on one GB10 at 262K Q4 KV (`--no-vision`): boot 32.4s, MemAvailable at ready 3.73 GiB; full-window multi-needle headroom is <1 GiB on a stock 121 GiB GB10.

## KV cache formats

DeepSeek-V4.1 supports `q4` (default and qualified) and `fp16` KV caches; passing `--kv-dtype int8` is refused at boot.
