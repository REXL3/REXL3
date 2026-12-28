# DeepSeek-V4.1-Flash-1214-DEFUSED — 1.55 bpw (single)

Runtime `dsv41-flash-1214-defused-sage-1.55` (profile `dsv41-1214-defused-single-262k`) serves `vcruz305/DSV4.1-Flash-1214-DEFUSED-SAGE-REXL3-1.55bpw` at revision `b821e5adfb46fbc26477c213deae54d89f50c221` with `262,144` context, Q4 MLA KV cache, native DSpark speculation (`--spec auto`), text, SSE, reasoning, tools, prefix cache, and constrained JSON (`json_object` / `json_schema`).

SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

## Vision

Vision is off in this profile (`--no-vision`, not qualified); image inputs are refused cleanly with HTTP 4xx. Audio and video inputs are unsupported.

## Memory headroom

Measured on one GB10 at 262K Q4 KV (`--no-vision`): boot 20 to 23 s, MemAvailable at ready 2.51 to 3.24 GiB and 2.10 GiB at its lowest, over prompts of up to 261,824 tokens, one request at a time. Run nothing else that needs memory on the node; shares the canonical form fingerprint of the 1.55bpw pack with defused weight shards.

## Disk space for the prefix cache

Saved conversations are kept in a file of up to 32 GiB under `~/.cache/rexl3` (`$XDG_CACHE_HOME` if set), not in memory. The file has no name and is gone when the server stops, so conversations do not survive a restart. The node needs more than 20 GiB free on that filesystem: with less the server refuses to start and names the switch, and while it runs it drops the oldest conversations before it goes below 20 GiB. Have 52 GiB free for the full size. To keep conversations in memory instead, set `REXL3_DSV41_PREFIX_DISK_GIB=0`.

## KV cache formats

DeepSeek-V4.1 supports `q4` (default and qualified) and `fp16` KV caches; passing `--kv-dtype int8` is refused at boot.
