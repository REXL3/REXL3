# DeepSeek-V4.1-Flash-1214 2.84bpw (TP2) — 2.84 bpw (cluster)

Runtime `dsv41-flash-1214-sage-2.84` (profile `dsv41-1214-2.84-tp2-1m`) serves `vcruz305/DSV4.1-Flash-1214-SAGE-REXL3-2.84bpw` at revision `a75f74da3903ce55c50e5c3a22592492a5dc86b2` with `1,048,576` context, Q4 MLA KV cache, native DSpark speculation (`--spec auto`), text, SSE, reasoning, tools, prefix cache, and constrained JSON (`json_object` / `json_schema`).

SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

## Vision

Vision is off in this profile (`--no-vision`, not qualified); image inputs are refused cleanly with HTTP 4xx. Audio and video inputs are unsupported.

## Memory headroom

Measured on a two-node GB10 group (TP=2 over RoCE) at 1,048,576 context with Q4 KV (`--no-vision`): boot 21.2 s, planned 108.596 GiB on the first rank (`kv_gib=1.226`, `prefix_cache_gib=0.062`), MemAvailable 3.73 / 3.57 GiB at its lowest, over a 1,048,247-token prompt, cold and again from the cache, one request at a time.

## Disk space for the prefix cache

Saved conversations are kept in a file of up to 32 GiB on each node under `~/.cache/rexl3` (`$XDG_CACHE_HOME` if set), not in memory. The file has no name and is gone when the server stops, so conversations do not survive a restart. Each node needs more than 20 GiB free on that filesystem: with less the server refuses to start and names the switch, and while it runs it drops the oldest conversations before it goes below 20 GiB. Have 52 GiB free for the full size. To keep conversations in memory instead, set `REXL3_DSV41_PREFIX_DISK_GIB=0` for every rank.

## KV cache formats

DeepSeek-V4.1 supports `q4` (default and qualified) and `fp16` KV caches; passing `--kv-dtype int8` is refused at boot.
