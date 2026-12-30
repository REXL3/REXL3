# Memory planning

On a GB10 the GPU and the operating system share one pool of memory, and running out of it can hang the whole machine.
So `rexl3-serve` plans all of its memory once, at boot, from what the machine reports as available, and refuses to
start when the plan does not fit. Nothing is allocated on hope. This page explains the plan, the boot log lines that
record it, and how to read a refused boot.

## The plan

After the weights are loaded, the server takes the memory it may use as the smaller of what CUDA reports free and the
kernel's `MemAvailable` (from `/proc/meminfo`). From that it subtracts, once each:

1. the model family's engine reserve: activation scratch, per-row records of a speculative window, workspaces;
2. the reserve for the vision tower, when images are served;
3. a **floor** kept free for the operating system and the driver;
4. the prefix cache, when `--prefix-cache-mib` gives it a size of its own.

The per-slot state (the recurrent state of linear-attention layers, drafter state) comes out next. What is left becomes
pages of the paged KV cache. Admission is given exactly these numbers, so a request it admits can always get its pages.

The family supplies the per-token and per-slot costs through its memory model. A cost of zero where a family needs a
value is refused at startup.

## The memory floor

The floor is 8 GiB unless the environment variable `REXL3_MEMORY_FLOOR_GIB` names another value (a number of GiB, at
least 0.25; fractions allowed). A value that does not parse, or one under 0.25, stops the server: a typo must not
become "no floor". A profile can set the variable; the shipped profiles that do:

| Profile | `REXL3_MEMORY_FLOOR_GIB` |
| --- | --- |
| `glm53-flash-single` | 4 |
| `glm53-flash-tp2-1m` | 4 |
| `glm53-flash-2.48-dflash-single` | 0.5 |
| `redsnow-single` | 4 |
| `redsnow-tp2-512k` | 2 |
| `ling31-single-262k` | 1.5 |

Every other shipped profile keeps the 8 GiB default. The values come from each runtime's `profile.json`; a profile's
floor is part of its sealed configuration.

## The flags that shape the plan

| Flag | Default | Effect |
| --- | --- | --- |
| `--max-model-len N` | 262,144 | The longest request (prompt plus output) the server accepts |
| `--slots N` | 8 | Requests processed at the same time. Each slot costs its per-slot state. Without the flag, a family that cannot hold the default boots with the most slots that fit and says so (`event=slots_shrunk`). With the flag, a count that does not fit is refused |
| `--kv-tokens N` | one full context | Tokens of KV cache planned across all slots: honored up to `--slots` full contexts (`--slots x --max-model-len`), and past them with `--prefix-cache pool`, whose cache is the pages the slots leave idle. Without it Flash-Next, Qwen4-MoE, MiniCPM-V-4.7 and Nemotron Omni refuse more at boot by name (`ServeOptions::requested_kv_tokens`); GLM, Ling and the generic planner use the value as given. DeepSeek-V4.1, Inkling-2, LFM3 and NemoChonk plan one full context per slot and refuse the flag (`ModelFamily::kv_tokens_adjustable`) |
| `--kv-headroom-tokens N` | 0 | Extra KV tokens on top of `--kv-tokens`, so other requests still find pages while one holds a whole context |
| `--prefix-cache on\|off\|pool` | on | `off` turns the prefix cache off. `on` requires it: the family may not drop it for lack of memory. `pool` keeps the cache in the KV pool's idle pages (Flash-Next, Qwen4-MoE, dense Qwen3.8, Nemotron Omni and MiniCPM-V-4.7 at any slot count; GLM for one slot only) |
| `--prefix-cache-mib N` | none | Gives the prefix cache N MiB of its own, taken before the KV pool is sized. `0` turns it off. Without the flag the cache takes what the KV plan leaves spare: at most half of it and at most 8 GiB, never any of the KV pool's share |

Each shipped profile pins its own values; do not change them. The models reference page lists them per profile.

## Reading the boot log

The plan is written to the server log as `key=value` lines. `./launch.sh logs --no-follow` shows them.

**`event=memory_view`**: what the plan was sized from.

```text
rexl3 event=memory_view cuda_free_gib=<g> mem_free_gib=<g> mem_available_gib=<g> cached_gib=<g> planned_from=<source> plan_free_gib=<g> floor_gib=<g>
```

`planned_from` names the figure used: `mem_available` on a GB10, `mem_available_exact` when the family plans to the
byte, `cuda_free_min_mem_available` on a discrete GPU. If `/proc/meminfo` has no `MemAvailable`, the line is a warning
with `planned_from=cuda_free`.

**`event=memory_floor`**: printed when `REXL3_MEMORY_FLOOR_GIB` sets the floor.

```text
rexl3 event=memory_floor source=REXL3_MEMORY_FLOOR_GIB floor_gib=<g>
```

**`event=kv_plan`**: the KV pool.

```text
rexl3 event=kv_plan free_gib=<g> kv_pages=<n> kv_tokens=<n> slots=<n>
```

**`event=prefix_cache_plan`**: the prefix cache.

```text
rexl3 event=prefix_cache_plan entries=<n> pages=<n> gib=<g> spare_gib=<g> reach_tokens=<n> window=<n>
rexl3 event=prefix_cache_plan entries=0 reason="<why>" spare_gib=<g>
```

`entries` is the number of saved prompt states the cache can hold; `reach_tokens` is the longest prompt it can serve
from the cache. When the reach is under the window, a warning follows (`event=prefix_cache_reach`): a longer prompt is
never served from the cache. `entries=0` means the cache is off, with the reason (`off`, or no spare memory for two
entries).

**`event=slots_shrunk`**: the family booted with fewer slots than the default.

```text
rexl3 event=slots_shrunk requested=<n> granted=<n>
```

Some families write their own plan lines in place of, or beside, these: `event=flash_next_kv_plan` and
`event=flash_next_prefix_plan` (Qwen3.8-Flash-Next), `event=minicpm_plan` and `event=minicpm_prefix_plan`
(MiniCPM-V-4.7), `event=dsv41_prefix_snapshots` (DeepSeek-V4.1). A rank of a two-node group writes
`event=memory_view_exact` (the same reading, in MiB) and its own plan line.

## A refused boot

When the plan does not fit, the server stops before it serves and says why. Under the launcher, `start` reports
`CHILD_EXITED_BEFORE_READY` with the server's last `error:` lines. The planner's messages:

| Message (values as placeholders) | What to do |
| --- | --- |
| `not enough memory: <g> GiB allocatable after the floor, <g> GiB needed for slot state and at least one page` | Free memory on the machine (stop other workloads), then start again. Do not lower a sealed profile's floor |
| `--prefix-cache-mib <n> MiB cannot hold two entries of <n> MiB each (a snapshot slot and 8 pages); give it at least <n> MiB, or 0 to turn the cache off` | A custom configuration gave the cache too little; use the value named |
| `--prefix-cache-mib <n> MiB is under the least that is a cache (...); give it at least <n> MiB, or 0 to turn the cache off` | As above |
| `--prefix-cache pool keeps the cache in the KV pool's idle pages and is built for one sequence slot, not <n>: ...` (GLM) | Use one slot, or a cache with pages of its own |
| `at least one sequence slot is needed` | `--slots` must be 1 or more |

The Ling-3.1 family plans its window by boot-to-fit (next section): its refusal is
`the Ling memory plan cannot hold this configuration on this box: ...`, which names each prefill chunk it tried and the
pool it could hold, and, when the requested window is above the family's minimum, ends with `No smaller window down to
the 131072-token minimum fits either, so the boot is refused`.

A refused boot exits with status 101 (`docs/REQUEST_CONTRACT.md`): restart with backoff. A GB10 gets its memory back
over a minute or two after a large job ends, so a restart a little later can succeed.

The usual cause on a shared machine is memory held by something else: another model server, a notebook, a large
build, or the page cache of a big copy that the kernel has not released. `memory_view` shows `mem_available_gib` at
the moment of the plan; compare it with a boot that worked.

## Boot-to-fit: a smaller window instead of a refusal (Ling-3.1)

The Ling-3.1 family (`ling31-single-262k`) plans from `MemAvailable` to the byte, and its pack leaves only a few GiB on
one GB10: an idle node is within about 1 GiB of what the full 262,144-token window needs. When the full window does not
fit, the boot does not refuse. It boots at the widest window that does, instead:

- **The full window whenever it fits.** The plan at the requested `--max-model-len` is tried first; a boot that fits is
  exactly the boot it always was.
- **Otherwise the widest window that fits,** on a 1,024-token grid, planned exactly as a boot asked for that window
  would be: the KV pool, the reserves sized by the pool, the prefill chunk and the prefix cache (its reach and entries)
  all follow the smaller window. The output of a request inside the window is the same as at the full window.
- **A minimum of 131,072 tokens,** half of the shipped window. When not even that fits, the boot is refused as before
  (exit 101). A `--max-model-len` at or below 131,072 is never reduced.
- **A warning names it.** The boot log has one line at level `warn`:

  ```text
  rexl3 level=warn event=boot_window_fit requested_tokens=262144 granted_tokens=<n> minimum_tokens=131072 free_gib=<g> floor_gib=1.5 reason="the requested window does not fit in the memory free at start-up: the KV pool holds <n> tokens, below the 262144-token window: ..." note="requests are limited to <n> tokens (/v1/models max_model_len); free host memory and restart for the full window"
  ```

- **The server serves the granted window.** `/v1/models` reports it as `max_model_len` with the configured window as
  `configured_max_model_len`; the metrics `rexl3_max_model_len` and `rexl3_configured_max_model_len` say the same; a
  longer request is refused at once with HTTP 400 `context_length_exceeded` (next section). The boot facts
  `max_model_len_requested` and `max_model_len_granted` record both.

To get the full window back, free host memory and restart the server. Boot-to-fit is this family's planner
(`plan_boot_to_fit` in `crates/model/src/families/bailing_moe_v3/engine.rs`) built on the shared `plan::fit_window`;
the other families plan as before. There is no switch to turn it off: a `--max-model-len` at or below the minimum is
never reduced.

The runtime launcher (`./launch.sh start`) accepts a reduced boot that the server reported: it reads the three numbers of
the `boot_window_fit` line from its own server log and becomes ready when `/v1/models` states the same window
(`configured_max_model_len` is the profile's window, `max_model_len` the granted one) at or above the server's minimum.
It warns with `BOOT_WINDOW_REDUCED`, naming the window requested, the window granted and the minimum, and records them as
`boot_window_fit` in its record, `status` and `diagnostics`. A smaller window without the report, or a larger window,
still fails readiness (`READINESS_TIMEOUT`).

## At request time

Admission never starts a request it cannot finish. One request may hold at most the smaller of the window and the KV
pool. When the pool is smaller than the configured window, `/v1/models` shows the smaller figure as `max_model_len`
and the configured window as `configured_max_model_len`, and a longer request is refused with HTTP 400
`context_length_exceeded`, whose message names both numbers. A request that fits waits in the queue until a slot and
its pages are free.
