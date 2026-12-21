# CYBER-FROST 3.8 SAGE REXL3 3.35 bpw: frozen configuration, not qualification

One profile, `cyberfrost-3.8-single-262k`: one GB10, a 262,144-token context,
2 slots, MTP speculative decoding, prefix cache on with a 12,288 MiB budget,
and vision declared off in the gate recipe because the tower is not built.
Text, SSE, reasoning, tools, constrained JSON (`response_format` `json_object`
and `json_schema`) and prefix caching are advertised. Images, audio and video
are refused.

The entry is final as configuration. `qualification.state` remains `unverified`;
configuration freeze is not a throughput, long-context or quality claim. Gate
results belong to the exact engine binary and release evidence, not this file.

## Pack identity

- Repository: `vcruz305/CYBER-FROST-3.8-SAGE-REXL3-3.35bpw`
- Revision: `33be4227ff69c85cbb94f940abe7f22ad3b504e1`
- Architecture: `Qwen4ExpForConditionalGeneration` (`qwen4_exp`)
- Fingerprint: `sha256:656af44a88db8434ab2ca36798097cde1416931da7ed7d3c73485937395ee450`
- Payload: nine indexed weight shards, the MTP mixer sidecar, the 6-bit n-gram
  table, tokenizer/configuration files and the published model documents/assets.
- License: Qwen Community License 1.0, supplied as the pack's `LICENSE`.

The fingerprint is registered as `CF335` / `CF335_FP` in
`crates/model/src/fingerprint.rs`, with all nine shard SHA-256/CRC-32 pins.
Every published LFS file was matched to the GB10 copy by direct-I/O SHA-256
before registration. The runtime boots without `--allow-unvalidated-pack`.
Unlike the older CYBER-FROST export, this published revision already contains
`mtp_hyper_connection_mixer_patch.safetensors`; no overlay is needed.

SAGE is our own mixed-precision quantization method for EXL3. The method is not published.

## Serving and memory contract

The effective launch is:

```
rexl3-serve --model PACK --slots 2 --max-model-len 262144 --spec mtp \
  --default-thinking template --default-reasoning-effort low \
  --prefix-cache on --prefix-cache-mib 12288 --queue-timeout 1500 \
  --served-model-name CYBER-FROST-3.8-SAGE-REXL3-3.35bpw --no-vision
```

with `REXL3_NGRAM_WARM=0`. The served name is the same in the fingerprint entry,
source cluster document, profile smoke request and gate recipe.

The pack template enables thinking. The profile follows it with
`--default-thinking template --default-reasoning-effort low`: an A/B of the
12-turn lookup loop found that the thinking-off line called `lookup(step=12)`
again after the 12th result (unchanged with cache or speculation disabled),
whereas template thinking with low effort returned all twelve tokens with
`finish_reason=stop`. This is a serving-contract requirement, not a quality or
oracle claim.

The n-gram table is 36.36 GiB. Cold operation leaves its mmap pages reclaimable
instead of warming the whole table while full-window KV and prefix-cache storage
are reserved. The family default for grouped-MoE prefill and the unconditional
compensated-fp16 HCG prefill contract are used; no prefill environment switch is
added. The boot log must name `prefill_contract=hcg-compensated-fp16`.

`CacheBudget::fit_pages_first` gives the 12,288 MiB pin, at two live slots,
24 snapshot slots and 1,428 pages of 256 tokens: **365,568 tokens of planned
reach**, above the 262,144-token window. This is planner arithmetic to be
confirmed by the boot's `flash_next_prefix_plan` and a real full-window replay.
It is not a claim that two full-window entries coexist.

## Shared KV pool and queueing

Flash-Next uses one KV pool capped at 262,144 tokens, shared by both slots. One
request may use the whole window. Two concurrent requests must fit their prompt
and output reservations within that pool; a second full-window request waits in
strict FIFO order. The flags do not provide 262,144 tokens per slot.

`--queue-timeout 1500` replaces the 300 s default, which can expire behind one
cold full-window prefill. It covers three full-window requests ahead and stays
below the 1,800 s request timeout so queue expiry retains its clean 503 and
`rexl3_queue_timeouts_total` behavior.

## Experimental multi-GPU tensor parallelism

CYBER-FROST uses the same Flash-Next family TP implementation and may boot with
`--tp-ranks 2` through `8` and `--spec auto --draft`. No CYBER-FROST TP profile,
recipe or receipt exists; this is experimental and is not part of the serving contract above.
The fixed-topology canonical reduction was verified on a synthetic 16-expert model over loopback to
keep chunked == whole prefill bit-exact (hidden states and logits) across TP=2..=8, including
uneven expert ownership at TP=3, 5, 6 and 7. Three post-prefill decode-window steps were verified
to give identical argmax token IDs; decode logits are not compared. Sequence-parallel prefill
applies only at TP=2, 4 and 8 in that gate (chunks that are multiples of 64 x ranks); TP=3, 5, 6 and
7 take the replicated prefill path. TP output is deterministic for a fixed rank count and is not
promised to equal single-node output. See
`runtimes/qwen3.8/qwen3.8-flash-next/KNOWN_ISSUES.md` and the
`crates/model/tests/flash_next_tp.rs` GPU gate.

## Vision

The pack ships vision tensors, but this engine does not build the Flash-Next
vision tower (`unbuilt_vision()`). The profile runs `--no-vision`, and the
recipes (`scripts/gates/recipes/cyberfrost-3.8-sage-rexl3-3.35.json` and its
DFlash2 twin) declare vision off with that reason (`declared_off.vision`).
Images are refused, and the gate's vision stage checks that refusal. Vision
comes back on when the tower is built and the gate's vision stage passes.

## Validation boundaries

The full supported context is 262,144 tokens. No reduced-context result is a
substitute. A valid hardware receipt must cover boot without a pack-validation
override, drafted generation, prefix-cache replay, cached-versus-cold exactness,
chunked-versus-whole exactness, the baseline gate and its speed floors. Any
unrun or failed item remains unresolved rather than being inferred from another
pack or engine build.
