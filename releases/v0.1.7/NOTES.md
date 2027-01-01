# REXL3 v0.1.7 release notes

<!-- Template for tools/assemble_release_notes.py (docs/RELEASING.md). The placeholders are filled
     from changes/unreleased/<slug>.md fragments and releases/v<X.Y.Z>/manifest.json; a fragment uses
     only the headings it needs. Supported models, Assets and Provenance are generated from the
     manifest, and Leaving from updates/leaving.json; it is left out when no profile leaves. -->

## Highlights

- **21 models on one new engine.** MiniCPM5-15B-A2.5B, two NemoChonk models and two LFM3 models are new since v0.1.6. Every model runs on
  the same server file, so a whole version takes about 0.5 GB.
- **Images on two more models.** Qwen4-35B-A3B and CYBER-FROST-3.8 read images now.
- **Tools and JSON.** `tool_choice` `required` and named functions are served, strict tools get arguments that fit their schema, and every
  value in a JSON reply is the model's own.
- **The quantizer is a download.** `rexl3-quant` turns a model from Hugging Face into an EXL3 pack that REXL3 serves on the same GB10.
- **One command updates everything:** `bash rexl3-update.sh install latest`.
- **Before you update:** Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL think by default now. Raise a small `max_tokens`, or turn thinking off.

## Supported models

| Model | Architecture | Pack | Context | Speculative decoding | Prefix cache | Vision | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| deepseek-v4.1/deepseek-v4.1-flash-1017 | DeepseekV41ForCausalLM | EXL3 1.55 bpw; the choices named -fp8-prompts read prompts in FP8 | 262,144 (single-node) | MTP (auto) | on | off (see Known issues of the model) | test results in `updates/main.json` |
| deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 | DeepseekV41ForCausalLM | EXL3 1.55 bpw; the choices named -fp8-prompts read prompts in FP8 | 1,048,576 (two-node) | MTP (auto) | on | off (see Known issues of the model) | test results in `updates/main.json` |
| deepseek-v4.1/deepseek-v4.1-flash-1214 | DeepseekV41ForCausalLM | EXL3 1.55 bpw; the choices named -fp8-prompts read prompts in FP8 | 262,144 (single-node) | MTP (auto) | on | off (see Known issues of the model) | test results in `updates/main.json` |
| deepseek-v4.1/deepseek-v4.1-flash-1214-defused | DeepseekV41ForCausalLM | EXL3 1.55 bpw; the choices named -fp8-prompts read prompts in FP8 | 262,144 (single-node) | MTP (auto) | on (disk-backed) | off (see Known issues of the model) | test results in `updates/main.json` |
| deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 | DeepseekV41ForCausalLM | EXL3 2.84 bpw; the choices named -fp8-prompts read prompts in FP8 | 1,048,576 (two-node) | MTP (auto) | on (disk-backed) | off (see Known issues of the model) | test results in `updates/main.json` |
| glm-5.3/glm-5.3-flash | Glm5NextForConditionalGeneration | EXL3 2.25 bpw; opt-in glm53-flash-2.48-dflash-single: EXL3 2.48 bpw + DFlash2 draft | 262,144 (single-node) | MTP (auto); DFlash2 draft in glm53-flash-2.48-dflash-single | on | on (image) | test results in `updates/main.json` |
| glm-5.3/glm-5.3-flash-tp2 | Glm5NextForConditionalGeneration | EXL3 2.25 bpw | 1,048,576 (two-node) | MTP (auto) | on | on (image) | test results in `updates/main.json` |
| glm-5.3/red-snow-5.3-flash-tp2 | Glm5NextForConditionalGeneration | EXL3 4.91 bpw | 524,288 (two-node) | MTP (auto) | on | on (image) | test results in `updates/main.json` |
| inkling-2/inkling-2-mini | Inkling2LoopForConditionalGeneration | EXL3 4.23 bpw (+ DFlash2 4.00 bpw draft, inkling2-mini-sm86-dflash-single-64k) | 262,144 (single-node); 65,536 in the two choices for a 24 GiB card | in-pack draft (auto); DFlash2 draft in inkling2-mini-sm86-dflash-single-64k | on | on (image) | test results in `updates/main.json` |
| lfm3/lfm3-1.7b | Lfm3ForCausalLM | EXL3 8.00 bpw + DFlash2 draft | 262,144 (single-node) | DFlash2 draft (auto) | on | off (text-only model) | test results in `updates/main.json` |
| lfm3/lfm3-vl-2b | Lfm3VlForConditionalGeneration | EXL3 8.00 bpw + DFlash2 draft | 128,000 (single-node) | DFlash2 draft (auto) | on | on (image) | test results in `updates/main.json` |
| ling-3.1/ling-3.1-flash-1019 | BailingMoeV3ForCausalLM | EXL3 1.51 bpw | 262,144 (single-node) | MTP (mtp) | on (disk-backed) | off (text-only model) | test results in `updates/main.json` |
| minicpm-v-4.7/minicpm-v-4.7-35b-a3b | MiniCPMV4_7ForConditionalGeneration | EXL3 6.08 bpw + DSpark 6.00 bpw | 262,144 (single-node) | DSpark draft (auto) | on | on (image) | test results in `updates/main.json` |
| minicpm5/minicpm5-15b-a2.5b | MiniCPM5MoEForCausalLM | EXL3 8.00 bpw + DSpark 8.00 bpw | 262,144 (single-node) | DSpark draft (auto) | on | off (text-only model) | test results in `updates/main.json` |
| nemochonk/nemochonk-flash-422b-a24b | NemoChonkForCausalLM | EXL3 2.72 bpw | 262,144; 1,048,576 in nemochonk-flash-tp2-1m (two-node) | MTP (auto) | on | on (image); off in nemochonk-flash-tp2-1m | test results in `updates/main.json` |
| nemochonk/nemochonk-nano-95b-a7b | NemoChonkForCausalLM | EXL3 5.06 bpw | 262,144 (single-node) | MTP (auto) | on | on (image) | test results in `updates/main.json` |
| nemotron-3.5/nemotron-3.5-super-vl | NemotronH_Omni_Reasoning_V3 | EXL3 3.85 bpw | 1,048,576 (single-node) | MTP (auto) | on | on (image) | test results in `updates/main.json` |
| qwen3.8/cyber-frost-3.8 | Qwen4ExpForConditionalGeneration | EXL3 3.35 bpw (+ DFlash2 4.00 bpw draft, opt-in profile) | 262,144 (single-node) | MTP (mtp); DFlash2 draft in cyberfrost-3.8-dflash-single-262k | on | on (image) | test results in `updates/main.json` |
| qwen3.8/qwen3.8-27b | Qwen3_5ForConditionalGeneration | EXL3 4.00 bpw + DFlash2 4.00 bpw | 262,144 (single-node) | DFlash2 draft (auto) | on | on (image) | test results in `updates/main.json` |
| qwen3.8/qwen3.8-flash-next | Qwen4ExpForConditionalGeneration | EXL3 3.67 bpw (+ DFlash2 4.00 bpw draft, default) | 262,144 (single-node) | DFlash2 draft (auto, default); MTP in qwen38-flash-next-single-262k-mtp | on | off (see Known issues of the model) | test results in `updates/main.json` |
| qwen4/qwen4-35b-a3b | Qwen4MoeForConditionalGeneration | EXL3 5.89 bpw (+ DFlash2 4.00 bpw draft, qwen4-35b-a3b-single-262k) | 262,144 (single-node) | MTP (mtp, default); DFlash2 draft in qwen4-35b-a3b-single-262k | on | on (image) | test results in `updates/main.json` |

## New features and improvements

- The `community-cpu` check now runs a maintainer's pull request with the tests that pull request brings. It ran the older tests of `main` against the new code, so an engine update could not compile there and the check was red for reasons that said nothing about the change. Every other pull request still runs with the tests, fixtures and settings of `main` (#271).

- Added four models. NemoChonk-Nano-95B-A7B-Preview runs on one GB10 with 262,144 tokens and 8 requests at once.
  NemoChonk-Flash-422B-A24B-Preview runs on two GB10s with 262,144 tokens, or with 1,048,576 tokens and text only.
  LFM3-1.7B (262,144 tokens) and LFM3-VL-2B (128,000 tokens) run on one GB10 at more than 400 tokens a second for one
  request. Nano, Flash at 262,144 tokens and LFM3-VL-2B read images. Their licences limit commercial use: read them
  before you use a model for work (#269).
- Every model of v0.1.6 now runs on one engine build; 13 of the 16 were on the engine of v0.1.5 (#269).
- Qwen3.8-27B, Qwen3.8-Flash-Next, CYBER-FROST-3.8 and MiniCPM-V-4.7 keep the prompt cache in idle KV memory, and two
  requests that fill the window fit at once. Qwen3.8-27B remembers 87 conversations instead of 48, and MiniCPM-V-4.7 up to 125
  short ones, fewer than before. The server holds about 17 GiB less with MiniCPM-V-4.7, 12 GiB less with Qwen3.8-Flash-Next's
  default choice and 8 GiB less with Qwen3.8-27B. It holds more with CYBER-FROST-3.8 (1.3 and 2.1 GiB) and with
  Qwen3.8-Flash-Next's MTP choice (4.2 GiB) (#269).
- MiniCPM-V-4.7 keeps its speed in long conversations: 59 to 125 tokens a second at 141,000 tokens on one GB10, where it had
  25 to 29. Its draft model now reads the last 2,048 tokens instead of the whole conversation (#269).
- DeepSeek-V4.1 decodes a little faster and no longer does two pieces of needless work for every token. Contributed by @vcruz305 (#269).
- The launcher accepts the one copy of the server that `rexl3-update.sh` keeps for all models of a version, and a
  two-node site file no longer needs `binary_dir` when both nodes have the same version (#269).

- **A profile leaves with notice.** It is announced, stays for at least one release and 30 days, and then is in no new build. Its last
  release stays installable. `CONTRIBUTING.md` section 11.7 has the rule, `updates/leaving.json` the list; it is empty today.
- `rexl3-update.sh check` and `install` name a profile that is leaving and what to use instead. When a switch would lose one that ran on
  this machine, `install` asks first; `--yes` answers where nobody can type.

- A release is now a copy of the tested build on `main`, with the same models, server and settings. It also brings `rexl3-update.sh`
  and the quantizer. The cutting tool refuses a release that differs from the tested build in any file (#302).

- One command now updates REXL3: `rexl3-update.sh check` shows what is new, `install latest` or `install v<X.Y.Z>` stays
  on releases, and `install main` brings tested fixes and new models before the next release. It holds every model, never
  stops a running server, goes back to any installed version, and downloads weights only when a pack changes. The README
  section "Stay up to date" has the steps (#260).

- Added MiniCPM5-15B-A2.5B on one GB10: 262,144 tokens, 4 requests at once, thinking, tools and JSON, 108 tokens a second for one
  request. Contributed by @jwaynelowry (#252, #296).
- Qwen4-35B-A3B and CYBER-FROST-3.8 read images: up to 4 in a request, each up to 4,096 tokens (#296).
- `tool_choice` `required` and a named function are served, and a tool marked `"strict": true` gets only arguments that fit its schema.
  Inkling-2-Mini refuses both by name. `parallel_tool_calls` is accepted (#296).
- A chat request with a `json_schema` tells the model its schema in one line at the end of the prompt. NemoChonk and Inkling-2-Mini may
  think before a JSON answer; allow for the reasoning in `max_tokens` (#296).
- Every DeepSeek-V4.1 entry has a second choice that reads prompts in FP8, named like the default with `-fp8-prompts` at the end. It
  reads a prompt 13 to 19 % faster (#296).
- GLM-5.3-Flash goes on from the prompt cache when ten conversations take turns: the first token of a later turn comes after 1.2 to 1.4
  seconds instead of 15 to 20 (#296).
- Four agents with 115,000 tokens each run at once on Qwen4-35B-A3B. On later turns the first token comes after 3.3 seconds instead of 7
  to 8. When such prompts arrive at the same moment, the first reply starts later than before (#296).
- Replies with new text are written 20 to 24 % faster on Qwen3.8-Flash-Next and CYBER-FROST-3.8 (#296).
- LFM3-1.7B answers four requests at once at 769 tokens a second instead of 308. Contributed by @marco-jeffrey (#254, #296).
- LFM3-1.7B keeps up to 18 prompts in the cache instead of two, LFM3-VL-2B up to 16 (#296).
- Ling-3.1-Flash writes faster in long conversations: 26.6 tokens a second instead of 23.5 at 118,000 tokens (#296).
- The launcher checks a model many times faster: GLM-5.3-Flash in 11 seconds instead of 148. A machine that is ready is checked once,
  which saves 4.6 seconds in front of every start (#296).
- `"log_requests": true` in a site file writes one line to the server's log for each finished request, never its text (#296).
- `rexl3-quant encode --cold shrink` encodes experts that saw few calibration rows. Contributed by @jwaynelowry (#261, #296).

## Bug fixes

- The daily pack check accepts the version of `CYBER-FROST-3.8` that replaced the one the sealed v1, v2 and v3 trees pin. The old version no longer exists on Hugging Face; the new one holds the same 27 files (#270).

- `./launch.sh start` works for two-node models. The launcher refused two settings that the server gives itself, waited
  until its time limit and then stopped a server that was up and answering (#269).
- CYBER-FROST-3.8 can be downloaded again. Hugging Face no longer serves the revision it named; the new one has the same
  files (#269).
- Prompts that are read at the same time all stay in the prompt cache. All but the first to finish could be lost, and the
  next turn of those conversations started from the beginning (#269).
- A request with a very large `max_tokens` no longer empties the prompt cache (#269).
- After a prompt-cache hit, Qwen3.8-Flash-Next, CYBER-FROST-3.8 and Qwen4-35B-A3B draft as well as after a new prompt.
  Replies were right before, only slower. Reported by @Blackwellboy (#177, #269).
- DeepSeek-V4.1 packs with a BF16 output head answer correctly; every reply was noise. The released packs were not affected.
  Reported by @Blackwellboy (#227, #269).
- Two prompts of a million tokens sent together no longer end with a 504. The time limits left at their defaults are now
  14,400 seconds for every window above 524,288 tokens (#269).
- A start right after another large GPU program has ended no longer fails with `CUDA error 2` although memory is free: the
  server asks the driver again for up to 2.55 seconds (#269).
- A reply that runs out of time always ends with that reason (#269).
- `/v1/models` says what GLM-5.3-Flash and RED-SNOW-5.3-Flash really do with thinking: GLM always thinks, and RED-SNOW does not
  read `reasoning_effort` (#269).

- **The known issues of 17 models no longer say "not qualified yet" about a tested model.** Each `KNOWN_ISSUES.md` now
  says which tests the model passed and names the record that lists them. The server, settings, defaults and packs are
  the same as before (#303).

- Every value in a JSON reply is the model's own. Where the format allowed none of the model's 64 most likely tokens, the server took
  another one, so a reply could be valid JSON with a wrong value (#289, #296).
- Two-node DeepSeek-V4.1 serves sampling penalties, `logit_bias` and `uncapped_top_k` again. In v0.1.6 such a request could fail or stop
  the pair (#296).
- A failed link between two nodes no longer lets wrong text out: every model asks the link before it uses a step's result (#296).
- The chat prompts of RED-SNOW-5.3-Flash and DeepSeek-V4.1 are the ones their own code builds. RED-SNOW's lacked a token after
  earlier replies, and DeepSeek's spelled tool definitions differently (#296).
- A tool call without the outer `<tool_call>` tag is read as a call. Reported by @justincasey (#216, #296).
- Text sent to Ling-3.1-Flash as a list of parts reaches the model; a tool's result sent that way was left out (#296).
- Control words typed in a message to Nemotron-3.5-Super-VL stay text (#296).
- `prompt_logprobs` no longer fills the memory on LFM3 and two-node DeepSeek-V4.1 (#296).
- A server start asks the driver again when it refuses memory for a moment, for every request of memory (#296).
- `setup` names a model revision that Hugging Face no longer has, and says why a second node could not be reached over SSH.
  The first was reported by @Blackwellboy (#128, #296).

## Breaking changes and upgrade notes

- Qwen3.8-Flash-Next and Nemotron-3.5-Super-VL think by default, as their chat templates do. Raise a small `max_tokens`, or send
  `chat_template_kwargs: {"enable_thinking": false}` (#296).
- Qwen4-35B-A3B and DeepSeek-V4.1 read prompts exactly by default. Until now they rounded them to FP8, which changed some answers.
  Qwen4 reads prompts 6 to 7 % slower than with the rounding (#296).
- A timeout while a request is prepared or received has the code `request_timeout`, no longer a number (#296).

## Known issues

- `setup` refuses a model folder that holds the whole Hugging Face repository of a DeepSeek-V4.1 1214 pack or of RED-SNOW-5.3-Flash
  (`UNLISTED_MODEL_DIRECTORY`): these have extra folders, `encoding/` and `inference/`, or `ASSETS/`. Remove those folders from your
  copy. Models that the launcher downloads itself are not affected (#296).

## Assets and checksums

- `rexl3-cluster-0.1.7-ca66b438-linux-aarch64-sm121` sha256 `e3522c090cbb537eaead44260c687d9503f553cde4452ad2959baf2e14ed28b8`
- `rexl3-install.sh` sha256 `55fde47fd84df53fc7822f5061fbe590cecf1d02b6cf0c73fa45115e0b9b536a`
- `rexl3-quant-0.1.7-ca66b438-linux-aarch64-sm121.tar.gz` sha256 `7835717c63bc302898ba9f012e0f01015c1788e1ceacec8bf45f19807c5cc4e2`
- `rexl3-quant-0.1.7-ca66b438-linux-aarch64-sm121.tar.gz.sha256` sha256 `2506bbdb71b8b4d7a8ec46a1e2a1c3af3d8d45c7ef6120d355f65dd92985a032`
- `rexl3-serve-0.1.7-ca66b438-linux-aarch64-sm121` sha256 `d2c8410d45470bb91a2d65c85c0c6ace1e46ce2ef33356286882f448a986d224`
- `rexl3-update.sh` sha256 `544be75d686e293c7cb647c899949dde4c7156ac594e22eab385daf1e066e5d3`
- `rexl3-engine-source-0.1.7-ca66b438.tar.gz` sha256 `e31abab9545d4298af0ba6b1e5bf56074c513473e2eb1476915ccb6067ac3533` (16302407 bytes): engine corresponding source, the source of every program in this release
- `rexl3-runtimes-v0.1.7.tar.gz` sha256 `056be3ee89d3e4df5f8d158ba4c5d14d69a45c354009ec429234e1ed1bc1c905` (5264492 bytes): every model's approval and runtime bundle; a bundle holds the launcher as source
- deepseek-v4.1/deepseek-v4.1-flash-1017 v5: approval sha256 `5e0b1033195cbe9b1253f51a5488c15e94ecab0fd9e47a13ae02d6ebc43ddc3c`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- deepseek-v4.1/deepseek-v4.1-flash-1017-tp2 v5: approval sha256 `61496f2cbc0e2825055035476d170040355619b9c4572c65eabdc6a000be3be2`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- deepseek-v4.1/deepseek-v4.1-flash-1214 v2: approval sha256 `ef806458c9dd8c72de6d41b9c5c20aad1039596bd02b2d70754215fda7524422`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- deepseek-v4.1/deepseek-v4.1-flash-1214-defused v2: approval sha256 `e1b1376c2807c25d4231a3308debbc702be5a77dee4811cab5ffa7cfe9cc439a`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- deepseek-v4.1/deepseek-v4.1-flash-1214-tp2 v3: approval sha256 `8423c5f0f7a36f4a949880907d087d3ba3b79987774608adb251badcce6cae90`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- glm-5.3/glm-5.3-flash v6: approval sha256 `507109a0f324fcefc13532c3fb6bdbfedd52ca4249cfe80de2699b2d720914ff`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- glm-5.3/glm-5.3-flash-tp2 v5: approval sha256 `48a49a3de594347b961d9e168e1b4769121d21e8d361a2fd08f22706e30a8b2c`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- glm-5.3/red-snow-5.3-flash-tp2 v5: approval sha256 `f8e0b96bc196b073c4acd28840a9bd35fbf91f94690303ebd166df0b158db551`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- inkling-2/inkling-2-mini v3: approval sha256 `53ed24267b794eebc8b84150a2ec3ead38c2101234cb0fed609d0ded1bf3ddac`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- lfm3/lfm3-1.7b v2: approval sha256 `ab3bf49057255782478d17c5a70871f6d4af1acf22e7489eea17db88a194e8ee`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- lfm3/lfm3-vl-2b v2: approval sha256 `12785f67ded6bb45400a312453b27396775ca0c031545096328a5f9054997e1c`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- ling-3.1/ling-3.1-flash-1019 v5: approval sha256 `79f81ddc760b2f38db6fc3b241d8f72cfec07b7ba631eee40de933e0439c0880`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- minicpm-v-4.7/minicpm-v-4.7-35b-a3b v6: approval sha256 `eaab6d36e7f0542e3806bb1aabae3bb7e56eed4a31561ed407290c54a8148dae`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- minicpm5/minicpm5-15b-a2.5b v1: approval sha256 `2331703a04fba3f5efc97bcf341f16fb5b9ff4dc3cde4bf056efe3bf545b3d23`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- nemochonk/nemochonk-flash-422b-a24b v2: approval sha256 `c62b7f8ea581d2f38fef52b69cb843b2411824e6b344fd1c96cfa3ca66f104c7`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- nemochonk/nemochonk-nano-95b-a7b v2: approval sha256 `5b50aa1e76806756c5096f89215cac9ea0cf06e2f92f32a42b7070d6e2a443ae`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- nemotron-3.5/nemotron-3.5-super-vl v6: approval sha256 `3017ea83154ebecffbe376fa82708a15bab105c898c64e22ce3908548d2a8679`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- qwen3.8/cyber-frost-3.8 v5: approval sha256 `bed6205b45a7cef13a29891afec8758534fb662139cfc2b849cead6b879fce0b`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- qwen3.8/qwen3.8-27b v9: approval sha256 `dc332b195641b2ffdd19ccacbeb632d0002ed8493a6055efb6063d9b1d1e095a`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- qwen3.8/qwen3.8-flash-next v8: approval sha256 `2d13447696e394ae2fc8f9f45a09e55d7d175510270f80ea3f7c6b140d0ff2dc`, inside `rexl3-runtimes-v0.1.7.tar.gz`
- qwen4/qwen4-35b-a3b v3: approval sha256 `892c7092b53fb81fec792c07d8875dfc1bc6b4707644630fab31e829e51cb1bf`, inside `rexl3-runtimes-v0.1.7.tar.gz`

## Provenance

- Every model runs on one engine, built from dev commit `ca66b43810b269cbaa6f74b26b219a67b32a3207` tree `41b8ab4906af9ffa3403486ef306b3ac4fba8bc4`.
- This release is a copy of the tested build on `main`. `updates/main.json` at this tag holds its gate receipts and the digests of its quality reports; its SHA-256 is `6bf6cf844c8f3ce77d7dff8e94eab512349d55c6d92b57e39787d90571a590ca`.
