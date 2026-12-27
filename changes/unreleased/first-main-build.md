## New features and improvements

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

## Bug fixes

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
