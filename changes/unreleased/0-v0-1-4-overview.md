## Highlights

- v0.1.4 runs every runtime on one engine build: engine 0.1.4, engine commit `5dc1d10c`, release binary `rexl3-serve` sha256 `bdb996b3…` (two-node profiles also `rexl3-cluster` `ea7502f7…`). Every runtime version in this release was sealed on that build.
- Two new models: **Qwen4-35B-A3B** (one GB10, 262,144 tokens, 16 slots, MTP or DFlash2 drafting) and **Inkling-2-Mini** (one GB10, 262,144 tokens). **Qwen3.8-Flash-Next** moves to a new 3.67 bpw pack with DFlash2 drafting as its default choice.
- **Security for servers on a network.** An API key (`--api-key-file`, or `api_key_file` in a launcher site file), a refusal to bind a network address without one, a `Host` check on loopback servers, a body-read timeout, a per-start group key at the two-node rendezvous, and private state directories. Two-node sites must add a key before they upgrade (Breaking changes).
- **Requests:** structured output (`response_format` `json_object` and `json_schema`), exact sampling penalties and `logit_bias`, per-mode sampling defaults from each model card, the `developer` role, and an image cache that encodes a repeated image once.
- **The launcher** reports every `doctor` check, prints timed progress lines, says why a start failed and what to do next, and hashes a cached model once instead of twice.
