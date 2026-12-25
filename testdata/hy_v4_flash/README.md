# Hy4 flash fixtures

From the Hugging Face repository `tencent/Hy4-flash` at revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959` and
`tencent/Hy4.1-flash` at revision `0db369642c550cab91645d0c4a6bc1739da2ac0c`, both published under the
Tencent Hy License, Version 1.0 (Tencent's own licence, not the Apache License). A copy of that licence is in `LICENSE.tencent-hy-1.0.txt`
here, as its section 4 requires of a redistribution. `NOTICE.md` here states for each file where it comes from and what was changed, and
`THIRD_PARTY_NOTICES.md` lists the directory under "Model-derived test data".

- `config.json`, `generation_config.json`, `chat_template.jinja`: the `tencent/Hy4-flash` files, unchanged.
- `config_hy41.json`: the unchanged `config.json` of `tencent/Hy4.1-flash`, renamed.
- `source_tensors.tsv`: not a file of the repository. It is a compact manifest of the name, dtype and shape of each of the checkpoint's
  1,964 tensors, derived from the upstream safetensors header index of its 148 shards (no weight was read).
- `LICENSE.tencent-hy-1.0.txt`: the repository's `LICENSE` file, unchanged.

No weights are here. The config is the bf16 checkpoint's, so it carries no `quantization_config`: the tests that probe a pack add
the EXL3 block themselves.
