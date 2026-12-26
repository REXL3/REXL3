# Notice: test data taken from the LiquidAI LFM3 repositories

Files in this directory are taken from, or read out of, these Hugging Face repositories. LiquidAI releases them under the LFM Open
License v1.0, which permits copying and distribution when a copy of the licence travels with the files, and does not license
commercial use by a legal entity with annual revenue of 10 million US dollars or more. A copy of the licence is
`LICENSE.lfm1.0` in this directory (the `LICENSE` of `LiquidAI/LFM3-1.7B`, SHA-256 `4d28ca14dedc0b3d0fcc2b3339f0e79931faa33874f3d24f522183a8fc70068c`).

The files keep that licence, not this repository's. No model weights are in this directory.

| File | Taken from | What was changed |
|---|---|---|
| `config.json`, `chat_template.jinja` | `LiquidAI/LFM3-1.7B` at `f72dfe953f534820b0cbbbff63b003fd2d43ced5` | Nothing |
| `config_vl.json` | `config.json` of `LiquidAI/LFM3-VL-2B` at `f0d0e1df7bbbfad5bee7ea013f07ab1e9045645e` | Renamed |
| `dflash2_config.json` | `config.json` of `LiquidAI/LFM3-1.7B-DFlash2` at `2e5428869729d8afd7824b06d88c531d06593a92` | Renamed |
| `dflash2_vl_config.json` | `config.json` of `LiquidAI/LFM3-VL-2B-DFlash2` | Renamed |
| `*_header.json` | The tensor names, types and shapes in the safetensors headers of the same repositories | Written as JSON |
