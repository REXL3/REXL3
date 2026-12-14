# Notice: test data derived from tencent/Hy4-flash

The three data files in this directory are derived from the model repository
[`tencent/Hy4-flash`](https://huggingface.co/tencent/Hy4-flash) and its 8-bit sibling
`tencent/Hy4-flash-FP8`. Both are released by Tencent under the **Tencent Hy License,
Version 1.0** (<https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE>). A verbatim copy of
that licence is `LICENSE.tencent-hy-1.0.txt` in this directory (SHA-256
`52755a6786f2f4b83b48cd7246aa9e34f7aac98563e4e60808ab02390799fdbd`, the `LICENSE` file of
`tencent/Hy4-flash` at the revision below).

These files are not under REXL3's AGPL-3.0-only licence. They stay under the Tencent Hy License,
Version 1.0, including its additional commercial terms (Section 10). No model weights are in this
repository.

| File | Taken from | What was changed |
|---|---|---|
| `config_excerpt.json` | `config.json` of `tencent/Hy4-flash` at revision `d88c9dfd96ba4f2e6b92adba0b8e8f1c8696f959` | An excerpt: only the keys the quantizer's shape rules read are kept, re-serialized with sorted keys. Values are unchanged. |
| `source_inventory.tsv` | The safetensors headers of the 148 weight shards of `tencent/Hy4-flash` at the same revision | A derived list: tensor names, dtypes and shapes only, with per-layer names folded into one `{L}` pattern and a layer range. No tensor data. |
| `authors_kept_modules.tsv` | `config.json` of `tencent/Hy4-flash-FP8` at revision `003107fa248f5892064ab1c43af0a7003dd68c9b`, `text_config.quantization_config.modules_to_not_convert` | A derived list: the module names with the leading `language_model.model.` dropped and per-layer names folded into one `{L}` pattern and a layer range. |

Each data file also states its source and revision in its own header where the format allows a
comment. The files were changed by the REXL3 contributors on 2026-11-18 as described above.
