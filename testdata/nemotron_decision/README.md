# Nemotron 3.5 Decision 8B fixtures

Metadata of `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` at revision
`c6b695cf42f0130b159163e580d1af765c9fd804`. No weights: every file here is configuration or a tensor index. The first
three files are unchanged; the header is unchanged but for its end (below).

- `config.json`: the checkpoint's model config, with the 238-entry `quantization_config.quantized_layers` map
  (139 NVFP4 and 99 FP8 projections).
- `decision.json`: the decision sidecar (labels, temperatures, limits, readout and state-end token ids, default layout).
- `decision_template.jinja`: the decision prompt template.
- `model.safetensors.header.json`: the JSON header of `model.safetensors` (bytes `8 .. 8 + N` of the file, where `N` is
  the little-endian `u64` in its first 8 bytes): the name, dtype, shape and byte range of each of its 924 tensors. It is
  what the loader's layout check reads; no tensor data follows it here. The six padding spaces that end the header in
  the file are replaced by one newline, so the JSON is the same and the file ends as a text file does.

The tests of `crates/model/src/families/nemotron_decision/` read these files, so the parsers, the prompt frames and
the weight-layout check are pinned against the published checkpoint and not against a hand-written copy.

The checkpoint is published under the OpenMDW License Agreement, version 1.1. A verbatim copy of that licence is
`LICENSE.OpenMDW-1.1.txt` in this directory (SHA-256
`2ab44b68365473c112f5092211a38f231cb23e50de68b75a13369adbd76a74df`, the `LICENSE` file of
`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` at the revision above). These files are not under REXL3's
AGPL-3.0-only licence.
