# The quantizer

`rexl3-quant` is REXL3's EXL3 quantizer. It turns a model checkpoint into an EXL3 pack that `rexl3-serve` loads. This
page describes what it reads, what it writes, its stages, how a pack is checked before it is served, and what hardware it
needs. How it quantizes is not documented.

## What it reads and writes

| | |
| --- | --- |
| Reads | A model checkpoint in Hugging Face form: `config.json`, the safetensors weight shards and their index, the tokenizer files. Some checkpoints ship their routed experts already in a 4-bit or 8-bit floating-point form; the quantizer reads those too |
| Writes | An EXL3 pack: safetensors shards of quantized weights, the tensors kept as they were, the model's own config and tokenizer files, and the pack's fingerprint |
| Never changes | The input checkpoint |

## Stages

| Stage | What it does | Output |
| --- | --- | --- |
| Inventory | Reads `config.json` and the safetensors headers only, and lists every linear to quantize, grouped by the input it reads, every tensor kept as it is (with the reason), and every weight no rule placed (with the reason). Nothing is dropped silently | `inventory.json` |
| Capture | Runs the model's own reference implementation over a set of sample prompts, one decoder layer at a time, and records statistics of each linear's input | A capture folder, one directory per module |
| Quantize | Encodes each linear at its chosen bit width from the weights and the capture | Quantized tensors |
| Check | Measures how far the quantized model's next-token distributions are from the original's on held-out prompts, per prompt and per layer kind, with top-1 agreement | `kl.json` |
| Pack | Writes the pack and its fingerprint | The pack folder |

Commands on main:

```sh
rexl3-quant info                                       # the device and library versions
rexl3-quant inventory --model DIR [--out inventory.json]
python3 tools/generic_capture/capture.py --model DIR --inventory inventory.json --rows rows.safetensors --out capture/
rexl3-quant capture-merge --out DIR SHARD...           # join captures made on several machines
rexl3-quant capture-compare A B                        # how far two captures are apart, per linear
python3 tools/generic_capture/kl_check.py --model DIR --inventory inventory.json --rows dev-rows.safetensors \
    --replace decoded.safetensors --reference ref.safetensors --out kl.json
```

`rexl3-quant auto` runs every stage in order, from the source checkpoint to a pack that the launcher can start. Each stage
is one of the commands above or one of these, started with its argument list, and leaves a record in the work folder. A
stage whose record matches its inputs is not run again.

```sh
rexl3-serve --pack-layout --model DIR                  # what a pack of this family contains, or a refusal by name
rexl3-quant allocation --inventory inventory.json --widths ROLE=BITS,... --out allocation.json
rexl3-quant encode --model DIR --inventory inventory.json --allocation allocation.json --capture capture/ --out parts/
rexl3-quant pack --model DIR --layout layout.json --parts parts/ --out packs/ --name NAME
rexl3-quant validate --pack PACK --serve rexl3-serve --out validate/ ...   # quality, one start, the receipt
```

[Quantize a checkpoint](../user/quantize-to-serve.md) goes through all of them.

## Several machines

The capture can be split across machines in two ways, and either gives the same bits as one run:

- **By prompts:** each machine captures a range of the batches (`--shard N:A:B`), and `rexl3-quant capture-merge` joins
  the shards.
- **By layers:** each machine captures a range of layers; the hidden states leaving one range are handed to the machine
  that captures the next.

A capture checks free memory and a stop file before every row. It stops cleanly between batches and resumes from the same
batch with the same bits.

## How a pack is checked before it is served

`rexl3-serve` serves a pack it can identify:

1. **Release-qualified packs** are on the release's validated list by fingerprint.
2. **Packs validated on your own machine.** A receipt beside the pack, `rexl3-local-validation.json` (schema
   `rexl3.local-validation.v1`), names the pack's fingerprint, its drafter (or none), its model family, that family's
   capability hash from `rexl3-serve --capabilities`, and a smoke run that passed. The server checks all five. A pack the
   receipt covers serves, and `/v1/models` and `/metrics` report it as `local (receipt sha256:<hash>)`, never as a
   release-qualified pack. A receipt that does not cover it is refused, with every difference named.
3. **Any other pack** is refused unless the server is started with `--allow-unvalidated-pack`, and is then reported as
   unvalidated.

`rexl3-serve --print-fingerprints` prints a pack's fingerprint and its validation verdict. `--verify-pack` also checks the
pack's files against their checksums before serving.

For a pack made on your machine, `tools/local_profile.py generate` records the pack and, when its family is servable and
its local receipt covers it, writes a runtime profile in the `local` state. The profile's command line is generated from
the family's capabilities, never written by hand. `tools/local_profile.py command` prints it.

A family the engine does not serve yet can still be inventoried, captured, quantized and checked against its reference.
`rexl3-serve --capabilities` reports such a family as not servable yet, and the quantizer marks its packs instead of
refusing to build them. The capability format records the intent that it serve without being quantized again once the engine supports the family
(`crates/model/src/capabilities.rs`); that is a design intent, not a tested path.

## Hardware

- An NVIDIA GPU with CUDA. The quantizer is built for the GB10 by default, and its kernels are rebuilt for another
  architecture when `GB_CUDA_ARCH` is set. `rexl3-quant info` prints the device and library versions it found.
- The capture runs one decoder layer at a time, so only one layer's weights must be resident; the rest can stay on disk.
  The reference implementation runs in Python with the packages in `tools/generic_capture/requirements.txt`.
- Disk for the checkpoint, the capture and the pack.

How long a model takes and how much memory each stage peaks at are not stated here: they depend on the model, and no
general measurement is published.
