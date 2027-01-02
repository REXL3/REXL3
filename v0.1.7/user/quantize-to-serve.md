# Quantize a checkpoint

This page takes you from a Hugging Face model id, or a checkpoint already on disk, to that model answering on
`/v1/chat/completions` on one GB10. One command runs all of it. The same steps one by one follow below, for when you
want to look at a result or change something in between.

To serve a model that a release already ships, you do not need this page. Use the quick start.

The quantizer's method is not documented. This page covers what each step reads and writes, how a pack is checked
before it is served, and what is refused.

## One command

Unpack the release's quantizer archive, check the machine, and make the Python environment once:

```bash
tar xzf rexl3-quant-*.tar.gz && cd rexl3-quant-*/
./doctor.sh
sudo apt install git python3-venv
python3 -m venv ~/rexl3-quant-env
source ~/rexl3-quant-env/bin/activate
pip install -r tools/generic_capture/requirements.txt
```

Then write two plain-text files with text like the text you will serve: about 262,000 tokens (1 MB) in `sample.txt` to
tune the pack, and about 33,000 other tokens in `heldout.txt` to check it with. Set `BUNDLE` to an extracted runtime
bundle of the same release, and start:

```bash
BUNDLE=/path/to/an/extracted/runtime/bundle
bin/rexl3-quant auto --hf openbmb/MiniCPM-V-4.7-35B-A3B --work ~/my-pack \
  --calib-text sample.txt --heldout-text heldout.txt \
  --serve "$BUNDLE/bin/rexl3-serve" --launcher "$BUNDLE"
```

- It lists its 12 stages and asks before it starts. `--dry-run` only lists them, and `--yes` starts without asking.
- For a checkpoint on your disk, give `--model DIR` in place of `--hf`.
- Each stage first checks the free disk space and memory it needs. Its output is in `logs/` in the work folder.
- Repeat the same command after a stop. Finished stages are not run again, and the encode goes on with the next part. A
  stopped capture goes on too on the generic route. On the built-in route, which this model uses, it starts again.
- Without `--widths` every role gets a preset width, which the first lines name. Step 6 says how to choose your own.
- With `--launcher`, the last stage records the pack with the launcher and prints its name. Start it with
  `./launch.sh start --local NAME` in the bundle (step 10).

## Which models work today

The engine must serve the model's family and declare how a pack of that family is laid out. Step 3 tells you: it
prints the layout, or refuses the family by name before any GPU time is spent. In this release these families have a
declared layout: MiniCPM-V-4.7, MiniCPM5, Qwen4-35B-A3B, Inkling-2-Mini, LFM3 and NemoChonk. The whole way on this page
was run with MiniCPM-V-4.7 and with LFM3-1.7B.

`rexl3-serve --capabilities` lists every family the build knows, as JSON. For each family it gives `servable` (and
`reason` when not) and `capture.route`: `rust`, `generic` or `none`. `rexl3-serve --capabilities --family <family>`
prints one family.

## What a pack made this way is

It is a pack you validated on your device. The engine serves it as `local`, never as a pack a release was qualified
on, and the release's own checks do not count it. Its quality figures are the ones your validation measured.

## What you need

| Need | Detail |
| --- | --- |
| A GB10 | With the release's host software: `./launch.sh doctor` passes in any runtime bundle of the release |
| A runtime bundle | Any bundle of the release. It provides `./launch.sh` and the verified `bin/rexl3-serve`, which steps 3, 9 and 10 use |
| `rexl3-quant` | `bin/rexl3-quant` in the release's quantizer archive. The steps below call it by its name alone, so put that folder on your `PATH`. `rexl3-quant info` prints the CUDA device, the library versions it loads and the pack suffix |
| CUDA libraries | Driver 580.65.06 or newer, and the packages `cuda-cudart-13-0 libcublas-13-0 libcusolver-13-0 libcusparse-13-0 libnvjitlink-13-0`, which a GB10's own system usually has. The archive's `doctor.sh` checks both and prints the command for what is missing |
| Python | For steps 4, 5 and 9: Python 3.12 with the packages in `tools/generic_capture/requirements.txt`, in a virtual environment. Below, `PY` is that environment's `python` and `TOOLS` is the `tools/generic_capture` folder |
| Disk | An estimate, not a measured total: about three times the source checkpoint. The folders of the one run in the next section add up to 196 GiB for a 66 GiB source |

## Time and disk: three measured runs

These figures are from three runs on one model, not a promise for another model or machine. The first and the third run
gave packs of the same size, and each picks the source model's first choice for 95.7 % of its held-out tokens.

**Method.** MiniCPM-V-4.7 (35 B parameters), one GB10, one run each. 128 sample rows and 16 held-out rows of 2,048
tokens.

- **By hand**, 2026-11-27: the steps on this page, one at a time with nothing else on the GPU, with `rexl3-quant` and
  `rexl3-serve` built at commit `aaea0f7b`. Times are each step's start and end lines in the run's log.
- **Guided**, 2026-11-30: the same steps run by `rexl3-quant auto`, built at commit `a2606bfd`. Times are the guided
  command's own progress lines.
- **Guided, from the archive**, 2026-12-29: the command above from the unpacked release archive, with a new download of
  the model (868 s, not in the table).

| Step | By hand | Guided | Guided, from the archive |
| --- | --- | --- | --- |
| Capture (step 5) | 9,327 s (2 h 35 min) | 13,094 s (3 h 38 min) | 13,168 s (3 h 39 min) |
| Encode (step 7) | 6,214 s (1 h 44 min) | 6,078 s (1 h 41 min) | 6,203 s (1 h 43 min) |
| Pack check (step 8, first command) | under a minute | 48 s | 48 s |
| Pack (step 8) | 155 s | 154 s | 159 s |
| Validate, with the quality check on the CPU (step 9) | 1,466 s (24 min) | 1,410 s (24 min) | 1,491 s (25 min) |
| `local add` (step 10) | not timed | 0.7 s | 0.7 s |
| Every other step | under a minute each | 3.3 s together | 1.8 s together |
| **Total** | **about 4.8 h (17,213 s)** | **about 5.8 h (20,790 s)** | **about 5.9 h (21,071 s)** |

The by-hand total leaves out two attempts at a separate head capture that were stopped for memory; this page does not
use that step. The guided runs took about an hour longer for the capture. In the third run that hour lies in one part of
the work, about 100 s more for each of the 40 layers. The cause is not known yet.

Sizes are `du -sh` of each folder: after the by-hand run, and for validate's decoded weights after the validate stage of
the guided run.

| Folder | Size |
| --- | --- |
| Source checkpoint | 66 GiB |
| Capture | 14 GiB |
| Encoded parts | 25 GiB |
| Pack | 27 GiB |
| Validate's decoded weights (`$WORK/validate/decoded`) | 64 GiB: the quantized weights decoded back to 16-bit floating point |

Free that much before you start, and delete `$WORK/validate/decoded` once step 9 has finished.

## The same, step by step

Set these once:

```bash
SRC=/data/models/MiniCPM-V-4.7          # the source checkpoint (safetensors, config.json, tokenizer)
WORK=/data/quant/minicpm                # everything the steps write
BUNDLE=/path/to/an/extracted/runtime/bundle
SERVE=$BUNDLE/bin/rexl3-serve
mkdir -p "$WORK"
```

### 1. Get the source

```bash
hf download openbmb/MiniCPM-V-4.7-35B-A3B --local-dir "$SRC"
```

Record the revision you downloaded. Read the model's licence before you share a pack made from it. A checkpoint you
already have works the same way: point `SRC` at it.

### 2. List what would be quantized

```bash
rexl3-quant inventory --model "$SRC" --out "$WORK/inventory.json"
```

This reads only `config.json` and the safetensors headers. No weights are loaded and no GPU is used.
`inventory.json` lists:

- `units`: the linears to quantize, grouped as `linear_group`, `gated_mlp` or `routed_mlp`;
- `stored`: tensors kept as they are, each with its reason;
- `unassigned`: weights no rule placed, or in a source format the quantizer does not read yet, each with its reason.

Every two-dimensional weight is in exactly one of the three lists. Read `unassigned` first: a weight there is not
quantized.

### 3. Ask the engine for the pack layout

```bash
"$SERVE" --pack-layout --model "$SRC" > "$WORK/layout.json"
```

A family the engine does not declare is refused here, by name. Stop at this step: a pack of that family could not be
served.

### 4. Make sample and held-out rows

Both files are safetensors with `input_ids` (int64, `[rows, cols]`) and `lengths` (int64, `[rows]`), tokenized with the
source's own tokenizer. The measured run above used 128 sample rows and 16 held-out rows of 2,048 tokens.

First write the text they come from: two plain-text files you make yourself, `$WORK/sample.txt` and
`$WORK/heldout.txt`. No step and no command on this page provides them. Use text like the text you will serve: a mix
of prose, code, chat and your own documents, for example by joining files you have:

```bash
cat my-sample-docs/*.md > "$WORK/sample.txt"
cat my-heldout-docs/*.md > "$WORK/heldout.txt"
```

Keep the held-out text apart from the sample text. Each file needs at least rows × 2,048 tokens of text: about 262,000
tokens for `sample.txt` and 33,000 for `heldout.txt`. The snippet below refuses a file that is too short, by name.

```bash
"$PY" - "$SRC" "$WORK" "$WORK/sample.txt" "$WORK/heldout.txt" <<'EOF'
import sys, numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from safetensors.numpy import save_file
src, work = Path(sys.argv[1]), Path(sys.argv[2])
tok = Tokenizer.from_file(str(src / "tokenizer.json"))
def rows(text_file, n, cols=2048):
    ids = tok.encode(Path(text_file).read_text()).ids
    out = [ids[i:i + cols] for i in range(0, len(ids) - cols + 1, cols)][:n]
    assert len(out) == n, f"{text_file}: only {len(out)} rows of {cols} tokens; add text"
    return {"input_ids": np.array(out, dtype=np.int64), "lengths": np.full(n, cols, dtype=np.int64)}
save_file(rows(sys.argv[3], 128), str(work / "sample.safetensors"))
save_file(rows(sys.argv[4], 16), str(work / "heldout.safetensors"))
EOF
```

### 5. Capture

The capture runs the sample rows through the model and records what the quantizer needs from each layer. Step 1's
`capture.route` says which route a family has.

**Built-in route** (MiniCPM-V-4.7 and the Qwen3.5 family):

```bash
rexl3-quant capture --model "$SRC" --rows "$WORK/sample.safetensors" --out "$WORK/capture" \
  --layers 40 --cal-rows 128 --cal-cols 2048
```

`--layers` is the model's layer count (`num_hidden_layers` in `config.json`); `--cal-rows` and `--cal-cols` are the
rows file's shape.

**Generic route** (the model's own reference implementation, with read-only hooks):

```bash
"$PY" "$TOOLS/capture.py" --model "$SRC" --inventory "$WORK/inventory.json" \
  --rows "$WORK/sample.safetensors" --out "$WORK/capture"
```

The output is one folder per module, `m<N>/`, holding the capture data and `capture.json`. The built-in route does not
continue a stopped capture; it starts again with the first module. On the generic route:

- The run checks free memory (`--mem-floor-gib`, 10 by default) and a stop file before every row, and stops cleanly
  between batches with exit code 3. Run the same command again to continue; the result is the same.
- `--shard N:A:B` captures batches A to B of N on one machine. Join the shards with
  `rexl3-quant capture-merge --out merged/ shard-0/ shard-1/ ...`. The merge refuses, by name, shards that leave a gap,
  overlap, or disagree.
- `rexl3-quant capture-compare A B [--max-rel R]` compares two captures, linear by linear. With `--max-rel` it exits 1
  when any linear differs by more than R.

### 6. Choose the widths

```bash
rexl3-quant allocation --inventory "$WORK/inventory.json" \
  --widths ROLE=BITS,ROLE=BITS --out "$WORK/allocation.json"
```

`ROLE=BITS,ROLE=BITS` is a placeholder; the command refuses it as written. Replace it with one `ROLE=BITS` pair for
each role you want quantized, separated by commas:

- `ROLE` is a role the inventory lists. This prints them:

  ```bash
  "$PY" -c 'import json, sys
  def roles(x):
      if isinstance(x, dict):
          yield from ([x["role"]] if "role" in x else []) + [r for v in x.values() for r in roles(v)]
      elif isinstance(x, list):
          yield from (r for v in x for r in roles(v))
  print(*sorted(set(roles(json.load(open(sys.argv[1]))["units"]))))' "$WORK/inventory.json"
  ```

  A role the model does not have is refused, and the message lists the model's roles. Roles you do not name, such as
  the vision tower, are kept as they are.
- `BITS` is a width in bits per weight: a whole number from 1 to 8. `encode` also takes 1.5, 2.5 and 3.5, but `pack`
  does not write them yet and refuses them. Any other width is refused, by name.

This page gives no widths to copy. Lower widths make a smaller, faster pack and lose more quality, and step 9 measures
that loss.

### 7. Encode

```bash
rexl3-quant encode --model "$SRC" --inventory "$WORK/inventory.json" --allocation "$WORK/allocation.json" \
  --capture "$WORK/capture" --out "$WORK/parts"
```

- The encode resumes: each finished layer part is kept, so a stopped run continues where it stopped.
- A linear layer the capture has no data for is refused by name. The built-in MiniCPM-V-4.7 capture does not cover the
  output head, for example. Add `--missing-statistic identity` to encode such a layer without captured data; step 9
  measures the result.

### 8. Write the pack

```bash
rexl3-quant pack --model "$SRC" --layout "$WORK/layout.json" --parts "$WORK/parts" \
  --out "$WORK/packs" --name MiniCPM-V-4.7-mine --check-only
rexl3-quant pack --model "$SRC" --layout "$WORK/layout.json" --parts "$WORK/parts" \
  --out "$WORK/packs" --name MiniCPM-V-4.7-mine
```

- The first command checks everything and writes nothing.
- The second writes the pack to `$WORK/packs/`, named `--name` followed by the pack suffix that `rexl3-quant info`
  prints. An existing pack is never overwritten.

### 9. Validate

```bash
PACK="$WORK/packs/<the folder step 8 wrote>"
rexl3-quant validate --pack "$PACK" --serve "$SERVE" --out "$WORK/validate" \
  --model "$SRC" --inventory "$WORK/inventory.json" --rows "$WORK/heldout.safetensors" \
  --reference "$WORK/reference.safetensors" --kl-check "$TOOLS/kl_check.py" --python "$PY" --kl-device cpu
```

This step:

- measures how far the pack's next-token distributions are from the source's on the held-out rows (KL per position and
  top-1 agreement). The first run writes `reference.safetensors` from the source; later runs reuse it;
- serves the pack once on loopback and sends three short requests;
- writes the receipt `rexl3-local-validation.json` beside the pack, and `$WORK/validate/local-plan.json`: the context
  window and slots the engine fitted on this device.

On a GB10, `--kl-device cpu` keeps the source model memory-mapped instead of loading it onto the GPU. A failed smoke run
is recorded in the receipt, and the pack is then not served.

### 10. Serve it

From the runtime bundle:

```bash
cd "$BUNDLE"
./launch.sh local add "$PACK" --plan "$WORK/validate/local-plan.json"
./launch.sh start --local <the name local add printed>
```

`local add` prints the name to serve the pack as. `start` runs the host check, boots the server, sends its test
requests and prints `READY: http://127.0.0.1:<port>`. Then:

```bash
curl -s http://127.0.0.1:<port>/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "<the name local add printed>", "messages": [{"role": "user", "content": "Hello"}]}'
```

`./launch.sh local list` and `./launch.sh local remove` manage the packs you added; `status` and `stop` work as for a
release profile.

## How a pack is checked before it is served

A pack you make is not on the release's validated list, so without a receipt `rexl3-serve` refuses it:

```text
this pack is not one this release was validated on (target <fingerprint>, draft <fingerprint or none>); pass --allow-unvalidated-pack to serve it anyway
```

The receipt is `rexl3-local-validation.json` in the pack's folder, schema `rexl3.local-validation.v1`:

| Field | Value |
| --- | --- |
| `target_fingerprint`, `draft_fingerprint` | What `rexl3-serve --print-fingerprints` prints for the pack and its draft (`null` for none) |
| `family`, `capability_sha256` | `family` and `sha256` from `rexl3-serve --capabilities --model <pack-dir>` at validation time |
| `smoke.passed` | Whether the smoke run passed |
| `engine`, `quality` | A record of the run. The engine does not read them |

At every start, `rexl3-serve` checks the pack:

1. A pack on the release's validated list is served under its name.
2. Otherwise, the receipt covers it when the fingerprints, the family and this engine's capability hash for that family
   are the receipt's, and the smoke run passed. The pack then serves, and `pack_validated` in `/v1/models` and
   `/metrics` reads `local (receipt sha256:<hash>)`.
3. Otherwise the start is refused, with every difference named:

   ```text
   the local validation receipt <path> does not cover this pack: <differences>
   ```

   Each difference is one of: `the receipt validated target <a>, this pack is <b>`; `the receipt validated draft <a>,
   this boot serves draft <b>`; `the receipt is for family <a>, this pack is family <b>`; `the receipt was made against
   capability <a> of family <f>, this engine exports <b> (what the family accepts changed since the validation:
   validate the pack again)`; `the receipt records a smoke run that did not pass`.

With `--allow-unvalidated-pack`, a pack that is not covered is served and reported as unvalidated:
`this pack is not one this release was validated on; it is served only because --allow-unvalidated-pack was given`.

## After an engine update

The receipt records the engine's capability hash for the family. An update that changes what the family accepts makes
`local add` say to validate the pack again, and the engine refuses the old receipt at boot. Run step 9 with the new
`rexl3-serve`, then step 10 again. An update that leaves the family alone keeps the receipt valid.

## Without the launcher

`tools/local_profile.py` writes a pack record and, when the receipt covers the pack, a runtime profile, then prints the
command that serves it:

```bash
rexl3-serve --capabilities --model "$PACK" > caps.json
python3 tools/local_profile.py generate --pack "$PACK" --capabilities caps.json --plan "$WORK/validate/local-plan.json" [--name NAME]
python3 tools/local_profile.py command --record <root>/<name>/pack.json --bin "$SERVE"
```

`generate` writes `pack.json` under `${XDG_DATA_HOME:-$HOME/.local/share}/rexl3/packs/<name>/` (or `--out ROOT`), and
`profile.json` beside it only when the family is servable and the receipt covers the pack. Otherwise it prints why, for
example:

```text
<name>: pack recorded, no profile: not validated yet: no rexl3-local-validation.json beside the pack
```

A local profile serves one node, on `127.0.0.1` unless the printed command says otherwise.
