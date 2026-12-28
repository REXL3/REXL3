# Serving a pack you made on this device

A pack you quantized and validated on this machine is a **local pack**. Any runtime bundle of this release can serve
it with its own verified engine. It is reported as `local`, never as a pack this release was qualified on, and it gets
none of the release's qualification evidence: its quality figures are the ones your validation measured.

## What a local pack needs

- The pack folder, with `config.json` and the validation receipt `rexl3-local-validation.json` beside it.
- The plan file the validation wrote (`local-plan.json`): the context window and slots the engine fitted on this
  device during the validation boot.

Both come from the validation stage of the quantizer (`rexl3-quant validate`). The launcher never writes a receipt: a
pack without one, or with a receipt that records a failed smoke run, is recorded and marked, and is not served.

## Commands

```bash
./launch.sh local add /path/to/My-Model-SAGE-REXL3 --plan /path/to/validate/local-plan.json
./launch.sh local list
./launch.sh start --local my-model-sage-rexl3
```

- `local add PACK_DIR --plan FILE [--name NAME] [--draft DIR]` asks this bundle's engine what it can serve of the pack
  (`rexl3-serve --capabilities`), checks the receipt against it, and writes the pack record and its generated profile
  under `$XDG_DATA_HOME/rexl3/packs/NAME/` (default `~/.local/share/rexl3/packs/`). It prints the name to serve it
  as. Exit 0: ready to serve. Exit 3: recorded, not servable, and the line says why (the family is not served by this
  engine yet, the pack has no receipt, or the receipt was made for another engine: validate the pack again).
- `local list [--json]` shows every recorded pack, its fit and whether it can be served.
- `local remove NAME` forgets a pack: its record, profile and launcher state. The pack folder is never touched.
- `start --local NAME` serves it exactly as a bundle profile is served: the host check, the GPU lock, progress lines,
  the readiness wait and the profile's test requests, in the foreground. `status`, `stop`, `logs`, `verify`,
  `print-command` and `diagnostics` take `--local NAME` too.

A site file may set `http_port` and `api_key_file` for a local pack (`--site FILE`); it always binds to 127.0.0.1.

## What is checked at start

- this bundle's files and its engine binary, as for every start;
- the record and the generated profile (an edited record or profile is refused: run `local add` again);
- the receipt beside the pack is still the one the record was made with;
- the engine, at boot, checks the pack's fingerprint, family and capability against the receipt and refuses a pack the
  receipt does not cover, naming every difference;
- the server must report `local (receipt sha256:...)` with the receipt the record names.

After an engine update that changes what a family accepts, the engine refuses the old receipt and says so: validate the
pack again, then run `local add` again.
