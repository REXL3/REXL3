# Licence

Three licence layers apply when you run REXL3. This page says which licence covers what and where its text is. It is
a map, not legal advice: the licence texts named here are what govern.

| Layer | What it covers | Licence | Where the text is |
| --- | --- | --- | --- |
| The engine | REXL3's own work: the engine and its crates, the runtime launcher and its scripts, the serve profiles, the tools and the documentation | AGPL-3.0-only | `LICENSE` and `NOTICE` |
| Third-party code | Code ported or re-expressed from other projects, and the Rust crates the binaries link | Each project's own licence | `THIRD_PARTY_NOTICES.md`, `sbom/DEPENDENCY_NOTICES.md` |
| Model packs | The weights a profile downloads, and anything derived from them | Each pack's own licence | The pack's `LICENSE` and model card on Hugging Face |

## The engine: AGPL-3.0-only

REXL3 is licensed under the GNU Affero General Public License, version 3 only (SPDX `AGPL-3.0-only`). The full text
is `LICENSE`; `NOTICE` states the copyright and the scope. The Rust workspace declares the same licence in
`Cargo.toml` (`license = "AGPL-3.0-only"`), and every crate inherits it.

Every published release, from `v0.1.0` on, carries this licence. Contributions are accepted under it.

The AGPL asks that users who interact with a modified version over a network can get its corresponding source. For the
unmodified release, the source is published with the binaries: each release holds the engine's corresponding source
(`rexl3-engine-source-<X.Y.Z>-<8hex>.tar.gz`) and each model's runtime wrapper source
(`<runtime-id>-v<N>-source.tar.gz`), with their digests recorded in the sealed approval. See the releases page.

## Third-party code: under its notices

Some engine code is ported or re-expressed from other projects. That code keeps its own licence, and its copyright
notice and licence text are reproduced verbatim in `THIRD_PARTY_NOTICES.md`:

| Source | Licence | Used for |
| --- | --- | --- |
| TensorFold (at a pinned MIT-licensed commit) | MIT | Sampling, the EXL3 format and kernels, attention, MoE experts and other CUDA kernels |
| ExLlamaV3 | MIT | The EXL3 format, its decode design and the MoE router arithmetic |
| z-lab/dflash | MIT | The DFlash2 draft candidate selector |
| PyTorch | BSD-3-Clause | Image resize and video token pruning, re-expressed in Rust |
| Unicode 9.0 data | Unicode permission notice | Case folding of decision option names, bundled under `third_party/unicode9` |

`THIRD_PARTY_NOTICES.md` lists, for each source, the exact files of REXL3 that use it. Sources under the AGPL, the GPL
or a non-commercial licence are used only as design references and are never copied; `docs/UPSTREAMS.md` sets that
rule.

The binaries also link Rust crates from crates.io, each under its own licence (MIT, Apache-2.0, BSD and others, as
their manifests declare). Their licence and notice files, taken verbatim from each locked package, are in
`sbom/DEPENDENCY_NOTICES.md`, and the inventory with versions, SPDX expressions and archive digests is
`sbom/cargo.cdx.json`. Both are generated from `Cargo.lock` by `tools/dependency_notices.py`.

Every runtime bundle carries these files: `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and the `sbom/` folder are
part of the bundle, and keep them with any copy you pass on.

## Model packs: under their own licences

Model weights are not part of REXL3 and are not relicensed by it. A profile's `model.lock.json` pins each pack it
downloads (repository, revision and file digests), and that pack's own licence governs the weights. A quantized pack
keeps the licence of the model it was made from, and so do test files derived from a model's configuration.

Pack licences differ between models: some are permissive, some add terms of their own (for example, conditions on
commercial use or on serving the model as a service). Read the licence of each pack before you download or serve it.

The models reference page lists every runtime's packs with the licence its `model.lock.json` records. That column is
what the lock says; the pack's `LICENSE` file and model card on Hugging Face are the authority. The launcher downloads
a pack only when you pass `--accept-model-download`.
