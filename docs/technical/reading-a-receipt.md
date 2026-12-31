# Reading a receipt

Every model in a release comes with an approval record, `<runtime-id>-v<N>-approval.json`. It binds, by SHA-256, every
byte you run to the evidence that qualified it. This page reads one real approval field by field, then shows how to
check its hashes yourself. The qualification page explains what the gates prove.

The example is the Qwen3.8-27B runtime of release v0.1.3, `qwen38-27b-dflash2-exl3-4.00-v5-approval.json`. Every value
quoted below is that file's own field. Lists of file hashes are shortened to their count.

## The record

```json
{
  "schema": "rexl3.profile-approval.v2",
  "runtime_id": "qwen38-27b-dflash2-exl3-4.00",
  "version": 5,
  "source_commit": "0c8bc43cf37318210544cd54da80b5b0bb6ccd76",
  "source_tree": "5776f1387f040f3c0762c42dc33214512e1194db",
  "approve_tag": "engine-v0.1.3-0c8bc43c",
  "approved_at": "2026-11-22T04:49:54.125818+00:00",
  "approved_by": "<maintainer>",
  "template": {
    "path": "runtimes/template-v1", "version": "v1",
    "digest": "sha256:4ee34195f95c706c9dfb6820fbae229f6c19c76a1d0b46dc13a26fe0fa775f4a",
    "approved_tree": "64c2c2b1e5e958c5db82eda7f5ffcf5912667a5a"
  },
  "bundle": {
    "archive": "qwen38-27b-dflash2-exl3-4.00-v5-bundle.tar.gz",
    "bytes": 210410, "files": 27, "members": {"<27 entries>": "..."},
    "sha256": "6943510ac5ec2a8baf6f71ded46f7be2af26fe62ce58113c3a09161c86a54608"
  },
  "engine_binaries": {
    "bin/rexl3-serve": {
      "asset": "rexl3-serve-0.1.3-0c8bc43c-linux-aarch64-sm121",
      "release_tag": "engine-v0.1.3-0c8bc43c",
      "bytes": 339210200, "mode": 493,
      "sha256": "bd77b14795db2c758a5761783533875a73aff01961d3d701bc7cb484f3e670bb"
    }
  },
  "source_asset": {"archive": "qwen38-27b-dflash2-exl3-4.00-v5-source.tar.gz", "files": 26, "...": "..."},
  "engine_source_asset": {"archive": "rexl3-engine-source-0.1.3-0c8bc43c.tar.gz", "files": 1220,
    "sha256": "4f364a704ac67083bd12c5e6aba466c286df58892618c67047de74adf02efb93", "...": "..."},
  "evidence_asset": {"archive": "qwen38-27b-dflash2-exl3-4.00-v5-evidence.tar.gz", "bytes": 2179530, "files": 892,
    "sha256": "a0e068fa89971c8b3eeae430519de01efff8219ddc552f595a274ac4f357d481", "...": "..."},
  "identities": {
    "binary_sha256": "bd77b147...", "profile_sha256": "c5289961...", "model_lock_sha256": "00ff7e38...",
    "release_lock_sha256": "27472073...", "source_manifest_sha256": "8aaf463f..."
  },
  "profiles": {
    "qwen38-single-262k": {
      "identity": {"profile": "qwen38-single-262k", "effective_max_context": 262144, "topology": {"ranks": 1},
                   "capabilities": {"text": true, "sse": true, "reasoning": true, "tools": true, "images": true,
                                    "prefix_cache": true, "video": false, "audio": false, "json_schema": false},
                   "effective_profile_source": "owned-launcher-observation",
                   "effective_profile_digest": "sha256:b29d4be9...", "engine_commit": "0c8bc43c...", "...": "..."},
      "receipt": {"path": "single/summary.json",
                  "sha256": "2cb37c9de7130ad1ee59213695c537aace2a2504880c18d76a4e19f60ee17139"}
    }
  }
}
```

## Field by field

| Field | What it tells you |
| --- | --- |
| `schema` | The record format. Released approvals are version 2 |
| `runtime_id`, `version` | Which runtime, and its version number in the release (the `-v<N>` of the asset names) |
| `source_commit`, `source_tree` | The engine source the binaries were built from. The engine source archive holds exactly this tree |
| `approve_tag` | The engine build tag the binaries were published under |
| `approved_at`, `approved_by` | When, and by which maintainer's account, the record was approved |
| `template` | The launcher template the bundle was generated from, by digest. A template change needs its own maintainer approval |
| `bundle` | The bundle archive's size, SHA-256 and number of files, and under `members` the size, mode and SHA-256 of every file inside it. `archive` is the name in the development release, not the asset name; use the asset name to download |
| `engine_binaries` | Each engine binary by path in the bundle, with the asset to download, its size, mode (493 is 0755) and SHA-256 |
| `source_asset` | The runtime's own source files (launcher, profile, locks), as an archive with every member hashed |
| `engine_source_asset` | The engine's corresponding source, one archive for the whole release, every member hashed |
| `evidence_asset` | The evidence archive: every qualification receipt and every file a case was computed from, every member hashed |
| `identities` | The hashes of the binary and of the runtime files the qualification ran with. They equal the matching `members` entries of the bundle |
| `profiles.<name>.identity` | What the qualification observed for that profile: window, rank count, capabilities, and the digest of the command line and environment the launcher actually ran |
| `profiles.<name>.receipt` | The path of that profile's qualification receipt inside the evidence archive, and its SHA-256 |

In this record the profile `qwen38-single-262k` runs on one rank with a 262,144-token window, declares text, streaming,
reasoning, tools, images and the prefix cache, and declares video, audio and constrained JSON off.

## Check it yourself

Download the approval and the bundle into an empty directory:

```bash
gh release download v0.1.3 -R REXL3/REXL3 \
  -p 'qwen38-27b-dflash2-exl3-4.00-v5-approval.json' -p 'qwen38-27b-dflash2-exl3-4.00-v5-bundle.tar.gz'
mv qwen38-27b-dflash2-exl3-4.00-v5-approval.json approval.json
mv qwen38-27b-dflash2-exl3-4.00-v5-bundle.tar.gz bundle.tar.gz
```

1. The approval itself. The release notes list each approval's SHA-256 under the model's evidence line. For this
   record they give `79bd25a8a214afba96f49bc109a991c33f29d487522dd8ee02abe1e61d24d7cc`:

    ```bash
    sha256sum approval.json
    ```

2. The bundle against `bundle.sha256` and `bundle.bytes`:

    ```bash
    python3 -c 'import json;b=json.load(open("approval.json"))["bundle"];print(b["sha256"], b["bytes"])'
    sha256sum bundle.tar.gz; stat -c %s bundle.tar.gz
    ```

3. Every file inside the bundle against `bundle.members`, without extracting it:

    ```python
    import hashlib, json, tarfile
    members = json.load(open('approval.json'))['bundle']['members']
    seen = {}
    with tarfile.open('bundle.tar.gz') as tar:
        for m in tar:
            if m.isfile():
                seen[m.name] = (hashlib.sha256(tar.extractfile(m).read()).hexdigest(), m.size, m.mode)
    bad = [n for n, r in members.items() if seen.get(n) != (r['sha256'], r['bytes'], r['mode'])]
    print('extra files:', sorted(set(seen) - set(members)), 'mismatched:', bad)
    ```

    Expected: `extra files: [] mismatched: []`.

4. The engine binary against `engine_binaries`: download the asset it names and compare its SHA-256. The release notes'
   "Assets and checksums" list the same value.

5. The identities: `identities.profile_sha256` equals `bundle.members["profile.json"].sha256`, and the same holds for
   `model.lock.json` and `release.lock.json`. So the files you run are the files that were qualified.

6. The source: the engine source archive's SHA-256 equals `engine_source_asset.sha256`, and the commit it holds equals
   `source_commit`.

## The evidence archive

The evidence archive holds `profiles.<name>.receipt` (here `single/summary.json`) and the files every case points to:
the doctor output, the lifecycle sessions, the exactness comparisons, the context runs, the performance runs and the
Q200 rows and summary. Each receipt lists its gates, each gate its cases, and each case the SHA-256 of the files it was
computed from.

A release may keep its evidence archives off the release page, because their raw run files contain host details. Its
notes then say so, and give each archive's name, size and SHA-256 (for this runtime: 2,179,530 bytes,
`a0e068fa89971c8b3eeae430519de01efff8219ddc552f595a274ac4f357d481`), so the archive can still be identified and
checked when a maintainer provides it.

## The pull-request receipt

A change to the engine carries a short receipt block in its pull request, produced by the GB10 gate on the exact commit:

```text
GB10-GATE v1
head: <40-hex commit>
operator: <maintainer>
runtime: <runtime_id>
build: PASS
baseline: PASS
gate-version: <semver>
wall-clock: <N>m<SS>s
result-sha256: <64-hex>
```

`head` is the commit that was tested; a later push needs a new receipt. `build` covers the release build and the test
suites. `baseline` runs one reference profile through twelve stages: preflight, boot and identity, a smoke test,
speculation engagement, tools, edge cases (including an over-window request), the prefix cache, vision, a long tool
loop, needle retrieval at half and full window, and speed against the profile's floors. `result-sha256` is the hash
of the full result file. A change that cannot alter the binary or the served contract carries a shorter
`GB10-SCOPE v1` block instead, whose class the verifier recomputes from the diff. Documentation and CI changes need
neither.
