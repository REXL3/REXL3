"""Release manifest schema (rexl3.release-manifest.v1) shared by notes assembly and cut_release.

    python3 tools/release_manifest.py --repo-root PATH --version vX.Y.Z --source-archives

prints the optional `engine.source_archives` block for the models the manifest lists: one shared
engine corresponding-source archive per distinct sealed digest (docs/RELEASING.md). Read-only.

    python3 tools/release_manifest.py --repo-root PATH --version vX.Y.Z --runtime-assets-dir DIR

packs every regular file in DIR (the release's per-model approval, bundle and wrapper-source assets)
into the deterministic unified `rexl3-runtimes-<version>.tar.gz` in DIR and prints the matching
`runtime_assets` block. The archive bytes depend only on the member names and their contents, so the
same assets always give the same sha256 (docs/RELEASING.md).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import zlib

try:
    from . import release_evidence as e
    from . import model_layout as m
except ImportError:
    import release_evidence as e
    import model_layout as m

MANIFEST_SCHEMA = 'rexl3.release-manifest.v1'
MODEL_KEYS = ('family', 'model', 'version', 'runtime_id', 'approval_sha256')
ENGINE_KEYS = ('dev_commit', 'dev_tree', 'engine_release_tag', 'artifacts')
# Change-scoped carry-forward: a model whose family/kernel scope is untouched by the
# newer engine commits in this release carries forward its prior sealed approval instead of re-running
# a full qualification chain. T0 is the only prod carry-forward tier (the prior sealed approval travels
# as-is in the manifest); T1/T2 re-run the required gates on the new engine binary and seal a NEW
# approval on the new engine build, so they are manifest carry-forwards. T3 (model
# math/weights/sampling changes or a new model) never carries forward and must re-seal. The qualified
# engine release tag must be the exact dev engine release the carried approval was sealed against.
QUALIFICATION_TIERS = ('T0',)
CARRY_FORWARD_KEYS = ('qualified_engine_release_tag', 'qualification_tier', 'scope_diff_base')
# Optional `engine.source_archives`: {shared asset name: {sha256, bytes}}. A manifest that carries it
# publishes each named engine corresponding-source archive once, in place of one copy per model.
# Every model's sealed approval must then name an engine source with exactly one entry's digest and
# size. A manifest without the key keeps the per-model engine-source assets (v0.1.0, v0.1.1).
SOURCE_ARCHIVES = 'source_archives'
# The name release_evidence.shared_engine_source_name gives an engine-v<X.Y.Z>-<8hex> release.
SOURCE_ARCHIVE_NAME = re.compile(r'rexl3-engine-source-[0-9]+\.[0-9]+\.[0-9]+-[0-9a-f]{8}\.tar\.gz')
# Optional top-level `evidence_assets`: where the release keeps each model's qualification evidence
# archive. The one accepted value, "dev-release", keeps the archives on the development release:
# cut_release still downloads every archive and verifies it against the sealed approval, but does not
# publish it, and the release notes name each archive and its sealed sha256 without offering it as a
# download. A manifest without the key publishes one evidence archive per model (v0.1.0 to v0.1.2).
EVIDENCE_ASSETS = 'evidence_assets'
EVIDENCE_ON_DEV_RELEASE = 'dev-release'
# Optional top-level `runtime_assets`: one deterministic archive carrying every model's sealed
# approval, runtime bundle and wrapper corresponding source ({"archive", "sha256", "bytes"}). A
# manifest that carries it publishes that one asset in place of the 3 per-model files, so the release
# keeps a fixed asset count however many models it lists. A manifest without the key publishes the
# per-model assets (v0.1.0 to v0.1.4) and is unchanged.
RUNTIME_ASSETS = 'runtime_assets'
RUNTIME_ASSET_KEYS = frozenset(('archive', 'sha256', 'bytes'))
# Hard ceiling on the unified runtime archive size (aligned with tools/rexl3-install.sh).
MAX_RUNTIMES_ARCHIVE_BYTES = 256 * 1024 * 1024
# The archive name is bound to the manifest version: rexl3-runtimes-v<X.Y.Z>.tar.gz.
RUNTIME_ASSETS_NAME = re.compile(r'rexl3-runtimes-v[0-9]+\.[0-9]+\.[0-9]+\.tar\.gz')
# A unified archive member is a flat release asset basename: no directory, no dotfile, no traversal,
# matching rexl3-install.sh's ASSET alphabet exactly.
MEMBER_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,254}\Z')
# Optional top-level `main_build`: the SHA-256 of updates/main.json at the release commit. The release is then a named copy
# of that tested build (CONTRIBUTING.md section 11.5, tools/release_build.py): no model is sealed again, no development
# release is involved, and the manifest itself gives the SHA-256 of every published file.
MAIN_BUILD = 'main_build'
# Every top-level key a manifest may carry. The set is closed so that a misspelt `evidence_assets` is
# refused instead of ignored: an ignored switch would publish the archives, and a release is immutable.
TOP_LEVEL_KEYS = frozenset(('schema', 'version', 'engine', 'models', 'notes', EVIDENCE_ASSETS, RUNTIME_ASSETS, MAIN_BUILD))


def evidence_published(manifest):
    """True when the release publishes the per-model evidence archives (no `evidence_assets` key).

    Any value but the one accepted string is refused here as well as in validate_manifest, so a
    caller holding an unvalidated manifest cannot read a malformed key as either mode.
    """
    if EVIDENCE_ASSETS not in manifest:
        return True
    e.require(manifest[EVIDENCE_ASSETS] == EVIDENCE_ON_DEV_RELEASE and type(manifest[EVIDENCE_ASSETS]) is str,
              f'invalid {EVIDENCE_ASSETS}: the only accepted value is "{EVIDENCE_ON_DEV_RELEASE}"')
    return False


def runtimes_unified(manifest):
    """The validated optional `runtime_assets` record, or None for a manifest that publishes per model.

    Validated here as well as in validate_manifest, so a caller holding an unvalidated manifest cannot
    read a malformed block as either mode. The archive name is bound to the manifest version and may not
    collide with an engine artifact or a shared engine-source archive: one asset name, one file.
    """
    if RUNTIME_ASSETS not in manifest:
        return None
    record = manifest[RUNTIME_ASSETS]
    e.require(isinstance(record, dict) and set(record) == RUNTIME_ASSET_KEYS,
              f'invalid {RUNTIME_ASSETS}: archive, sha256 and bytes are required')
    version = manifest.get('version')
    m.product_version(version)
    name = record['archive']
    e.require(isinstance(name, str) and name == f'rexl3-runtimes-{version}.tar.gz'
              and RUNTIME_ASSETS_NAME.fullmatch(name),
              f'{RUNTIME_ASSETS} archive must be rexl3-runtimes-<manifest version>.tar.gz')
    e.relative_path(name)
    engine = manifest.get('engine')
    if isinstance(engine, dict):
        artifacts = engine.get('artifacts') or {}
        e.require('rexl3-install.sh' in artifacts,
                  f'{RUNTIME_ASSETS} requires rexl3-install.sh in engine.artifacts')
        e.require(name not in artifacts and name not in (engine.get(SOURCE_ARCHIVES) or {}),
                  f'{RUNTIME_ASSETS} archive collides with an engine asset: ' + name)
    e.full_hash(record['sha256'])
    e.require(type(record['bytes']) is int and 0 < record['bytes'] <= MAX_RUNTIMES_ARCHIVE_BYTES,
              'invalid runtime assets size')
    return record


def main_build(manifest):
    """The SHA-256 of updates/main.json when the release is a copy of that build, or None for a release of sealed models."""
    if MAIN_BUILD not in manifest:
        return None
    e.full_hash(manifest[MAIN_BUILD])
    return manifest[MAIN_BUILD]


def validate_main_build(doc):
    """What a manifest with `main_build` must and must not carry."""
    main_build(doc)
    engine, sources = doc['engine'], doc['engine'].get(SOURCE_ARCHIVES) or {}
    e.require(RUNTIME_ASSETS in doc, f'{MAIN_BUILD} needs {RUNTIME_ASSETS}')
    e.require(EVIDENCE_ASSETS not in doc, f'{MAIN_BUILD} has no sealed evidence archives, so no {EVIDENCE_ASSETS}')
    e.require('engine_release_tag' not in engine, f'{MAIN_BUILD} takes nothing from a development release, so no engine_release_tag')
    e.require(len(sources) == 1 and next(iter(sources)).endswith(f"-{engine['dev_commit'][:8]}.tar.gz"),
              f'{MAIN_BUILD} needs the one engine source archive of dev_commit')
    e.require(not any('carried_forward' in item for item in doc['models']), f'{MAIN_BUILD} carries no model forward: all run on its one engine')


def member_name(name):
    """One unified-archive member name: a flat release asset basename, never a path."""
    e.require(isinstance(name, str) and MEMBER_NAME.fullmatch(name) and '\x00' not in name
              and '..' not in name and not name.startswith('.'), 'unsafe unified runtime archive member: ' + repr(name))
    return name


def build_unified_runtimes_archive(entries, dest):
    """Write the deterministic unified runtime archive of ``entries`` ({member name: bytes}) to ``dest``.

    Two builds of the same members are byte-identical whatever order they were collected in: members are
    sorted, every header field is fixed (mtime 0, root ownership, mode 0644, empty names) and the gzip
    stream carries no name and no timestamp. Returns the manifest's `runtime_assets` record.
    """
    dest = Path(dest)
    e.relative_path(dest.name)
    e.require(isinstance(entries, dict) and entries, 'unified runtime archive needs at least one member')
    names = sorted(entries)
    for name in names:
        member_name(name)
        e.require(isinstance(entries[name], bytes), 'unified runtime archive member bytes required: ' + name)
    e.require(len(names) <= e.MAX_FILES and sum(len(entries[n]) for n in names) <= e.MAX_BYTES,
              'unified runtime archive size limit')
    with dest.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0, compresslevel=9) as compressed:
            with tarfile.open(fileobj=compressed, mode='w', format=tarfile.GNU_FORMAT) as tar:
                for name in names:
                    data = entries[name]
                    member = tarfile.TarInfo(name)
                    member.mode, member.size, member.mtime = 0o644, len(data), 0
                    member.uid = member.gid = 0
                    member.uname = member.gname = ''
                    member.type = tarfile.REGTYPE
                    tar.addfile(member, io.BytesIO(data))
    return {'archive': dest.name, 'sha256': e.sha256_file(dest), 'bytes': dest.stat().st_size}


def verify_unified_runtimes_archive(archive, expected_members):
    """Verify a unified runtime archive (bytes or a path) against exact members ({name: (sha256, bytes)}).

    Hardened: a non-tar or corrupt gzip stream, a symlink, hardlink, directory, device, FIFO or sparse
    member, a name with a directory, ``..``, a leading dot or a NUL, a duplicate name, an extra or missing
    member, and any member whose exact size or SHA-256 differs are all refused.
    """
    e.require(isinstance(expected_members, dict) and expected_members, 'unified runtime archive expectations required')
    expected = {}
    for name, record in expected_members.items():
        member_name(name)
        e.require(isinstance(record, tuple) and len(record) == 2, 'invalid unified runtime archive expectation: ' + name)
        digest, size = record
        e.full_hash(digest)
        e.require(type(size) is int and size >= 0, 'invalid unified runtime archive member size: ' + name)
        expected[name] = (digest, size)
    if isinstance(archive, (bytes, bytearray, memoryview)):
        e.require(len(archive) <= MAX_RUNTIMES_ARCHIVE_BYTES, 'unified runtime archive exceeds size limit')
        data = bytes(archive)
    else:
        ap = Path(archive)
        e.require(ap.is_file() and not ap.is_symlink(), 'unified runtime archive missing')
        e.require(ap.stat().st_size <= MAX_RUNTIMES_ARCHIVE_BYTES, 'unified runtime archive exceeds size limit')
        data = ap.read_bytes()
    max_total = sum(size for _, size in expected.values())
    # Allow a bounded tar overhead above the expected member payload bytes (512-byte header + padding per file + EOF).
    max_tar_bytes = max_total + (len(expected) + 4) * 2048
    seen, seen_order, total_read = set(), [], 0
    try:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        raw_tar = dec.decompress(data, max_tar_bytes + 1)
        e.require(len(raw_tar) <= max_tar_bytes, 'unified runtime archive uncompressed size exceeds bound')
        raw_tar += dec.flush()
        e.require(len(raw_tar) <= max_tar_bytes, 'unified runtime archive uncompressed size exceeds bound')
        e.require(dec.eof, 'invalid unified runtime archive')
        e.require(not dec.unused_data, 'trailing bytes or concatenated gzip stream in unified runtime archive')
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode='r:') as tar:
            e.require(not tar.pax_headers, 'unsafe unified runtime archive global pax headers')
            for member in tar:
                name = member_name(member.name)
                e.require(member.type == tarfile.REGTYPE and not member.issym() and not member.islnk()
                          and not member.isdir() and not member.isdev() and not member.isfifo()
                          and not member.issparse() and not member.pax_headers
                          and member.mode == 0o644 and member.mtime == 0
                          and member.uid == 0 and member.gid == 0
                          and member.uname == '' and member.gname == '',
                          'unsafe unified runtime archive member: ' + name)
                e.require(name not in seen, 'duplicate unified runtime archive member: ' + name)
                e.require(len(seen) < len(expected) and name in expected,
                          'unexpected unified runtime archive member: ' + name)
                e.require(member.size == expected[name][1], 'unified runtime archive member size differs: ' + name)
                digest, count = hashlib.sha256(), 0
                stream = tar.extractfile(member)
                if stream is None:
                    raise ValueError('unreadable unified runtime archive member: ' + name)
                with stream:
                    for chunk in iter(lambda: stream.read(1 << 20), b''):
                        digest.update(chunk)
                        count += len(chunk)
                        total_read += len(chunk)
                        e.require(count <= expected[name][1] and total_read <= max_total,
                                  'unified runtime archive member exceeds declared size: ' + name)
                e.require(count == member.size, 'short unified runtime archive member: ' + name)
                e.require(digest.hexdigest() == expected[name][0], 'unified runtime archive member digest differs: ' + name)
                seen.add(name)
                seen_order.append(name)
    except (tarfile.TarError, EOFError, OSError, KeyError, zlib.error) as error:
        raise ValueError('invalid unified runtime archive') from error
    e.require(seen_order == sorted(seen_order), 'unified runtime archive members are not sorted canonically')
    missing = sorted(set(expected) - seen)
    e.require(not missing, 'missing unified runtime archive member: ' + ', '.join(missing))
    e.require(seen == set(expected), 'unified runtime archive member set differs')


def runtime_asset_members(manifest, repo_root):
    """{member name: (sha256, bytes)} of the unified archive: every model's approval, bundle and wrapper source.

    Read from the release commit's sealed approvals, each pinned to the manifest's `approval_sha256`, so the
    expectations never come from the archive under test. The member names mirror cut_release.asset_prefix
    (`<runtime_id>-<version>-<kind>`).
    """
    root = Path(repo_root)
    members = {}
    for item in manifest['models']:
        prefix = f"{item['runtime_id']}-{item['version']}"
        path = root / 'runtimes' / item['family'] / item['model'] / item['version'] / 'approval.json'
        e.full_hash(item['approval_sha256'])
        e.require(e.sha256_file(path) == item['approval_sha256'],
                  f"local approval bytes differ from the manifest: {item['family']}/{item['model']} {item['version']}")
        approval = e.load_json(path)
        e.approval_assets(approval)
        ap_name = prefix + '-approval.json'
        e.require(ap_name not in members, 'duplicate runtime asset prefix in manifest: ' + prefix)
        members[ap_name] = (item['approval_sha256'], path.stat().st_size)
        for kind, field in (('bundle', 'bundle'), ('source', 'source_asset')):
            m_name = f'{prefix}-{kind}.tar.gz'
            e.require(m_name not in members, 'duplicate runtime asset member in manifest: ' + m_name)
            members[m_name] = (approval[field]['sha256'], approval[field]['bytes'])
    return members


def validate_manifest(doc, version):
    e.require(isinstance(doc, dict), 'release manifest object required')
    e.require(doc.get('schema') == MANIFEST_SCHEMA, 'release manifest schema mismatch')
    m.product_version(version)
    e.require(doc.get('version') == version, 'manifest version differs from the release version')
    # The evidence switch is one exact top-level key with one exact value. A misspelt key, or the
    # key inside `engine` or a model entry, would otherwise be ignored and publish the archives.
    unknown = sorted(repr(key) for key in doc if key not in TOP_LEVEL_KEYS)
    e.require(not unknown, 'unknown top-level manifest key: ' + ', '.join(unknown))
    evidence_published(doc)
    engine = doc.get('engine')
    e.require(isinstance(engine, dict), 'manifest engine required')
    e.require(EVIDENCE_ASSETS not in engine, f'{EVIDENCE_ASSETS} is a top-level manifest key, not an engine key')
    e.require(RUNTIME_ASSETS not in engine, f'{RUNTIME_ASSETS} is a top-level manifest key, not an engine key')
    build = main_build(doc)
    e.require(all(key in engine for key in ENGINE_KEYS if build is None or key != 'engine_release_tag'), 'incomplete manifest engine')
    e.full_hash(engine['dev_commit'], e.HEX40)
    e.full_hash(engine['dev_tree'], e.HEX40)
    e.require(build is not None or (isinstance(engine['engine_release_tag'], str) and engine['engine_release_tag']), 'engine release tag required')
    artifacts = engine['artifacts']
    e.require(isinstance(artifacts, dict) and artifacts, 'engine artifact digests required')
    for name, digest in artifacts.items():
        e.relative_path(name)
        e.full_hash(digest)
    if SOURCE_ARCHIVES in engine:
        sources = engine[SOURCE_ARCHIVES]
        e.require(isinstance(sources, dict) and sources, 'engine source archives must be a non-empty object')
        digests = set()
        for name, record in sources.items():
            e.require(isinstance(name, str) and SOURCE_ARCHIVE_NAME.fullmatch(name) and name not in artifacts,
                      'invalid shared engine-source asset name')
            e.require(isinstance(record, dict) and set(record) == {'sha256', 'bytes'},
                      'invalid engine source archive record: ' + name)
            e.full_hash(record['sha256'])
            e.require(type(record['bytes']) is int and record['bytes'] > 0, 'invalid engine source archive size: ' + name)
            e.require(record['sha256'] not in digests, 'engine source archives repeat a digest: ' + name)
            digests.add(record['sha256'])
    # The primary engine release tag names the engine dev commit: its eight-hex commit
    # suffix must be exactly the dev_commit prefix, so the tag cannot name a different
    # commit than the manifest's engine source.
    e.require(build is not None or engine['dev_commit'].startswith(engine['engine_release_tag'][-8:]),
              'engine dev_commit prefix must match the engine release tag commit')
    runtimes_unified(doc)
    models = doc.get('models')
    e.require(isinstance(models, list) and models, 'manifest models required')
    for item in models:
        e.require(isinstance(item, dict) and all(key in item for key in MODEL_KEYS), 'incomplete model entry')
        e.require(EVIDENCE_ASSETS not in item, f'{EVIDENCE_ASSETS} is a top-level manifest key, not a model key')
        e.require(RUNTIME_ASSETS not in item, f'{RUNTIME_ASSETS} is a top-level manifest key, not a model key')
        m.model_name(item['family'], 'family')
        m.model_name(item['model'])
        e.require(isinstance(item['version'], str) and m.VERSION_RE.fullmatch(item['version']), 'invalid model version')
        e.require(isinstance(item['runtime_id'], str) and e.ID.fullmatch(item['runtime_id']), 'invalid runtime_id')
        e.full_hash(item['approval_sha256'])
        carried = item.get('carried_forward')
        if 'carried_forward' in item:
            e.require(isinstance(carried, bool), 'carried_forward must be a boolean')
        if carried is True:
            e.require(all(key in item for key in CARRY_FORWARD_KEYS), 'incomplete carried-forward model entry')
            e.require(isinstance(item['qualified_engine_release_tag'], str)
                      and e.ENGINE_TAG.fullmatch(item['qualified_engine_release_tag']), 'invalid qualified engine release tag')
            e.require(item['qualification_tier'] in QUALIFICATION_TIERS, 'invalid qualification tier')
            e.full_hash(item['scope_diff_base'], e.HEX40)
        else:
            e.require(not any(key in item for key in CARRY_FORWARD_KEYS), 'carry-forward fields require carried_forward: true')
    seen = set()
    for item in models:
        pair = (item['family'], item['model'])
        e.require(pair not in seen, 'duplicate (family, model) entry: ' + '/'.join(pair))
        seen.add(pair)
    e.require(isinstance(doc.get('notes'), str) and doc['notes'].strip(), 'manifest notes required')
    if build is not None:
        validate_main_build(doc)
    return doc


def manifest_models(manifest):
    """The manifest as a {version: {model: entry}} map."""
    by_version = {}
    for item in manifest['models']:
        by_version.setdefault(item['version'], {})[item['model']] = item
    return by_version


def approval_engine_tag(approval):
    """The dev engine release a sealed approval was built on: its unified tag, or the one its engine binaries name."""
    tag = approval.get('approve_tag')
    if not e.is_engine_tag(tag):
        engine = approval.get('engine_binaries')
        e.require(engine is not None, 'approval names no engine release, so its engine source cannot be shared')
        tag = next(iter(e.validate_engine_binaries(engine).values()))['release_tag']
    e.full_hash(approval.get('source_commit'), e.HEX40)
    e.require(tag.endswith('-' + approval['source_commit'][:8]), 'engine release tag does not name the approval commit')
    return tag


def shared_source_record(approval):
    """(shared asset name, {sha256, bytes}) of one sealed approval's engine corresponding source."""
    asset = approval['engine_source_asset']
    e.full_hash(asset.get('sha256'))
    e.require(type(asset.get('bytes')) is int and asset['bytes'] > 0, 'invalid engine source size')
    return e.shared_engine_source_name(approval_engine_tag(approval)), {'sha256': asset['sha256'], 'bytes': asset['bytes']}


def shared_source_name(approval, sources):
    """The manifest's shared archive for one approval: same engine release name, same digest, same size."""
    name, record = shared_source_record(approval)
    e.require(sources.get(name) == record, 'engine source differs from the shared archive the manifest names: ' + name)
    return name


def manifest_approvals(manifest, repo_root):
    """((family, model, version), sealed approval) per manifest model, each pinned to the manifest's hash."""
    root = Path(repo_root)
    for item in manifest['models']:
        path = root / 'runtimes' / item['family'] / item['model'] / item['version'] / 'approval.json'
        # The manifest pins the approval bytes; a different local file must not choose the asset set.
        e.require(e.sha256_file(path) == item['approval_sha256'],
                  f"local approval bytes differ from the manifest: {item['family']}/{item['model']} {item['version']}")
        approval = e.load_json(path)
        e.approval_assets(approval)
        yield (item['family'], item['model'], item['version']), approval


def shared_engine_sources(manifest, repo_root):
    """{(family, model, version): shared asset name}; empty for a manifest without `engine.source_archives`.

    With the key, every model must map to one entry by digest and size, and every entry must be used.
    """
    sources = manifest['engine'].get(SOURCE_ARCHIVES)
    if sources is None:
        return {}
    e.require(repo_root is not None, 'shared engine source archives need the production tree')
    mapped = {key: shared_source_name(approval, sources) for key, approval in manifest_approvals(manifest, repo_root)}
    unused = set(sources) - set(mapped.values())
    e.require(not unused, 'manifest names an engine source archive no model was sealed from: ' + ', '.join(sorted(unused)))
    return mapped


def derive_source_archives(manifest, repo_root):
    """The `engine.source_archives` block for the manifest's models: one entry per distinct sealed digest."""
    sources = {}
    for _, approval in manifest_approvals(manifest, repo_root):
        name, record = shared_source_record(approval)
        e.require(sources.setdefault(name, record) == record,
                  'approvals name the same engine source archive with different bytes: ' + name)
    return sources


def derive_runtime_assets(version, directory, *, manifest=None, repo_root=None):
    """The `runtime_assets` block for a directory of the release's per-model assets.

    When ``manifest`` and ``repo_root`` are supplied (the default in the CLI when ``releases/<version>/manifest.json``
    exists), only the exact per-model approval, bundle and wrapper-source members expected by the sealed approvals
    are packed and every member's size and sha256 is verified against those sealed approvals (so stray binaries,
    evidence archives or tampered files can never silently enter the unified archive). Without a manifest, every
    regular single-link file in ``directory`` becomes a member (skipping dotfiles and a prior build of the archive).
    """
    m.product_version(version)
    directory = Path(directory)
    e.require(directory.is_dir(), 'runtime assets directory missing: ' + str(directory))
    name = f'rexl3-runtimes-{version}.tar.gz'
    entries = {}
    if manifest is not None:
        e.require(repo_root is not None, 'repo_root is required when verifying against a manifest')
        expected = runtime_asset_members(manifest, repo_root)
        for member, (want_sha, want_bytes) in sorted(expected.items()):
            path = directory / member
            e.require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                      'expected unified runtime archive member missing or unsafe: ' + member)
            data = path.read_bytes()
            e.require(len(data) == want_bytes and hashlib.sha256(data).hexdigest() == want_sha,
                      'unified runtime archive member differs from sealed approval: ' + member)
            entries[member] = data
    else:
        for path in sorted(directory.iterdir()):
            if path.name.startswith('.') or path.name == name:
                continue
            e.require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1,
                      'unified runtime archive member must be a regular single-link file: ' + path.name)
            entries[path.name] = path.read_bytes()
    # Build beside the target and replace it, so re-running over the same assets is idempotent.
    staging = directory / f'.{name}.tmp'
    e.require(not staging.exists(), 'stale unified runtime archive staging file: ' + staging.name)
    record = build_unified_runtimes_archive(entries, staging)
    e.require(record['bytes'] <= MAX_RUNTIMES_ARCHIVE_BYTES, 'unified runtime archive exceeds size limit')
    os.replace(staging, directory / name)
    return {'archive': name, 'sha256': record['sha256'], 'bytes': record['bytes']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', default='.')
    parser.add_argument('--version', required=True)
    parser.add_argument('--source-archives', action='store_true',
                        help='print the engine.source_archives block derived from the sealed approvals')
    parser.add_argument('--runtime-assets-dir', metavar='DIR',
                        help='build rexl3-runtimes-<version>.tar.gz from DIR verified against the release manifest')
    parser.add_argument('--unverified-dir', action='store_true',
                        help='with --runtime-assets-dir, pack regular files in DIR without checking a release manifest')
    args = parser.parse_args(argv)
    if args.source_archives == bool(args.runtime_assets_dir):
        print('exactly one of --source-archives and --runtime-assets-dir is required', file=sys.stderr)
        return 2
    if args.unverified_dir and not args.runtime_assets_dir:
        print('--unverified-dir requires --runtime-assets-dir', file=sys.stderr)
        return 2
    try:
        if args.runtime_assets_dir:
            if args.unverified_dir:
                block = {RUNTIME_ASSETS: derive_runtime_assets(args.version, args.runtime_assets_dir)}
            else:
                mpath = Path(args.repo_root) / 'releases' / args.version / 'manifest.json'
                e.require(mpath.is_file(), 'release manifest not found (pass --unverified-dir to pack without one): ' + str(mpath))
                manifest = validate_manifest(e.load_json(mpath), args.version)
                block = {RUNTIME_ASSETS: derive_runtime_assets(args.version, args.runtime_assets_dir,
                                                               manifest=manifest, repo_root=args.repo_root)}
        else:
            path = Path(args.repo_root) / 'releases' / args.version / 'manifest.json'
            manifest = validate_manifest(e.load_json(path), args.version)
            block = {SOURCE_ARCHIVES: derive_source_archives(manifest, args.repo_root)}
        print(json.dumps(block, indent=2, sort_keys=True))
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('MANIFEST_REFUSED: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
