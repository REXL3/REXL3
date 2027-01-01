#!/usr/bin/env python3
"""Check every asset of a published product release and list its attestation subjects.

    python3 tools/attest_release.py --version vX.Y.Z --repo-root RELEASE_CHECKOUT \\
        --release-commit SHA --main-commit SHA --out subjects.sha256

`.github/workflows/attest-release.yml` runs this from a checkout of `main`, with `--repo-root` at a
checkout of the release tag (read as data). It refuses unless:

- the release exists, is published (not a draft or prerelease) and is immutable;
- the tag points at `--release-commit` (the checked-out tag), and `main` (`--main-commit`) contains
  that commit, so the release commit went through the protected, reviewed `main`;
- the manifest, notes, CHANGELOG entry and registry anchors at that commit agree
  (`cut_release.check_local_main`);
- every sealed approval named by the manifest has the manifest's hash;
- the published asset names equal the expected set (`cut_release.model_assets`), and every asset's
  downloaded bytes have the SHA-256 that the release commit names for it: the manifest's approval hash,
  the sealed approval's bundle, wrapper-source, engine-source and evidence records, the approval's
  engine binaries, the manifest's engine artifacts and shared engine-source archives. GitHub's own
  asset digest, when present, must agree too. For a release that copies the tested build on main (`main_build`), the
  manifest itself names every digest and is held to updates/main.json at that commit (tools/release_build.py).

It then writes one `<sha256>  <asset name>` line per asset, sorted by name, the subjects file the
attestation step signs. What an attestation made from it proves, and what it does not, is in
docs/RELEASING.md ("Release attestations"). Refusals print `ATTEST_REFUSED: ...` on stderr and exit 2.
All API access is REST over urllib with a token from the environment (GH_TOKEN); nothing is written to
the repository or the release.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import sys
import urllib.parse

try:
    from . import cut_release as c
    from . import model_layout as m
    from . import release_build as b
    from . import release_evidence as e
    from .release_manifest import (SOURCE_ARCHIVES, main_build, evidence_published, shared_source_name, runtimes_unified,
                                   runtime_asset_members, verify_unified_runtimes_archive)
except ImportError:
    import cut_release as c
    import model_layout as m
    import release_build as b
    import release_evidence as e
    from release_manifest import (SOURCE_ARCHIVES, main_build, evidence_published, shared_source_name, runtimes_unified,
                                  runtime_asset_members, verify_unified_runtimes_archive)

# A subjects-file line is `<hex>  <name>`; a name outside this set could not be written safely.
ASSET_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._+-]*\Z')
ARCHIVE_KINDS = (('bundle', 'bundle'), ('source', 'source_asset'), ('engine-source', 'engine_source_asset'),
                 ('evidence', 'evidence_asset'))


def expected_digests(manifest, repo_root):
    """{published asset name: sha256} named by the release commit for every asset of the release."""
    if main_build(manifest) is not None:
        named = b.files(manifest)
        for name in named:
            e.require(ASSET_NAME.fullmatch(name), 'unsafe release asset name: ' + repr(name))
        return named
    root = Path(repo_root)
    expected = {}

    def add(name, digest, what):
        e.require(isinstance(name, str) and ASSET_NAME.fullmatch(name), 'unsafe release asset name: ' + repr(name))
        e.full_hash(digest)
        e.require(expected.setdefault(name, digest) == digest, f'two digests for one release asset: {name} ({what})')

    artifacts = manifest['engine']['artifacts']
    for name, digest in artifacts.items():
        add(name, digest, 'manifest engine artifact')
    sources = manifest['engine'].get(SOURCE_ARCHIVES)
    for name, record in (sources or {}).items():
        add(name, record['sha256'], 'manifest engine source archive')
    publish_evidence = evidence_published(manifest)
    unified = runtimes_unified(manifest)
    for item in manifest['models']:
        path = root / 'runtimes' / item['family'] / item['model'] / item['version'] / 'approval.json'
        e.full_hash(item['approval_sha256'])
        e.require(path.is_file() and e.sha256_file(path) == item['approval_sha256'],
                  f"sealed approval differs from the manifest hash: {item['family']}/{item['model']}/{item['version']}")
        doc = e.load_json(path)
        e.approval_assets(doc)
        prefix = c.asset_prefix(item)
        if unified is None:
            add(prefix + '-approval.json', item['approval_sha256'], 'manifest approval hash')
        shared = e.shared_engine_source_name(doc.get('approve_tag'))
        for kind, field in ARCHIVE_KINDS:
            if kind == 'evidence' and not publish_evidence:
                continue
            if unified is not None and kind in ('bundle', 'source'):
                # The approval, the bundle and the wrapper source travel inside the unified archive.
                continue
            record = doc[field]
            name = f'{prefix}-{kind}.tar.gz'
            if kind == 'engine-source' and sources is not None:
                name = shared_source_name(doc, sources)
            elif kind == 'engine-source' and record['archive'] == shared:
                name = shared
            add(name, record['sha256'], 'sealed approval ' + field)
        engine = doc.get('engine_binaries')
        if engine is not None:
            e.validate_engine_binaries(engine)
            for record in engine.values():
                # A carried-forward model publishes its own engine build; any other model's binaries are
                # the manifest's engine artifacts, which must then carry the same digest.
                if item.get('carried_forward') is True or record['asset'] in artifacts:
                    add(record['asset'], record['sha256'], 'sealed approval engine binary')
    if unified is not None:
        add(unified['archive'], unified['sha256'], 'manifest runtime assets')
    names = c.model_assets(manifest, str(root))
    e.require(set(expected) == names, 'expected digests do not cover the release asset set: '
              + ', '.join(sorted(set(expected) ^ names)))
    return expected


def tag_commit(api, repo, version):
    """The commit the product tag resolves to: a lightweight tag, or a chain of at most five annotated tags."""
    data = api.get(f'/repos/{repo}/git/ref/tags/{urllib.parse.quote(version, safe="")}')
    for _ in range(5):
        target = data.get('object') if isinstance(data, dict) else None
        e.require(isinstance(target, dict), 'tag missing: ' + version)
        e.full_hash(target.get('sha'), e.HEX40)
        if target.get('type') == 'commit':
            return target['sha']
        e.require(target.get('type') == 'tag', 'tag does not resolve to a commit: ' + version)
        data = api.get(f'/repos/{repo}/git/tags/{target["sha"]}')
    raise ValueError('annotated tag chain limit: ' + version)


def release_subjects(api, repo, version, repo_root, release_commit, main_commit):
    """Every published asset checked against the release commit; returns sorted (name, sha256) pairs."""
    m.product_version(version)
    e.full_hash(release_commit, e.HEX40)
    e.full_hash(main_commit, e.HEX40)
    release = api.get(f'/repos/{repo}/releases/tags/{urllib.parse.quote(version, safe="")}')
    e.require(isinstance(release, dict) and release.get('tag_name') == version, 'no published release for ' + version)
    e.require(release.get('draft') is False and release.get('prerelease') is False,
              'release is a draft or a prerelease: ' + version)
    # Only an explicit `true` counts: published assets of an immutable release cannot be replaced.
    e.require(release.get('immutable') is True, 'release is not immutable: ' + version)
    e.require(tag_commit(api, repo, version) == release_commit, 'tag does not point at the checked-out release commit')
    compare = api.get(f'/repos/{repo}/compare/{release_commit}...{main_commit}')
    e.require(isinstance(compare, dict) and compare.get('status') in ('ahead', 'identical'),
              'main does not contain the release commit')
    manifest = c.check_local_main(repo_root, version)
    expected = expected_digests(manifest, repo_root)
    unified = runtimes_unified(manifest)
    build = main_build(manifest) is not None
    members = runtime_asset_members(manifest, repo_root) if unified is not None and not build else None
    assets = release.get('assets')
    e.require(isinstance(assets, list), 'release has no asset list')
    published = {asset.get('name'): asset for asset in assets if isinstance(asset, dict)}
    e.require(len(published) == len(assets), 'duplicate or malformed release asset')
    e.require(set(published) == set(expected), 'published assets differ from the release commit: '
              + ', '.join(sorted(str(name) for name in set(published) ^ set(expected))))
    subjects = []
    for name in sorted(expected):
        asset = published[name]
        e.require(asset.get('state') == 'uploaded' and isinstance(asset.get('id'), int), 'asset not uploaded: ' + name)
        data = api.download(f'/repos/{repo}/releases/assets/{asset["id"]}')
        e.require(isinstance(data, bytes) and len(data) == asset.get('size'), 'asset size differs: ' + name)
        digest = hashlib.sha256(data).hexdigest()
        e.require(digest == expected[name], 'asset bytes differ from the release commit: ' + name)
        e.require(asset.get('digest') in (None, 'sha256:' + digest), 'GitHub asset digest differs: ' + name)
        if members is not None and name == unified['archive']:
            # The outer bytes are the manifest's; every member must still be a sealed file.
            e.require(len(data) == unified['bytes'], 'runtime archive size differs from the manifest: ' + name)
            verify_unified_runtimes_archive(data, members)
        if build and name == unified['archive']:
            b.check_archive(data, manifest)
        subjects.append((name, digest))
    return subjects


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--version', required=True)
    parser.add_argument('--repo', default=os.environ.get('REXL3_REPO', 'REXL3/REXL3'))
    parser.add_argument('--repo-root', required=True, help='checkout of the release tag (read as data)')
    parser.add_argument('--release-commit', required=True, help='commit of that checkout')
    parser.add_argument('--main-commit', required=True, help='commit of main that must contain the release commit')
    parser.add_argument('--out', required=True, help='subjects file to write (`<sha256>  <name>` per asset)')
    parser.add_argument('--token')
    args = parser.parse_args(argv)
    token = args.token or os.environ.get('GH_TOKEN')
    if not token:
        print('attest_release.py requires GH_TOKEN in the environment', file=sys.stderr)
        return 2
    try:
        subjects = release_subjects(c.Api(token, args.repo), args.repo, args.version, args.repo_root,
                                    args.release_commit, args.main_commit)
        Path(args.out).write_text(''.join(f'{digest}  {name}\n' for name, digest in subjects), encoding='ascii')
    except (ValueError, OSError, KeyError, TypeError) as error:
        print('ATTEST_REFUSED: ' + str(error), file=sys.stderr)
        return 2
    for name, digest in subjects:
        print(f'SUBJECT {digest}  {name}')
    print(f'SUBJECTS_OK {args.version} {len(subjects)} asset(s) at {args.release_commit}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
