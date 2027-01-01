#!/usr/bin/env python3
"""A release that is a named copy of the tested build on main (CONTRIBUTING.md section 11.5).

Such a release seals and tests nothing again. Its manifest carries `main_build`, the SHA-256 of `updates/main.json`, and
its files are the ones that record names. cut_release, attest_release and assemble_release_notes call this module when a
manifest has that key; without it they work as before.

`check` holds the manifest to the record at the checked-out commit, and the record to the engine source of that commit.
`files` names every asset with the SHA-256 the manifest gives it. `check_archive` opens the runtimes archive and holds
every member to the approval the manifest lists.
"""
import hashlib
import io
import json
from pathlib import Path
import tarfile

try:
    from . import check_update as u
    from . import release_evidence as e
    from .release_manifest import MAIN_BUILD, SOURCE_ARCHIVES, main_build, verify_unified_runtimes_archive
except ImportError:
    import check_update as u
    import release_evidence as e
    from release_manifest import MAIN_BUILD, SOURCE_ARCHIVES, main_build, verify_unified_runtimes_archive

APPROVAL = 'rexl3.update-approval.v1'
SCRIPTS = ('rexl3-install.sh', 'rexl3-update.sh')   # published as they are in tools/ at the release commit


def sha(data):
    return hashlib.sha256(data).hexdigest()


def at_commit(root, commit):
    """The checkout must be the commit that is tagged: the notes and the manifest are read from it."""
    e.full_hash(commit, e.HEX40)
    have = git(root, 'rev-parse', 'HEAD').decode().strip()
    e.require(have == commit, f'this checkout is at {have}, the release commit is {commit}')
    e.require(not git(root, 'status', '--porcelain', '--untracked-files=no').strip(), 'this checkout has local changes')


def git(root, *args):
    try:
        return u.git(root, *args)
    except u.Refused as error:
        raise ValueError(str(error)) from None


def check(root, manifest):
    """The manifest names exactly the build that updates/main.json records, and that record fits this commit's engine source."""
    data = git(root, 'show', 'HEAD:' + u.RECORD)
    e.require(sha(data) == main_build(manifest), f'{MAIN_BUILD} is not the SHA-256 of {u.RECORD} at this commit')
    record, engine = json.loads(data), manifest['engine']
    e.require(record.get('schema') == 'rexl3.main-build.v1', u.RECORD + ' has an unknown schema')
    e.require(u.order(record['base_release']) < u.order(manifest['version']), f"{u.RECORD} was built after {record['base_release']}, not before this release")
    e.require(record['engine_commit'] == engine['dev_commit'], 'dev_commit is not the commit that was tested')
    try:
        e.require(u.digest(root, 'HEAD') == record['engine_digest'], 'the engine source at this commit is not the source that was tested')
        listed = u.leaving(git(root, 'show', 'HEAD:' + u.LEAVING).decode())
    except u.Refused as error:
        raise ValueError(str(error)) from None
    owed = u.owed(record, listed)
    e.require(not owed, 'finish these quality runs before the release: ' + ', '.join(owed))
    receipts = record['receipts']
    e.require(isinstance(receipts, list) and receipts, u.RECORD + ' carries no gate receipt')
    server = receipts[0]['binary-sha256']
    for item in receipts:
        e.require(item.get('build') == item.get('baseline') == 'PASS' and item.get('head') == engine['dev_commit']
                  and item.get('tree') == engine['dev_tree'] and item.get('binary-sha256') == server,
                  f"the gate receipt of {item.get('choice')} did not pass on this build")
    e.require(server in engine['artifacts'].values(), 'the tested server is not an engine artifact')
    keys = ('runtime_id', 'version', 'approval_sha256')
    ours, theirs = ([tuple(row[key] for key in keys) for row in rows] for rows in (manifest['models'], record['models']))
    e.require(len(set(ours)) == len(ours) and set(ours) == set(theirs),
              'the models are not the ones of the build: ' + ', '.join(sorted({row[0] for row in set(ours) ^ set(theirs)})))
    e.require({key: manifest['runtime_assets'][key] for key in ('sha256', 'bytes')} == record['runtimes'],
              'the runtimes archive is not the one of the build')
    for name in SCRIPTS:
        e.require(engine['artifacts'].get(name) == sha(git(root, 'show', 'HEAD:tools/' + name)), f'{name} is not the one in tools/ at this commit')


def files(manifest):
    """{asset name: its SHA-256} of everything the release publishes."""
    found = dict(manifest['engine']['artifacts'])
    found.update((name, item['sha256']) for name, item in manifest['engine'][SOURCE_ARCHIVES].items())
    found[manifest['runtime_assets']['archive']] = manifest['runtime_assets']['sha256']
    return found


def sizes(manifest):
    """{asset name: bytes} where the manifest gives a size."""
    found = {name: item['bytes'] for name, item in manifest['engine'][SOURCE_ARCHIVES].items()}
    return found | {manifest['runtime_assets']['archive']: manifest['runtime_assets']['bytes']}


def check_archive(data, manifest):
    """Every approval is the one the manifest lists, every bundle and native file the one its approval names; nothing else is inside."""
    block, engine = manifest['runtime_assets'], manifest['engine']
    e.require(len(data) == block['bytes'] and sha(data) == block['sha256'], 'the runtimes archive differs from the manifest')
    expected = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
        for row in manifest['models']:
            stem = f"{row['runtime_id']}-{row['version']}"
            try:
                member = tar.getmember(stem + '-approval.json')
            except KeyError:
                raise ValueError('the runtimes archive lacks the approval of ' + stem) from None
            e.require(member.isreg() and member.size <= 4 * 1024**2, 'invalid approval of ' + stem)
            raw = tar.extractfile(member).read()
            e.require(sha(raw) == row['approval_sha256'], f'the approval of {stem} is not the listed one')
            doc = json.loads(raw)
            e.require(doc.get('schema') == APPROVAL and doc.get('runtime_id') == row['runtime_id'] and f"v{doc.get('version')}" == row['version']
                      and doc.get('source_commit') == engine['dev_commit'] and doc.get('source_tree') == engine['dev_tree'],
                      f'the approval of {stem} is not one of this build')
            e.require(doc.get('engine_binaries'), f'the approval of {stem} names no server')
            for item in doc['engine_binaries'].values():
                e.require(engine['artifacts'].get(item['asset']) == item['sha256'], f"{stem} runs {item['asset']}, which this release does not publish")
            expected[stem + '-approval.json'] = (row['approval_sha256'], len(raw))
            expected[stem + '-bundle.tar.gz'] = (doc['bundle']['sha256'], doc['bundle']['bytes'])
    verify_unified_runtimes_archive(data, expected)


def stage(folder, manifest):
    """The files to upload, {name: path}, each one read and held to the manifest. Nothing else may lie in the folder."""
    folder, want, size = Path(folder), files(manifest), sizes(manifest)
    have = {path.name for path in folder.iterdir()}
    e.require(have == set(want), 'the folder does not hold exactly the release files: ' + ', '.join(sorted(have ^ set(want))))
    for name, digest in want.items():
        path = folder / name
        e.require(path.is_file() and not path.is_symlink(), 'not a plain file: ' + name)
        e.require(e.sha256_file(path) == digest and path.stat().st_size == size.get(name, path.stat().st_size), 'differs from the manifest: ' + name)
    check_archive((folder / manifest['runtime_assets']['archive']).read_bytes(), manifest)
    return {name: folder / name for name in sorted(want)}


def check_published(assets, manifest, download):
    """Every published file ({name: asset}) is the manifest's: by GitHub's own digest, or by its bytes where GitHub gives none."""
    size = sizes(manifest)
    for name, digest in files(manifest).items():
        have = assets[name].get('digest') or 'sha256:' + sha(download(assets[name]))
        e.require(have == 'sha256:' + digest and assets[name].get('size') == size.get(name, assets[name].get('size')),
                  'the published file differs from the manifest: ' + name)
