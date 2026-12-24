#!/usr/bin/env python3
"""Pull-request check for public main: engine code that merges is engine code the gates tested.

  python3 tools/check_update.py --base <main commit> --head <pull request merge commit>

- A change to the engine's files needs a new updates/main.json that was built on the engine main has now.
- That record must name this exact engine code, and every gate receipt in it must have passed on its commit.
- Quality runs it still owes (`quality`: null) stay listed until their report is in, and a release (--release) owes none.
Two engine changes tested side by side conflict in git, or fail here: the second goes on top of the first and is tested again.
Reads Git objects only: nothing from the pull request is run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ENGINE_PATHS = ('.cargo', 'Cargo.lock', 'Cargo.toml', 'crates', 'rust-toolchain.toml', 'testdata', 'third_party')
# The public source export leaves these files out (MODEL_SUFFIXES in tools/build_corresponding_source.py). They are test
# fixtures only, so they are left out of the digest too: the same code then has one digest in both repositories.
NOT_EXPORTED = ('.safetensors', '.pt', '.pth', '.ckpt', '.gguf', '.ggml', '.bin', '.onnx', '.h5', '.hdf5', '.npy', '.npz',
                '.pkl', '.pickle', '.zip', '.tar', '.gz', '.tgz', '.bz2', '.xz', '.zst', '.7z')
RECORD = 'updates/main.json'
HEX40 = re.compile(r'[0-9a-f]{40}')
HEX64 = re.compile(r'[0-9a-f]{64}')


class Refused(Exception):
    pass


def need(cond, text):
    if not cond:
        raise Refused(text)


def git(repo, *args, missing_ok=False):
    done = subprocess.run(['git', '--no-replace-objects', '-C', str(repo), *args], capture_output=True)
    if done.returncode and missing_ok:
        return None
    need(done.returncode == 0, 'git ' + ' '.join(args) + ': ' + done.stderr.decode(errors='replace').strip())
    return done.stdout


def entries(repo, commit):
    listing = git(repo, 'ls-tree', '-r', '-z', '--full-tree', commit, '--', *ENGINE_PATHS)
    return [row for row in listing.split(b'\0') if row]


def left_out(row):
    return row.partition(b'\t')[2].decode(errors='replace').lower().endswith(NOT_EXPORTED)


def digest(repo, commit):
    """One hash over the engine's tracked files; equal in the dev and public repositories when the code is."""
    rows = [row for row in entries(repo, commit) if not left_out(row)]
    need(rows, 'no engine source at ' + commit)
    return hashlib.sha256(b'\0'.join(rows) + b'\0').hexdigest()


def owed(record):
    """The profiles whose quality suite is not finished: `quality` maps each one to its report's SHA-256, or to null."""
    return sorted(choice for choice, report in ((record or {}).get('quality') or {}).items() if report is None)


def only_paid(before, after):
    """Quality runs finished after the merge: owed ones got their report, and nothing else in the record changed."""
    if before is None or after is None:
        return False
    old, new = json.loads(before), json.loads(after)
    was, now = old.pop('quality', {}), new.pop('quality', {})
    return old == new and was.keys() == now.keys() and all(
        now[c] == was[c] or (was[c] is None and isinstance(now[c], str) and HEX64.fullmatch(now[c])) for c in was)


def check(repo, base, head, release=False):
    before, after = (git(repo, 'show', f'{c}:{RECORD}', missing_ok=True) for c in (base, head))
    if release and after is not None:
        need(not owed(json.loads(after)), 'finish these quality runs before the release: ' + ', '.join(owed(json.loads(after))))
    was, now = digest(repo, base), digest(repo, head)
    extra = sorted(row.partition(b'\t')[2].decode(errors='replace') for row in entries(repo, head) if left_out(row))
    need(not extra, 'model or archive files are not kept in the public engine source: ' + ', '.join(extra))
    need(was == now or after != before, 'the engine code changed without a new ' + RECORD)
    if after == before or (was == now and only_paid(before, after)):
        return False
    need(after is not None, RECORD + ' cannot be removed')
    record = json.loads(after)
    need(record.get('schema') == 'rexl3.main-build.v1', RECORD + ' has an unknown schema')
    need(record.get('base_digest') == was, 'this was built on an older main: put the change on top of main and test it again')
    need(record.get('engine_digest') == now, 'this engine code is not the code that was tested')
    lost = sorted(set(owed(json.loads(before or b'{}'))) - set(record.get('quality') or {}))
    need(not lost, RECORD + ' forgets quality runs that are still owed: ' + ', '.join(lost))
    receipts = record.get('receipts')
    need(isinstance(receipts, list) and receipts, RECORD + ' carries no gate receipt')
    commit = record.get('engine_commit')
    need(isinstance(commit, str) and HEX40.fullmatch(commit), RECORD + ' names no full commit')
    for item in receipts:
        need(item.get('build') == item.get('baseline') == 'PASS' and item.get('head') == commit
             and item.get('binary-sha256') == receipts[0].get('binary-sha256'),
             f"the gate receipt of {item.get('choice')} did not pass on this build")
    return was != now


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--repo', type=Path, default=Path('.'))
    p.add_argument('--base', required=True)
    p.add_argument('--head', required=True)
    p.add_argument('--release', action='store_true', help='this is a release: no quality run may still be owed')
    args = p.parse_args(argv)
    try:
        changed = check(args.repo, args.base, args.head, args.release)
    except (Refused, ValueError, KeyError, AttributeError, TypeError) as error:
        print('UPDATE_CHECK_FAILED: ' + str(error), file=sys.stderr)
        return 1
    print('UPDATE_CHECK_OK: ' + ('the engine change is the tested one' if changed else 'no engine change'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
