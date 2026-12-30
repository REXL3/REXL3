#!/usr/bin/env python3
"""Pull-request check for public main: engine code that merges is engine code the gates tested.

  python3 tools/check_update.py --base <main commit> --head <pull request merge commit>

- A change to the engine's files needs a new updates/main.json that was built on the engine main has now.
- That record must name this exact engine code, and every gate receipt in it must have passed on its commit.
- Quality runs it still owes (`quality`: null) stay listed until their report is in, and a release (--release) owes none.
- A profile leaves only through updates/leaving.json: announced there, kept for the notice period, then in no new build.
Two engine changes tested side by side conflict in git, or fail here: the second goes on top of the first and is tested again.
Reads Git objects only: nothing from the pull request is run.
"""
from __future__ import annotations

import argparse
from datetime import date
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
LEAVING = 'updates/leaving.json'
ENTRY = {'runtime_id', 'reason', 'use', 'issue', 'announced', 'announced_after', 'until', 'last_release', 'left', 'urgent'}
NOTICE_DAYS = 30
NAME = re.compile(r'[a-z0-9]+(?:[.-][a-z0-9]+)*')
TAG = re.compile(r'v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)')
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


def owed(record, listed=()):
    """The profiles whose quality suite is not finished: `quality` maps each one to its report's SHA-256, or to null.
    One on the list of profiles that leave owes none."""
    return sorted(choice for choice, report in ((record or {}).get('quality') or {}).items() if report is None and choice not in listed)


def order(tag):
    return tuple(int(part) for part in tag[1:].split('.'))


def leaving(text):
    """The profiles that leave: {profile: its entry}. `text` is updates/leaving.json, or None where there is none.

    runtime_id       the model's folder in an installed version
    reason, issue    why, and the number of the public issue both maintainers agreed in
    use              {profile, runtime_id, why} of the replacement; null when nothing replaces it
    announced        the day of the notice, and `announced_after` the latest release on that day
    until            the first day it may leave: NOTICE_DAYS later or more
    last_release     the last release that holds it, newer than `announced_after`; null until that release is out
    left             the day it left, null while it is only leaving. From then on no build holds it
    urgent           null, or why it left without the notice period
    """
    try:
        data = {'schema': 'rexl3.leaving.v1', 'profiles': {}} if text is None else json.loads(text)
    except ValueError as error:
        raise Refused(f'{LEAVING} is not JSON: {error}') from None
    need(isinstance(data, dict) and data.get('schema') == 'rexl3.leaving.v1' and isinstance(data.get('profiles'), dict), LEAVING + ' has an unknown form')
    for name, item in data['profiles'].items():
        def must(cond, text):
            need(cond, f'{LEAVING}: {name}: {text}')     # noqa: B023  called in this round only
        must(isinstance(item, dict) and item.keys() == ENTRY, 'needs exactly these fields: ' + ', '.join(sorted(ENTRY)))
        use, last, urgent = item['use'], item['last_release'], item['urgent']
        must(use is None or (isinstance(use, dict) and use.keys() == {'profile', 'runtime_id', 'why'}), '`use` needs profile, runtime_id and why, or null')
        for word in (name, item['runtime_id'], *((use['profile'], use['runtime_id']) if use else ())):
            must(isinstance(word, str) and NAME.fullmatch(word), f'not the name of a profile or a model: {word!r}')
        for line in (item['reason'], *((use['why'],) if use else ()), *((urgent,) if urgent is not None else ())):
            must(isinstance(line, str) and 0 < len(line) <= 200 and line.isprintable(), 'a text is one printable line of at most 200 characters')
        for tag in (item['announced_after'], *((last,) if last is not None else ())):
            must(isinstance(tag, str) and TAG.fullmatch(tag), f'not a release: {tag!r}')
        must(type(item['issue']) is int and item['issue'] > 0, '`issue` is the number of the public issue')
        must(not use or use['profile'] not in data['profiles'], 'its replacement is leaving too')
        days = [item[key] for key in ('announced', 'until', 'left') if item[key] is not None or key != 'left']
        must(all(isinstance(day, str) and re.fullmatch(r'\d{4}-\d\d-\d\d', day) for day in days), 'a day looks like 2027-01-31')
        try:
            told, until, *left = map(date.fromisoformat, days)
        except ValueError as error:
            raise Refused(f'{LEAVING}: {name}: {error}') from None
        if urgent is None:
            must((until - told).days >= NOTICE_DAYS, f'`until` must be at least {NOTICE_DAYS} days after `announced`')
            must(not left or left[0] >= until, '`left` is before `until`')
            must(not left or (last and order(last) > order(item['announced_after'])), 'it needs a `last_release` newer than `announced_after` before it leaves')
    return data['profiles']


def check_leaving(repo, base, head, old, new):
    """No profile disappears without its entry, and one that left is in no build. `old` and `new` are the two records."""
    was, now = (leaving(git(repo, 'show', f'{c}:{LEAVING}', missing_ok=True)) for c in (base, head))
    left = {name for name, item in now.items() if item['left']}
    had, has = ({p for own in (r.get('profiles') or {}).values() for p in own} for r in (old, new))
    models = [{row['runtime_id'] for row in r.get('models') or ()} for r in (old, new)]
    if new.get('profiles') is not None:
        need(new['profiles'].keys() == models[1], RECORD + ' must name the profiles of each of its models')
    # A record from before it named profiles stands for all the profiles of its models.
    still = {name for name in left if (name in has if has else now[name]['runtime_id'] in models[1])}
    need(not still, f'{LEAVING} says these have left, but the build still holds them: ' + ', '.join(sorted(still)))
    need(has or not had, RECORD + ' no longer names its profiles')
    lost = had - has - left if had else models[0] - models[1] - {now[name]['runtime_id'] for name in left}
    need(not lost, f'the build drops what {LEAVING} does not show as left: ' + ', '.join(sorted(lost)))
    forgotten = {name for name, item in was.items() if item['left']} - now.keys() - has
    need(not forgotten, f'{LEAVING} must keep the profiles that left: ' + ', '.join(sorted(forgotten)))
    tags = [name for name in map(lambda line: line.rpartition('/')[2], git(repo, 'ls-tree', '--name-only', base, 'releases/').decode().split('\n')) if TAG.fullmatch(name)]
    for name in sorted(now.keys() - was.keys()):
        need(not tags or now[name]['announced_after'] == max(tags, key=order), f'{LEAVING}: {name}: `announced_after` is the latest release, {max(tags, key=order, default="")}')
    for name in sorted(left):
        tag = now[name]['last_release']
        if tag and not (was.get(name) or {}).get('left'):
            manifest = json.loads(git(repo, 'show', f'{head}:releases/{tag}/manifest.json', missing_ok=True) or b'{}')
            need(now[name]['runtime_id'] in {row.get('runtime_id') for row in manifest.get('models') or ()}, f'{LEAVING}: {name}: {tag} does not hold it')
    return now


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
    listed = check_leaving(repo, base, head, json.loads(before or b'{}'), json.loads(after or b'{}'))
    if release and after is not None:
        need(not owed(json.loads(after), listed), 'finish these quality runs before the release: ' + ', '.join(owed(json.loads(after), listed)))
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
    lost = sorted(set(owed(json.loads(before or b'{}'), listed)) - set(record.get('quality') or {}))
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
