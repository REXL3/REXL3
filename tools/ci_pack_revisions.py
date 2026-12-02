#!/usr/bin/env python3
"""Check that every pack revision a runtime pins still resolves on Hugging Face, with its locked files.

    python3 tools/ci_pack_revisions.py [--root PATH] [--successors PATH]

A sealed runtime downloads each pack with `hf download <repo> <file> --revision <pin>`. When a pack repository's
history is rewritten, the pinned commit stops existing and every fresh install of that runtime fails, although the
files may be unchanged (REXL3/REXL3#128). This check finds that before a user does.

What it reads: every `runtimes/**/model.lock.json` under --root (schema `rexl3.model-lock.v1`: `packs.<role>.repo`,
`.revision`, `.files.<name>.{bytes,sha256}`). Each distinct (repo, revision) is fetched once, anonymously, from
`https://huggingface.co/api/models/<repo>/revision/<revision>?blobs=true`, which lists every file at that commit with
its size and, for files stored in LFS, its SHA-256. Anonymous on purpose: the launcher downloads without a token
unless the user sets one, so a pin that only an authenticated client can see is broken for most installs.

For each pin:

- the revision must resolve (HTTP 200) and the commit the Hub reports must equal the pin;
- every locked file must be listed at that commit with the locked size, and with the locked SHA-256 where the Hub
  reports one (LFS files: the model shards and other large files). Small files kept in plain Git have no SHA-256 in
  the listing, so only their size is compared; the launcher still hashes every byte it downloads.
- a gated repository is still checked this way (its file listing is public); the line notes that downloading it
  needs an accepted licence and a token.

A pin that a reviewed successor record covers (--successors, schema `rexl3.pack-revision-successors.v1`) is a sealed
pin that can no longer change, whose files the maintainers found byte-identical at a later revision. It passes as
SUPERSEDED only while that record holds: the pinned revision is still gone, and every file each lock names is
present at the successor with the locked size and SHA-256 under the same rule. A record that no lock uses, or whose
revision resolves again, is stale and fails.

Output: one line per pin (`PASS`, `SUPERSEDED`, `FAIL <problem>`, `UNCHECKED <reason>`), each naming the runtime
trees and roles that pin it, then a summary line. Exit 0 when every pin passes or is superseded; 1 when any pin
fails or could not be checked (a network failure is never reported as a missing revision); 2 on a usage error or an
unreadable lock or successor file.

Standard library only. Tests inject the HTTP layer and make no network calls.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ENDPOINT = 'https://huggingface.co'
LOCK_SCHEMA = 'rexl3.model-lock.v1'
SUCCESSOR_SCHEMA = 'rexl3.pack-revision-successors.v1'
SUCCESSOR_KEYS = {'repo', 'revision', 'successor', 'reason', 'reference'}
FULL_SHA = re.compile(r'^[0-9a-f]{40}$')
REPO_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$')
SHA256 = re.compile(r'^[0-9a-f]{64}$')
ATTEMPTS = 3
TIMEOUT_SECONDS = 60
RETRY_STATUSES = {408, 429, 500, 502, 503, 504}
USER_AGENT = 'rexl3-pack-revision-check/1'


class UsageError(Exception):
    pass


def http_get(url):
    """(status, parsed JSON or None, reason) for one GET; status 0 when no HTTP answer arrived."""
    request = urllib.request.Request(url, headers={'Accept': 'application/json', 'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, json.loads(response.read().decode('utf-8')), ''
    except urllib.error.HTTPError as error:
        return error.code, None, 'HTTP ' + str(error.code)
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return 0, None, type(error).__name__
    except ValueError:
        return 0, None, 'response is not JSON'


def fetch_revision(repo, revision, get=http_get, sleep=time.sleep):
    """(status, info, reason): retries only answers that say nothing about the revision (timeouts, 429, 5xx)."""
    url = (ENDPOINT + '/api/models/' + urllib.parse.quote(repo, safe='/') + '/revision/'
           + urllib.parse.quote(revision, safe='') + '?blobs=true')
    status, info, reason = 0, None, 'not attempted'
    for attempt in range(ATTEMPTS):
        status, info, reason = get(url)
        if status != 0 and status not in RETRY_STATUSES:
            break
        if attempt + 1 < ATTEMPTS:
            sleep(2 ** (attempt + 1))
    return status, info, reason


def load_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise UsageError(str(path) + ': ' + type(error).__name__) from error


def collect_pins(root):
    """{(repo, revision): [(tree, role, files)]} for every model.lock.json under root/runtimes, sorted by path."""
    root = Path(root)
    runtimes = root / 'runtimes'
    if not runtimes.is_dir():
        raise UsageError(str(runtimes) + ' is not a directory')
    pins = {}
    for path in sorted(runtimes.glob('**/model.lock.json')):
        tree = path.parent.relative_to(root).as_posix()
        lock = load_json(path)
        if not isinstance(lock, dict) or lock.get('schema') != LOCK_SCHEMA or not isinstance(lock.get('packs'), dict):
            raise UsageError(tree + '/model.lock.json: not a ' + LOCK_SCHEMA + ' lock')
        for role, pack in sorted(lock['packs'].items()):
            where = tree + ' role ' + role
            if not isinstance(pack, dict):
                raise UsageError(where + ': pack record is not an object')
            repo, revision, files = pack.get('repo'), pack.get('revision'), pack.get('files')
            if not isinstance(repo, str) or not REPO_ID.match(repo):
                raise UsageError(where + ': repo is not <owner>/<name>')
            if not isinstance(revision, str) or not revision:
                raise UsageError(where + ': revision is missing')
            if not isinstance(files, dict) or not files:
                raise UsageError(where + ': files is empty')
            for name, item in files.items():
                if (not isinstance(item, dict) or not isinstance(item.get('bytes'), int) or isinstance(item.get('bytes'), bool)
                        or not isinstance(item.get('sha256'), str) or not SHA256.match(item['sha256'])):
                    raise UsageError(where + ': file ' + str(name) + ' has no bytes and sha256')
            pins.setdefault((repo, revision), []).append((tree, role, files))
    if not pins:
        raise UsageError('no runtimes/**/model.lock.json under ' + str(root))
    return pins


def load_successors(path):
    """{(repo, revision): record} from a reviewed successor file; None path means no records."""
    if path is None:
        return {}
    data = load_json(path)
    if not isinstance(data, dict) or data.get('schema') != SUCCESSOR_SCHEMA or not isinstance(data.get('successors'), list):
        raise UsageError(str(path) + ': not a ' + SUCCESSOR_SCHEMA + ' file')
    records = {}
    for index, record in enumerate(data['successors']):
        where = str(path) + ' successors[' + str(index) + ']'
        if not isinstance(record, dict) or set(record) != SUCCESSOR_KEYS:
            raise UsageError(where + ': keys must be exactly ' + ', '.join(sorted(SUCCESSOR_KEYS)))
        if not REPO_ID.match(str(record['repo'])):
            raise UsageError(where + ': repo is not <owner>/<name>')
        for key in ('revision', 'successor'):
            if not isinstance(record[key], str) or not FULL_SHA.match(record[key]):
                raise UsageError(where + ': ' + key + ' is not a full 40-hex commit')
        if record['revision'] == record['successor']:
            raise UsageError(where + ': successor equals revision')
        for key in ('reason', 'reference'):
            if not isinstance(record[key], str) or not record[key].strip():
                raise UsageError(where + ': ' + key + ' is empty')
        key = (record['repo'], record['revision'])
        if key in records:
            raise UsageError(where + ': duplicate record for ' + key[0] + '@' + key[1])
        records[key] = record
    return records


def users_text(users):
    return ', '.join(tree + ':' + role for tree, role, _ in users)


def describe(repo, revision, users):
    return 'repo=' + repo + ' revision=' + revision + ' runtimes=' + users_text(users)


def compare_files(info, users):
    """(problems, hashed, sized): locked files missing or different in a revision listing."""
    listing = {}
    for sibling in info.get('siblings') or []:
        if isinstance(sibling, dict) and isinstance(sibling.get('rfilename'), str):
            listing[sibling['rfilename']] = sibling
    problems, hashed, sized = [], set(), set()
    for tree, role, files in users:
        for name, item in sorted(files.items()):
            entry = listing.get(name)
            if entry is None:
                problems.append('file-missing ' + tree + ':' + role + ' file=' + name)
                continue
            if entry.get('size') != item['bytes']:
                problems.append('file-size ' + tree + ':' + role + ' file=' + name + ' locked=' + str(item['bytes'])
                                + ' hub=' + str(entry.get('size')))
                continue
            lfs = entry.get('lfs')
            if isinstance(lfs, dict) and isinstance(lfs.get('sha256'), str):
                if lfs['sha256'] != item['sha256']:
                    problems.append('file-sha256 ' + tree + ':' + role + ' file=' + name)
                    continue
                hashed.add(name)
            else:
                sized.add(name)
    return problems, hashed, sized


def resolve(repo, revision, get, sleep):
    """('ok', info, '') | ('gone', None, reason) | ('invisible', None, reason) | ('unchecked', None, reason) | ('fail', ...)."""
    if not FULL_SHA.match(revision):
        return 'fail', None, 'pin is not a full 40-hex commit, so it can move'
    status, info, reason = fetch_revision(repo, revision, get, sleep)
    if status == 200 and isinstance(info, dict):
        if info.get('sha') != revision:
            return 'fail', None, 'the Hub answered for commit ' + str(info.get('sha')) + ', not the pin'
        return 'ok', info, ''
    if status == 404:
        return 'gone', None, 'HTTP 404: the revision is not in the repository'
    if status in (401, 403):
        return 'invisible', None, ('HTTP ' + str(status) + ': the repository is not visible anonymously (private, '
                                   'deleted or renamed without a redirect), so an install without a token cannot fetch it')
    if status == 200:
        return 'unchecked', None, 'HTTP 200 without a revision record'
    return 'unchecked', None, (reason or 'no answer') + ' after ' + str(ATTEMPTS) + ' attempts'


def gated_note(info):
    return '; gated: downloading needs an accepted licence and HF_TOKEN' if info.get('gated') else ''


def check(root, successors_path=None, get=http_get, sleep=time.sleep, out=print):
    """Print one line per pin and a summary; return the exit status."""
    pins = collect_pins(root)
    successors = load_successors(successors_path)
    failures = unchecked = 0
    used = set()
    for (repo, revision), users in sorted(pins.items()):
        record = successors.get((repo, revision))
        if record is not None:
            used.add((repo, revision))
        state, info, reason = resolve(repo, revision, get, sleep)
        head = describe(repo, revision, users)
        if state == 'ok':
            problems, hashed, sized = compare_files(info, users)
            if problems:
                failures += 1
                out('FAIL locked-files ' + head + ': ' + '; '.join(problems))
            elif record is not None:
                failures += 1
                out('FAIL stale-successor ' + head + ': the revision resolves again; remove its record from '
                    + str(successors_path))
            else:
                out('PASS ' + head + ' (' + str(len(hashed)) + ' files by size and sha256, ' + str(len(sized))
                    + ' by size' + gated_note(info) + ')')
            continue
        if state == 'gone' and record is not None:
            successor = record['successor']
            s_state, s_info, s_reason = resolve(repo, successor, get, sleep)
            if s_state == 'ok':
                problems, hashed, sized = compare_files(s_info, users)
                if not problems:
                    out('SUPERSEDED ' + head + ' successor=' + successor + ' (' + str(len(hashed))
                        + ' files by size and sha256, ' + str(len(sized)) + ' by size; ' + record['reference'] + ')')
                    continue
                failures += 1
                out('FAIL successor-files ' + head + ' successor=' + successor + ': ' + '; '.join(problems))
            elif s_state == 'unchecked':
                unchecked += 1
                out('UNCHECKED ' + head + ' successor=' + successor + ': ' + s_reason)
            else:
                failures += 1
                out('FAIL successor-' + s_state + ' ' + head + ' successor=' + successor + ': ' + s_reason)
            continue
        if state == 'unchecked':
            unchecked += 1
            out('UNCHECKED ' + head + ': ' + reason)
            continue
        failures += 1
        label = {'gone': 'revision-gone', 'invisible': 'repo-not-visible'}.get(state, 'pin')
        out('FAIL ' + label + ' ' + head + ': ' + reason)
    for key in sorted(set(successors) - used):
        failures += 1
        out('FAIL stale-successor repo=' + key[0] + ' revision=' + key[1] + ': no model.lock.json pins it; remove its '
            'record from ' + str(successors_path))
    runtimes = len({tree for users in pins.values() for tree, _, _ in users})
    scope = str(len(pins)) + ' pinned revisions in ' + str(runtimes) + ' runtime trees'
    if failures or unchecked:
        out('FAIL pack-revisions: ' + str(failures) + ' failed, ' + str(unchecked) + ' not checked, of ' + scope)
        return 1
    out('PASS pack-revisions: ' + scope)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--root', default='.', help='repository checkout holding runtimes/ (default: .)')
    parser.add_argument('--successors', default=None,
                        help='reviewed ' + SUCCESSOR_SCHEMA + ' file for sealed pins whose revision is gone')
    options = parser.parse_args(argv)
    try:
        return check(options.root, options.successors)
    except UsageError as error:
        print('USAGE pack-revisions: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
