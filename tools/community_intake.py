#!/usr/bin/env python3
"""Community intake check (CONTRIBUTING.md section 10.3, layers 0, 1 and 3) for pull requests from outside contributors.

Runs from the protected base revision on pull_request_target and never checks out or executes the pull request's code:
the head is read as data only (the pull request's metadata, file list and per-file patches from the GitHub API).
Inputs arrive through environment variables, never inline workflow expressions.

Layer 0 (intake): title, branch, template sections, linked issue for large diffs, maintainer-only paths,
engine and non-engine changes mixed, size and scope labels, and a FLAG for build scripts, procedural-macro crates and
dependency changes (read before anything builds them on maintainer hardware).
Layer 1 (static): change class, foreign licence headers and third-party notices, the no-ported-code attestation, no
edit to an existing test or fixture. A file whose diff is too large for the API to return gets a FLAG for a maintainer
to read, not a FAIL.
Layer 3 (receipt, stage 1 stub): a `REXL3-GATE v2` block, when present, is well formed and names the head commit.
The contributor licence agreement is not checked here: the CLA bot reports it as its own status context (`license/cla`),
which updates when the contributor signs; it binds once the main-guard ruleset requires that context.

A maintainer's pull request (an owner in the base CODEOWNERS) gets the labels and a PASS: the maintainers' own rules apply.
Contributor role (CONTRIBUTING.md section 10.4): trusted testers are outside collaborators on this repository with the
Triage role. GitHub reports their pull requests with `author_association` COLLABORATOR (MEMBER or OWNER for organisation
members), read from the pull request's own API record, which the pull request cannot set. Such an author is exempt from
the two submission limits only, the open pull request limit and the linked issue for large diffs; every other check
here applies unchanged, within the repository rules.
Prints one line per check (`PASS`, `FAIL`, `FLAG` or `NOTE`, the layer, the name, a reason). Exit 0 when nothing
FAILs, 1 on any FAIL, 2 on a usage error. `--labels-out FILE` writes the labels, one per line.

`--import-only` runs one separate check instead (the `community-import-only` context): engine source from outside is
imported into the development repository and never merged here (CONTRIBUTING.md section 10.1), so an outside pull
request that touches an engine path FAILs it by design. Maintainers' pull requests (the engine source updates) and
outside pull requests without engine paths PASS. It enforces only once the `main-guard` ruleset requires it.

Tested updates: once `updates/main.json` is on the base, an outside engine pull request may merge here after a maintainer
added the record of its tested build. It PASSes only when it changes that record AND a maintainer's latest review
approves the exact head. Without that approval a record proves nothing, because anyone can write one in a fork.
The approval does not start this check again: re-run it after approving.
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
import urllib.parse

try:
    from . import check_pr_rules as rules
except ImportError:
    import check_pr_rules as rules

LARGE_LINES = 400
LARGE_FILES = 20
OPEN_PR_LIMIT = 5  # open pull requests per outside author, counting this one (CONTRIBUTING.md section 10.4)
TRUSTED_ASSOCIATIONS = {'COLLABORATOR', 'MEMBER', 'OWNER'}  # GitHub author_association values with the contributor role
TEMPLATE_HEADINGS = ('## Purpose', '## What and why', '## Contributor attestations', '## How it was checked')
ENGINE_PREFIXES = ('crates/', 'testdata/', 'third_party/', '.cargo/')
ENGINE_FILES = {'Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'rustfmt.toml'}
RECORD = 'updates/main.json'  # the record of a tested build; the maintainers write it (tools/check_update.py)
CLOSED_PREFIXES = ('.github/', 'runtimes/templates/', 'releases/', 'updates/')
CLOSED_FILES = {'SOURCE_IDENTITY.json', '.rexl3_commit', 'SOURCE_BUILD.md', 'CHANGELOG.md', 'LICENSE', 'NOTICE',
                'CODEOWNERS'}
SEALED_RE = re.compile(r'^runtimes/[^/]+/[^/]+/(?:v[1-9][0-9]*/|MODEL\.json$|LATEST$)')
TEST_RE = re.compile(r'(?:^|/)(?:tests|fixtures)/|^testdata/|(?:^|/)test_[^/]*\.py$|(?:^|/)[^/]*_test\.(?:py|rs)$')
BUILD_INPUT_RE = re.compile(r'(?:^|/)build\.rs$|(?:^|/)Cargo\.(?:toml|lock)$|^\.cargo/|^rust-toolchain')
PROC_MACRO_RE = re.compile(r'proc[-_]macro')
ISSUE_RE = re.compile(r'(?im)^(?:issue:\s*#[0-9]+\b|.*\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#[0-9]+\b)')
PORTED_RE = re.compile(r'(?im)^\s*-\s*\[[xX]\]\s*No ported code\b')
FOREIGN_LICENCE = (
    ('MIT', re.compile(r'Permission is hereby granted, free of charge|SPDX-License-Identifier:\s*MIT\b')),
    ('Apache-2.0', re.compile(r'Licensed under the Apache License|SPDX-License-Identifier:\s*Apache-2\.0')),
    ('BSD-3-Clause', re.compile(r'Redistribution and use in source and binary forms|SPDX-License-Identifier:\s*BSD-3-Clause')),
    ('OpenMDW-1.1', re.compile(r'OpenMDW License Agreement, version 1\.1|SPDX-License-Identifier:\s*OpenMDW-1\.1\b')),
    ('GPL/LGPL', re.compile(r'GNU (?:Lesser )?General Public License|SPDX-License-Identifier:\s*L?GPL')),
    ('other SPDX', re.compile(r'SPDX-License-Identifier:\s*(?!AGPL-3\.0|MIT\b|Apache-2\.0|BSD-3-Clause|OpenMDW-1\.1\b|L?GPL)\S+')),
    ('copyright notice', re.compile(r'(?i)copyright\s+(?:\(c\)|©)')),
)
ALLOWED_FOREIGN = {'MIT', 'Apache-2.0', 'BSD-3-Clause', 'OpenMDW-1.1', 'copyright notice'}
RECEIPT_FIELDS = {
    'head': re.compile(r'^[0-9a-f]{40}$'), 'submitter': re.compile(r'^[A-Za-z0-9-]{1,39}$'),
    'runtime': re.compile(r'^[A-Za-z0-9][A-Za-z0-9._/-]*$'), 'class': re.compile(r'^[a-z0-9]+(?:-[a-z0-9]+)*$'),
    'arch': re.compile(r'^sm_[0-9]{2,3}$'), 'choice': re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$'),
    'build': re.compile(r'^(PASS|FAIL)$'), 'baseline': re.compile(r'^(PASS|FAIL)$'),
    'gate-version': re.compile(r'^[0-9]+\.[0-9]+\.[0-9]+$'), 'wall-clock': re.compile(r'^[0-9]{1,4}m[0-9]{1,2}s$'),
    'result-sha256': re.compile(r'^[0-9a-f]{64}$'),
}
SIZES = ((10, 'size/xs'), (100, 'size/s'), (400, 'size/m'), (1000, 'size/l'))


def owners(codeowners_path):
    text = Path(codeowners_path).read_text(encoding='utf-8')
    return {login.lower() for login in re.findall(r'@([A-Za-z0-9-]+)\b', re.sub(r'(?m)#.*$', '', text))}


def is_engine(path):
    return path.startswith(ENGINE_PREFIXES) or path in ENGINE_FILES


def is_closed(path):
    return path.startswith(CLOSED_PREFIXES) or path in CLOSED_FILES or bool(SEALED_RE.match(path))


def added_lines(patch):
    return [line[1:] for line in (patch or '').splitlines() if line.startswith('+') and not line.startswith('+++')]


def size_label(changes):
    for limit, label in SIZES:
        if changes < limit:
            return label
    return 'size/xl'


def scope_labels(paths):
    kinds = set()
    for path in paths:
        if is_engine(path):
            kinds.add('scope/engine')
        elif path.startswith('experimental/'):
            kinds.add('scope/experimental')
        elif path.startswith('docs/') or path.endswith('.md'):
            kinds.add('scope/docs')
        elif path.startswith('tools/'):
            kinds.add('scope/tools')
        else:
            kinds.add('scope/other')
    return sorted(kinds)


def parse_receipts(body):
    """Every fenced block whose first line is `REXL3-GATE v2`, as {field: value} plus problems."""
    blocks = []
    for block in re.findall(r'```[^\n]*\n(.*?)```', body or '', re.S):
        lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
        if not lines or lines[0] != 'REXL3-GATE v2':
            continue
        fields, problems = {}, []
        for line in lines[1:]:
            key, sep, value = line.partition(':')
            key, value = key.strip(), value.strip()
            if not sep or key not in RECEIPT_FIELDS:
                problems.append('unknown line: ' + key[:40])
            elif key in fields:
                problems.append('duplicate field: ' + key)
            elif not RECEIPT_FIELDS[key].fullmatch(value):
                problems.append('malformed field: ' + key)
            else:
                fields[key] = value
        missing = sorted(set(RECEIPT_FIELDS) - set(fields))
        if missing:
            problems.append('missing fields: ' + ', '.join(missing))
        blocks.append((fields, problems))
    return blocks


def tested_update(pr, paths, maintainers):
    """Whether a maintainer vouched for this exact head and the record of a tested build in it."""
    if not pr.get('updates_on') or RECORD not in paths:
        return False
    latest = {}  # reviews come oldest first; a comment does not replace an approval
    for review in pr.get('reviews') or []:
        login = str((review.get('user') or {}).get('login') or '').lower()
        if review.get('state') in ('APPROVED', 'CHANGES_REQUESTED', 'DISMISSED'):
            latest[login] = review
    held = any(r['state'] == 'CHANGES_REQUESTED' for login, r in latest.items() if login in maintainers)
    return not held and any(r['state'] == 'APPROVED' and r.get('commit_id') == pr.get('head_sha')
                            for login, r in latest.items() if login in maintainers)


def evaluate(pr, files, maintainers):
    """Pure check. pr: dict with title, head_ref, head_sha, author, body and optionally changed_files, open_prs (the
    author's open pull requests in the repository, this one included) and association (GitHub's author_association).
    files: GitHub PR file objects.

    Returns (results, labels); results are (status, layer, name, reason) with status PASS, FAIL, FLAG or NOTE.
    """
    results = []

    def out(status, layer, name, reason=''):
        results.append((status, layer, name, reason))

    # The files API lists at most 3,000 files; a list shorter than the pull request's own count is incomplete,
    # and every path check below would pass on what it cannot see.
    if pr.get('changed_files') is not None and int(pr['changed_files']) != len(files):
        out('FAIL', 0, 'file-list', f'the API listed {len(files)} of {pr["changed_files"]} changed files; '
            'split the pull request')
    paths = [f['filename'] for f in files]
    every_path = sorted(set(paths) | {f['previous_filename'] for f in files if f.get('previous_filename')})
    changes = sum(int(f.get('additions', 0)) + int(f.get('deletions', 0)) for f in files)
    labels = [size_label(changes)] + scope_labels(every_path)
    build_inputs = sorted(p for p in every_path if BUILD_INPUT_RE.search(p))
    proc_macro = sorted(f['filename'] for f in files if f['filename'].endswith('Cargo.toml')
                        and any(PROC_MACRO_RE.search(line) for line in added_lines(f.get('patch'))))
    if build_inputs or proc_macro:
        labels.append('build-inputs-changed')

    author = str(pr.get('author') or '').lower()
    if author in maintainers:
        out('PASS', 0, 'outside', 'maintainer pull request: the maintainers\' rules apply (CONTRIBUTING.md section 4)')
        return results, sorted(set(labels))

    body = pr.get('body') or ''
    listed = str(pr.get('association') or '').upper() in TRUSTED_ASSOCIATIONS
    # Layer 0: intake
    if listed:
        out('NOTE', 0, 'role', 'contributor role (repository collaborator): exempt from the open pull request limit '
                               'and the linked issue rule only; every other repository rule applies '
                               '(CONTRIBUTING.md section 10.4)')
    problems = rules.title_problems(pr.get('title'))
    out('FAIL' if problems else 'PASS', 0, 'title', '; '.join(problems))
    kind, detail = rules.classify_branch(pr.get('head_ref'))
    if kind != 'engine':
        out('FAIL', 0, 'branch', 'outside pull requests use an engine/<topic> branch' + (f' ({detail})' if kind is None else ''))
    else:
        out('PASS', 0, 'branch', '')
    missing = [h for h in TEMPLATE_HEADINGS if not re.search(r'(?m)^' + re.escape(h) + r'\s*$', body)]
    out('FAIL' if missing else 'PASS', 0, 'template', 'missing sections: ' + ', '.join(missing) if missing else '')
    open_prs = pr.get('open_prs')
    if listed:
        out('PASS', 0, 'open-pr-limit', 'contributor role: exempt')
    elif open_prs is None:
        out('NOTE', 0, 'open-pr-limit', 'not counted')
    elif int(open_prs) > OPEN_PR_LIMIT:
        out('FAIL', 0, 'open-pr-limit',
            f'{open_prs} open pull requests by this author; at most {OPEN_PR_LIMIT} at a time (CONTRIBUTING.md section 10.4)')
    else:
        out('PASS', 0, 'open-pr-limit', f'{open_prs} of {OPEN_PR_LIMIT}')
    if listed:
        out('PASS', 0, 'linked-issue', 'contributor role: exempt')
    elif changes > LARGE_LINES or len(files) > LARGE_FILES:
        linked = ISSUE_RE.search(body) is not None
        out('PASS' if linked else 'FAIL', 0, 'linked-issue',
            '' if linked else f'{changes} changed lines in {len(files)} files: link the issue (`Issue: #N`)')
    else:
        out('PASS', 0, 'linked-issue', 'not required for this size')
    vouched = tested_update(pr, paths, maintainers)
    closed = [p for p in every_path if is_closed(p) and not (vouched and p == RECORD)]
    out('FAIL' if closed else 'PASS', 0, 'closed-paths',
        'maintainer-only paths: ' + ', '.join(closed) if closed else '')
    engine = [p for p in every_path if is_engine(p)]
    mixed = engine and len(engine) != len([p for p in every_path if not (vouched and p == RECORD)])
    out('FAIL' if mixed else 'PASS', 0, 'split',
        'engine source and other paths in one pull request: split them (CONTRIBUTING.md section 10.1)' if mixed else '')
    if build_inputs or proc_macro:
        out('FLAG', 0, 'build-inputs', 'a maintainer reads these before any build on maintainer hardware: '
            + ', '.join(sorted(set(build_inputs) | set(proc_macro))))
    out('NOTE', 0, 'labels', ' '.join(sorted(set(labels))))

    # Layer 1: static
    out('NOTE', 1, 'class', ' '.join(scope_labels(every_path)).replace('scope/', ''))
    tests_changed = sorted(f.get('previous_filename') or f['filename'] for f in files
                           if f.get('status') in ('modified', 'removed', 'renamed', 'changed')
                           and TEST_RE.search(f.get('previous_filename') or f['filename']))
    pure_test = (str(pr.get('title') or '').startswith('TEST:') and bool(every_path)
                 and all(TEST_RE.search(p) or p.startswith('changes/unreleased/') for p in every_path))
    if tests_changed and pure_test:
        out('FLAG', 1, 'existing-tests', 'a TEST pull request that changes existing tests or fixtures: a maintainer '
            'reviews the test change itself; the CPU check (layer 2) still runs the base\'s versions: '
            + ', '.join(tests_changed))
    else:
        out('FAIL' if tests_changed else 'PASS', 1, 'existing-tests',
            'changes existing tests or fixtures; put that in its own TEST pull request that changes only tests: '
            + ', '.join(tests_changed) if tests_changed else '')
    # The files API omits `patch` for a file whose diff is too large to return (and for binary files, which report
    # no added lines); there is no other marker. A text file with added lines and no patch is that case: its licence
    # headers are a maintainer's read (FLAG). Any other shape of patch or line count is unexpected and FAILs.
    too_large, malformed, foreign, disallowed = [], [], set(), []
    for f in files:
        if f.get('status') == 'removed':
            continue
        patch, additions = f.get('patch'), f.get('additions')
        if type(additions) is not int or additions < 0 or not (patch is None or isinstance(patch, str)):
            malformed.append(f['filename'])
            continue
        if patch is None and additions > 0:
            too_large.append(f['filename'])
            continue
        text = '\n'.join(added_lines(patch))
        for name, rx in FOREIGN_LICENCE:
            if rx.search(text):
                foreign.add(f['filename'])
                if name not in ALLOWED_FOREIGN:
                    disallowed.append(f'{f["filename"]} ({name})')
    third_party = sorted(p for p in paths if p.startswith('third_party/'))
    notices = 'THIRD_PARTY_NOTICES.md' in paths
    licence_fail = []
    if malformed:
        licence_fail.append('unexpected patch or line count from the API: ' + ', '.join(sorted(malformed)))
    if disallowed:
        licence_fail.append('licence not accepted for ported code (MIT, Apache-2.0, BSD-3-Clause, OpenMDW-1.1 only): '
                            + ', '.join(sorted(disallowed)))
    if licence_fail:
        out('FAIL', 1, 'licence-headers', '; '.join(licence_fail))
    elif not too_large:
        out('PASS', 1, 'licence-headers', '')
    if too_large:
        out('FLAG', 1, 'licence-headers', 'the API returns no patch for these files (diff too large), so they were not '
            'scanned for licence headers or third-party material; a maintainer reads them: ' + ', '.join(sorted(too_large)))
    need_notice = sorted(foreign | set(third_party))
    out('FAIL' if need_notice and not notices else 'PASS', 1, 'third-party-notices',
        'third-party material without a THIRD_PARTY_NOTICES.md change: ' + ', '.join(need_notice)
        if need_notice and not notices else '')
    attest = []
    if not PORTED_RE.search(body):
        attest.append('the `No ported code` line is not ticked')
    out('FAIL' if attest else 'PASS', 1, 'attestation', '; '.join(attest))

    # Layer 3: receipt (stage 1 stub: optional, validated when present, never a pass for a supported profile)
    receipts = parse_receipts(body)
    if not receipts:
        out('NOTE', 3, 'receipt', 'none; optional community evidence in this stage')
    for fields, problems in receipts:
        if fields.get('head') and fields['head'] != pr.get('head_sha'):
            problems.append('head is not this pull request\'s head commit')
        if fields.get('submitter') and fields['submitter'].lower() != author:
            problems.append('submitter is not the pull request author')
        out('FAIL' if problems else 'PASS', 3, 'receipt', '; '.join(problems) if problems else
            'well formed and bound to this head; community evidence only')
    return results, sorted(set(labels))


def import_only(pr, files, maintainers):
    """The import-only rule (CONTRIBUTING.md section 10.1). Returns (status, reason), status PASS or FAIL."""
    if pr.get('changed_files') is not None and int(pr['changed_files']) != len(files):
        return 'FAIL', f'the API listed {len(files)} of {pr["changed_files"]} changed files; split the pull request'
    if str(pr.get('author') or '').lower() in maintainers:
        return 'PASS', 'maintainer pull request'
    every_path = {f['filename'] for f in files} | {f['previous_filename'] for f in files if f.get('previous_filename')}
    engine = sorted(p for p in every_path if is_engine(p))
    if engine and tested_update(pr, {f['filename'] for f in files}, maintainers):
        return 'PASS', 'tested update: a maintainer added its record and approved this exact head'
    if engine:
        shown = ', '.join(engine[:10]) + (f' and {len(engine) - 10} more' if len(engine) > 10 else '')
        return 'FAIL', ('expected for engine source from outside: a maintainer imports it into the development '
                        'repository with your credit and closes this pull request as imported; it is never merged '
                        'here (CONTRIBUTING.md section 10.1). Engine paths: ' + shown)
    return 'PASS', 'no engine source'


def api_json(path, token):
    return json.loads(rules.api(path, token).decode('utf-8'))


def fetch_reviews(repo, number, token):
    reviews, page = [], 1
    while True:
        batch = api_json(f'/repos/{repo}/pulls/{number}/reviews?per_page=100&page={page}', token)
        reviews.extend(batch)
        if len(batch) < 100:
            return reviews
        page += 1


def fetch(repo, number, token):
    meta = api_json(f'/repos/{repo}/pulls/{number}', token)
    files = rules.changed_files(repo, number, token)
    author = meta['user']['login']
    query = urllib.parse.quote(f'repo:{repo} is:pr is:open author:{author}')
    open_prs = api_json(f'/search/issues?q={query}&per_page=1', token).get('total_count')
    pr = {'title': meta['title'], 'head_ref': meta['head']['ref'], 'head_sha': meta['head']['sha'],
          'author': author, 'body': meta.get('body') or '', 'changed_files': meta.get('changed_files'),
          'open_prs': open_prs if isinstance(open_prs, int) else None, 'association': meta.get('author_association'),
          'updates_on': (Path(__file__).resolve().parents[1] / RECORD).is_file()}
    if pr['updates_on'] and any(f['filename'] == RECORD for f in files):
        pr['reviews'] = fetch_reviews(repo, number, token)
    return pr, files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--codeowners', default=os.environ.get('REXL3_CODEOWNERS'))
    parser.add_argument('--labels-out')
    parser.add_argument('--import-only', action='store_true', help='run only the import-only rule')
    args = parser.parse_args(argv)
    repo, number, token = os.environ.get('REXL3_REPO'), os.environ.get('REXL3_PR_NUMBER'), os.environ.get('GH_TOKEN')
    if not (repo and number and number.isdigit() and token and args.codeowners):
        print('usage: REXL3_REPO, REXL3_PR_NUMBER, GH_TOKEN and --codeowners (or REXL3_CODEOWNERS) are required',
              file=sys.stderr)
        return 2
    try:
        pr, files = fetch(repo, int(number), token)
        if args.import_only:
            status, reason = import_only(pr, files, owners(args.codeowners))
            print(f'{status} import-only: {reason}')
            return 1 if status == 'FAIL' else 0
        results, labels = evaluate(pr, files, owners(args.codeowners))
    except (ValueError, KeyError, TypeError, OSError) as error:
        print('FAIL internal: ' + str(error))
        return 1
    for status, layer, name, reason in results:
        print(f'{status} layer{layer} {name}' + (f': {reason}' if reason else ''))
    if args.labels_out:
        Path(args.labels_out).write_text(''.join(label + '\n' for label in labels))
    return 1 if any(r[0] == 'FAIL' for r in results) else 0


if __name__ == '__main__':
    sys.exit(main())
