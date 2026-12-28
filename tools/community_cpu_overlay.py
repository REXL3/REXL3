#!/usr/bin/env python3
"""Layer 2 of CONTRIBUTING.md section 10.3: put the protected base's harness over a pull request's checkout.

    python3 -B -E -s base/tools/community_cpu_overlay.py --base base --candidate candidate \\
        --author LOGIN --skips-out FILE

**An outside pull request.** Before the CPU build and tests run the pull request's code, this copies from the protected
base checkout into the candidate checkout, overwriting whatever the pull request has there:

- the toolchain and build settings: `rust-toolchain.toml`, `rustfmt.toml`, `.cargo/` (so the pull request cannot pick
  its own compiler, formatting rules or build flags for this run);
- every existing test and fixture file of the base (`tests/` and `fixtures/` folders, `testdata/`, `test_*.py`,
  `*_test.py`, `*_test.rs`), including ones the pull request deleted.

New test files the pull request adds are kept: they run alongside the base's. Unit tests inside source files
(`#[cfg(test)]` modules) cannot be separated from the code and are the pull request's own. The intake check (layer 1)
already fails a pull request that edits an existing test or fixture; this overlay makes the CPU run hold even when that
check is ignored. It does not cover the pull request's Cargo manifests, which still decide which crates and test targets
are built; the intake check flags any manifest change for a maintainer to read.

Absent fixtures: a few binary test fixtures are not in the public tree, and some source files read them with
`include_bytes!` at compile time, so their test targets would not build. For each path the base lists in
`tools/community_cpu_absent_fixtures.txt` that is missing from the candidate, an empty file is written in its place,
only so that the code compiles. The tests that read such a fixture are skipped by name
(`tools/community_cpu_skips.txt`).

**A maintainer's pull request** (--author is an owner in the base's CODEOWNERS, the rule the intake check uses) keeps
its own tests, fixtures and settings. An engine update changes them together with the code, so the base's older tests
would not even compile against it. The run prints every file of the base's harness that the pull request changes or
removes, for the other maintainer to read. The two lists above then come from the pull request too.

--skips-out receives the skip list that applies: the base's, or a maintainer's own.

Only regular files are copied. A candidate path that is a symbolic link, or whose parent folder resolves outside the
candidate, is replaced or refused. Exit 0 done, 2 usage or refused path.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import sys

SETTINGS_FILES = ('rust-toolchain.toml', 'rust-toolchain', 'rustfmt.toml', '.rustfmt.toml', 'clippy.toml', '.clippy.toml')
SETTINGS_DIRS = ('.cargo',)
TEST_RE = re.compile(r'(?:^|/)(?:tests|fixtures)/|^testdata/|(?:^|/)test_[^/]*\.py$|(?:^|/)[^/]*_test\.(?:py|rs)$')
SKIP_DIRS = {'.git', 'target'}
ABSENT_LIST = 'tools/community_cpu_absent_fixtures.txt'
SKIP_LIST = 'tools/community_cpu_skips.txt'
CODEOWNERS = '.github/CODEOWNERS'
ABSENT_RE = re.compile(r'^(?:testdata|crates)/(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_-][A-Za-z0-9_.-]*$')


class Refused(Exception):
    pass


def base_files(base):
    """Relative paths of every regular file of the base checkout (no symlinks, no .git, no target)."""
    out = []
    for root, dirs, names in os.walk(base):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not os.path.islink(os.path.join(root, d))]
        for name in names:
            full = os.path.join(root, name)
            if os.path.isfile(full) and not os.path.islink(full):
                out.append(Path(full).relative_to(base).as_posix())
    return sorted(out)


def selected(paths):
    keep = []
    for rel in paths:
        top = rel.split('/', 1)[0]
        if rel in SETTINGS_FILES or top in SETTINGS_DIRS or TEST_RE.search(rel):
            keep.append(rel)
    return keep


def safe_target(candidate, rel):
    """The candidate path for rel, after removing a symlink there; refuse a parent that leaves the candidate."""
    root = Path(candidate).resolve()
    target = Path(candidate) / rel
    parent = target.parent
    current = Path(candidate)
    for part in Path(rel).parent.parts:
        current = current / part
        if current.is_symlink():
            raise Refused(f'{rel}: a parent folder in the pull request is a symbolic link')
        if current.exists() and not current.is_dir():
            current.unlink()
    parent.mkdir(parents=True, exist_ok=True)
    if parent.resolve() != root and root not in parent.resolve().parents:
        raise Refused(f'{rel}: resolves outside the candidate')
    if target.is_symlink() or (target.exists() and not target.is_file()):
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink()
    return target


def overlay(base, candidate):
    """Copy the selected base files over the candidate. Returns (restored, unchanged) relative paths."""
    restored, unchanged = [], []
    for rel in selected(base_files(base)):
        source = Path(base) / rel
        data = source.read_bytes()
        target = safe_target(candidate, rel)
        if target.is_file() and target.read_bytes() == data:
            unchanged.append(rel)
            continue
        target.write_bytes(data)
        os.chmod(target, source.stat().st_mode & 0o777)
        restored.append(rel)
    return restored, unchanged


def owners(codeowners_path):
    """The logins CODEOWNERS names, lower case (as tools/community_intake.py reads them)."""
    path = Path(codeowners_path)
    if not path.is_file() or path.is_symlink():
        return set()
    text = re.sub(r'(?m)#.*$', '', path.read_text(encoding='utf-8'))
    return {login.lower() for login in re.findall(r'@([A-Za-z0-9-]+)\b', text)}


def differing(base, candidate):
    """The base's harness files a pull request changes or removes, as (path, 'changed' or 'removed'). Writes nothing."""
    out = []
    for rel in selected(base_files(base)):
        target = Path(candidate) / rel
        if target.is_symlink() or not target.is_file():
            out.append((rel, 'changed' if target.is_symlink() or target.exists() else 'removed'))
        elif target.read_bytes() != (Path(base) / rel).read_bytes():
            out.append((rel, 'changed'))
    return out


def absent_fixtures(source):
    """The fixture paths `source` lists as absent from the public tree (blank lines and # comments ignored)."""
    listed = Path(source) / ABSENT_LIST
    if not listed.is_file() or listed.is_symlink():
        return []
    out = []
    for line in listed.read_text(encoding='utf-8').splitlines():
        rel = line.strip()
        if not rel or rel.startswith('#'):
            continue
        if not ABSENT_RE.match(rel) or '..' in rel.split('/'):
            raise Refused(f'{ABSENT_LIST}: {rel!r} is not a plain path under testdata/ or crates/')
        out.append(rel)
    return out


def skip_names(source):
    """The test names the skip list of `source` holds."""
    listed = Path(source) / SKIP_LIST
    if not listed.is_file() or listed.is_symlink():
        return []
    names = [line.strip() for line in listed.read_text(encoding='utf-8').splitlines()]
    names = [name for name in names if name and not name.startswith('#')]
    for name in names:
        if not re.fullmatch(r'[A-Za-z0-9_:]+', name):
            raise Refused(f'{SKIP_LIST}: {name!r} is not a test name')
    return names


def stand_ins(source, candidate):
    """Write an empty file for each absent fixture `source` lists and the candidate lacks. Returns the paths written."""
    written = []
    for rel in absent_fixtures(source):
        target = Path(candidate) / rel
        if target.is_file() and not target.is_symlink():
            continue
        target = safe_target(candidate, rel)
        target.write_bytes(b'')
        os.chmod(target, 0o644)
        written.append(rel)
    return written


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--base', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--author', default='', help='login of the pull request author; without it the base\'s harness')
    parser.add_argument('--skips-out', help='write the test names to skip here, one a line')
    args = parser.parse_args(argv)
    if not Path(args.base).is_dir() or not Path(args.candidate).is_dir():
        print('OVERLAY_REFUSED: --base and --candidate must be directories', file=sys.stderr)
        return 2
    maintainer = args.author.lower() in owners(Path(args.base) / CODEOWNERS)
    try:
        if maintainer:
            own, restored, unchanged, lists = differing(args.base, args.candidate), [], [], args.candidate
        else:
            own, lists = [], args.base
            restored, unchanged = overlay(args.base, args.candidate)
        empty = stand_ins(lists, args.candidate)
        if args.skips_out:
            Path(args.skips_out).write_text(''.join(name + '\n' for name in skip_names(lists)), encoding='utf-8')
    except (Refused, OSError) as error:
        print('OVERLAY_REFUSED: ' + str(error), file=sys.stderr)
        return 2
    for rel, how in own:
        print(f'{how} by this pull request: {rel}')
    for rel in restored:
        print('restored from base: ' + rel)
    for rel in empty:
        print('empty stand-in for an absent fixture: ' + rel)
    if maintainer:
        print(f'overlay: a maintainer\'s pull request keeps its own harness: {len(own)} file(s) of the base changed or '
              f'removed, {len(empty)} empty stand-in(s)')
    else:
        print(f'overlay: {len(restored)} file(s) restored from the protected base, {len(unchanged)} already equal, '
              f'{len(empty)} empty stand-in(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
