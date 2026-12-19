#!/usr/bin/env python3
"""Layer 2 of CONTRIBUTING.md section 10.3: put the protected base's harness over a pull request's checkout.

    python3 -B -E -s base/tools/community_cpu_overlay.py --base base --candidate candidate

Before the CPU build and tests run the pull request's code, this copies from the protected base checkout into the
candidate checkout, overwriting whatever the pull request has there:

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


def absent_fixtures(base):
    """The fixture paths the base lists as absent from the public tree (blank lines and # comments ignored)."""
    listed = Path(base) / ABSENT_LIST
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


def stand_ins(base, candidate):
    """Write an empty file for each listed absent fixture the candidate does not have. Returns the paths written."""
    written = []
    for rel in absent_fixtures(base):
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
    args = parser.parse_args(argv)
    if not Path(args.base).is_dir() or not Path(args.candidate).is_dir():
        print('OVERLAY_REFUSED: --base and --candidate must be directories', file=sys.stderr)
        return 2
    try:
        restored, unchanged = overlay(args.base, args.candidate)
        empty = stand_ins(args.base, args.candidate)
    except (Refused, OSError) as error:
        print('OVERLAY_REFUSED: ' + str(error), file=sys.stderr)
        return 2
    for rel in restored:
        print('restored from base: ' + rel)
    for rel in empty:
        print('empty stand-in for an absent fixture: ' + rel)
    print(f'overlay: {len(restored)} file(s) restored from the protected base, {len(unchanged)} already equal, '
          f'{len(empty)} empty stand-in(s)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
