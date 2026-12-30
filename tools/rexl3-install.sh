#!/usr/bin/env bash
# rexl3-install.sh: install one released REXL3 recipe with no GitHub login.
#
#   bash rexl3-install.sh --tag vX.Y.Z --runtime-id <runtime-id> [--dest DIR]
#
# Everything comes from the public production repository over plain HTTPS (curl; no gh, no token):
#   1. releases/<tag>/manifest.json at the tag: the recipe's version and its approval's SHA-256;
#
# A release whose manifest carries a `runtime_assets` record (v0.1.5 and later) publishes one
# rexl3-runtimes-<tag>.tar.gz holding every model's approval and bundle, instead of loose per-model
# files. The installer then downloads that single archive, checks it against the manifest (the exact
# name for the tag, its size and its SHA-256), and takes only this runtime's approval and bundle out of
# it, after checking every member in the archive (plain files only, no directories or links, names bound
# to the release's asset alphabet, no duplicates, each member size-capped). The archive itself is then
# deleted, so DIR.release holds the same three files for either layout.
#
#   2. the approval record, checked against that SHA-256 before any field of it is used;
#   3. the bundle, checked against the approval (size and SHA-256) before anything is extracted;
#   4. each engine binary the approval names, checked (size and SHA-256) before it is made executable;
#   5. the bundle is extracted into a staging directory with every member checked against the approval
#      (no links, no traversal, no duplicates, no special files, exact modes and digests), the binaries
#      are placed at their paths with mode 0755, and only then is the staging directory renamed to DIR.
# Any mismatch stops the script with a non-zero exit and removes everything it downloaded; nothing it
# downloaded is executed. DIR (default ~/rexl3/<tag>/<runtime-id>) must not exist. The approval, the
# manifest and the bundle archive are kept in DIR.release/ for updates, rollback and bug reports.
#
# Requires bash, curl, Python 3.11+ and coreutils (Ubuntu 24.04 has them). Run it as your normal user:
# it never uses sudo. It refuses a host that is not Linux, and, before any large download, a host whose
# machine type (uname -m) differs from the one the engine binaries are built for (the -linux-<arch>-
# part of their asset names). The GPU, driver and packages are checked by the bundle's doctor.
# Read it before you run it, and check its SHA-256 against the release notes ("Assets and checksums").
#
# Exit codes: 0 installed; 2 usage; 3 a missing tool, an existing destination or an unsupported host;
# 4 a download failed;
# 5 a check failed (hash, size, record or archive member).
#
# --mirror URL (an https:// or file:// directory) replaces both sources: the release manifest is read from
# URL/manifest.json and every asset from URL/<asset name>. The mirror then supplies the root of trust (its
# manifest), so the script says so; use it only for a mirror you control, or for tests.
set -euo pipefail
umask 022

PROG=rexl3-install
# Hard download cap for the unified runtime_assets tarball (the same number the verifier enforces).
MAX_RUNTIMES_BYTES=268435456
TAG=''
RUNTIME_ID=''
DEST=''
WORK=''
STAGE=''
MIRROR=''
DONE=0

say() { printf '%s: %s\n' "$PROG" "$*"; }
die() { local code=$1; shift; printf '%s: %s\n' "$PROG" "$*" >&2; exit "$code"; }

usage() {
    cat <<'EOF'
usage: bash rexl3-install.sh --tag vX.Y.Z --runtime-id <runtime-id> [--dest DIR] [--mirror URL]

Downloads the approval, bundle and engine binaries of one recipe from the public
REXL3/REXL3 release <tag> over HTTPS (from one runtime tarball when the release
publishes them together), verifies each one against the approval before
it is used, and installs the recipe into DIR (default ~/rexl3/<tag>/<runtime-id>).
No GitHub login is needed. The runtime ids are in the README's model table.
--mirror URL reads URL/manifest.json and URL/<asset> instead (https:// or file://);
the mirror's manifest is then the root of trust.
EOF
}

cleanup() {
    if [ "$DONE" != 1 ]; then
        [ -n "$WORK" ] && rm -rf -- "$WORK"
        [ -n "$STAGE" ] && rm -rf -- "$STAGE"
    fi
    return 0
}
trap cleanup EXIT
trap 'exit 130' INT TERM

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --tag) [ $# -ge 2 ] || die 2 'USAGE: --tag needs a value'; TAG=$2; shift 2 ;;
            --runtime-id) [ $# -ge 2 ] || die 2 'USAGE: --runtime-id needs a value'; RUNTIME_ID=$2; shift 2 ;;
            --dest) [ $# -ge 2 ] || die 2 'USAGE: --dest needs a value'; DEST=$2; shift 2 ;;
            --mirror) [ $# -ge 2 ] || die 2 'USAGE: --mirror needs a value'; MIRROR=$2; shift 2 ;;
            -h|--help) usage; exit 0 ;;
            *) usage >&2; die 2 "USAGE: unknown argument: $1" ;;
        esac
    done
    if [ -z "$TAG" ] || [ -z "$RUNTIME_ID" ]; then
        usage >&2
        die 2 'USAGE: --tag and --runtime-id are required'
    fi
    [[ "$TAG" =~ ^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$ ]] \
        || die 2 "USAGE: --tag must be an exact release tag such as v0.1.3, not '$TAG'"
    [[ "$RUNTIME_ID" =~ ^[a-z0-9]+([.-][a-z0-9]+)*$ && ${#RUNTIME_ID} -le 128 ]] \
        || die 2 "USAGE: --runtime-id must be a runtime id from the release (lowercase letters, digits, . and -)"
    [ -n "$DEST" ] || DEST="$HOME/rexl3/$TAG/$RUNTIME_ID"
    case "$DEST" in
        /*) ;;
        *) DEST="$PWD/$DEST" ;;
    esac
    DEST=${DEST%/}
    [[ -n "$DEST" && "$DEST" != / ]] || die 2 'USAGE: --dest must name a new directory'
}

preflight() {
    [ "$(id -u)" != 0 ] || die 3 'RUN_AS_NORMAL_USER: run the installer as your normal user, not as root or with sudo'
    local os
    os=$(uname -s)
    [ "$os" = Linux ] || die 3 "UNSUPPORTED_HOST: REXL3 releases run on Linux (Ubuntu 24.04); this host is $os"
    command -v curl >/dev/null 2>&1 || die 3 'MISSING_TOOL: curl is required (sudo apt-get install curl)'
    command -v python3 >/dev/null 2>&1 || die 3 'MISSING_TOOL: python3 3.11 or later is required'
    python3 -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' \
        || die 3 'MISSING_TOOL: python3 3.11 or later is required'
    if [ -e "$DEST" ] || [ -L "$DEST" ] || [ -e "$DEST.release" ] || [ -L "$DEST.release" ]; then
        die 3 "DESTINATION_EXISTS: $DEST or $DEST.release already exists; install each version into a new directory (--dest)"
    fi
    mkdir -p -- "$(dirname -- "$DEST")"
    WORK=$(mktemp -d "$(dirname -- "$DEST")/.rexl3-install.XXXXXXXX")
    STAGE="$WORK/stage"
}

RELEASE_URL=''
MANIFEST_URL=''
PROTO='=https'

sources() {
    RELEASE_URL="https://github.com/REXL3/REXL3/releases/download/$TAG"
    MANIFEST_URL="https://raw.githubusercontent.com/REXL3/REXL3/$TAG/releases/$TAG/manifest.json"
    if [ -n "$MIRROR" ]; then
        case "$MIRROR" in
            https://?*|file:///?*) ;;
            *) die 2 'USAGE: --mirror must be an https:// or file:/// URL' ;;
        esac
        RELEASE_URL=${MIRROR%/}
        MANIFEST_URL="$RELEASE_URL/manifest.json"
        PROTO='=https,file'
        say "MIRROR: the release manifest and every asset come from $RELEASE_URL, so that mirror is the root of trust"
    fi
}

# fetch URL OUTPUT MAX_BYTES MAX_SECONDS: one plain HTTPS download, no login, size-capped.
fetch() {
    say "downloading ${1##*/} ..."
    curl --fail --silent --show-error --location --proto "$PROTO" --proto-redir '=https' \
        --connect-timeout 20 --retry 3 --max-time "$4" --max-filesize "$3" \
        --output "$2" -- "$1" || die 4 "DOWNLOAD_FAILED: $1 (check the tag and runtime id, and your network)"
}

# host_matches_binaries: every engine binary whose asset name says -linux-<arch>-sm<N> must match uname -m.
host_matches_binaries() {
    local machine asset _sha _bytes path
    machine=$(uname -m)
    while IFS=$'\t' read -r asset _sha _bytes path; do
        [ "$asset" != bundle ] || continue
        if [[ "$asset" =~ -linux-([A-Za-z0-9_]+)-sm[0-9]+$ ]] && [ "${BASH_REMATCH[1]}" != "$machine" ]; then
            die 3 "UNSUPPORTED_HOST: the engine binary $path ($asset) is built for ${BASH_REMATCH[1]}; this host is $machine. Nothing was downloaded past the approval"
        fi
    done < "$WORK/assets.tsv"
    say "HOST_OK $(uname -s) $machine"
}

# check KIND ...: the verifier below, run with an isolated interpreter (no site, no cwd on the path).
check() { python3 -I -B - "$@" <<'PY'
import hashlib, json, re, shutil, sys, tarfile
from pathlib import Path, PurePosixPath

HEX64 = re.compile(r'[0-9a-f]{64}')
ASSET = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')
ENGINE_PATHS = {'bin/rexl3-serve', 'bin/rexl3-cluster'}
# Every released approval (v0.1.0 to v0.1.3) is schema v2 and lists its bundle members. Schema v1 is
# refused: a v1 approval need not carry the member list the extract step checks every file against.
# An update between releases carries the same bundle and binary records under its own schema name.
SCHEMAS = ('rexl3.profile-approval.v2', 'rexl3.update-approval.v1')
REQUIRED = {'launch.sh', 'release.lock.json', 'profile.json', 'model.lock.json'}


class Refused(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise Refused(msg)


def digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise Refused(f'unreadable JSON {Path(path).name}: {error}')


def record_ok(record, what):
    need(isinstance(record, dict), what + ' record is missing')
    need(isinstance(record.get('sha256'), str) and HEX64.fullmatch(record['sha256']), what + ' has an invalid sha256')
    need(type(record.get('bytes')) is int and record['bytes'] > 0, what + ' has an invalid size')


def file_matches(path, record, what):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), what + ' is missing')
    size = path.stat().st_size
    need(size == record['bytes'], f"{what} size mismatch: {size} bytes, the approval says {record['bytes']}")
    have = digest(path)
    need(have == record['sha256'], f"{what} SHA-256 mismatch: {have}, the approval says {record['sha256']}")


def engine_of(approval):
    engine = approval.get('engine_binaries')
    if engine is None:
        return {}
    need(isinstance(engine, dict) and engine and set(engine) <= ENGINE_PATHS,
         'engine_binaries names a path other than bin/rexl3-serve or bin/rexl3-cluster')
    assets = set()
    for path, item in engine.items():
        record_ok(item, 'engine binary ' + path)
        asset = item.get('asset')
        need(isinstance(asset, str) and ASSET.fullmatch(asset) and len(asset) <= 200, 'unsafe engine asset name: ' + repr(asset))
        need(item.get('mode') == 0o755, 'engine binary mode must be 0755: ' + path)
        need(asset not in assets, 'engine assets must be distinct')
        assets.add(asset)
    return engine


def pick(data, runtime_id, tag):
    """The manifest row for one runtime: its version and its approval's SHA-256."""
    need(isinstance(data, dict) and data.get('version') == tag, 'the manifest is not the manifest of ' + tag)
    models = data.get('models')
    need(isinstance(models, list), 'the manifest lists no models')
    found = [m for m in models if isinstance(m, dict) and m.get('runtime_id') == runtime_id]
    if not found:
        ids = sorted({m.get('runtime_id') for m in models if isinstance(m, dict) and isinstance(m.get('runtime_id'), str)})
        raise Refused(f'{runtime_id} is not in release {tag}; its runtime ids are: ' + ', '.join(ids))
    need(len(found) == 1, f'{runtime_id} is listed more than once in the {tag} manifest')
    version = found[0].get('version')
    need(isinstance(version, str) and re.fullmatch(r'v[1-9][0-9]{0,5}', version), 'invalid model version in the manifest')
    sha = found[0].get('approval_sha256')
    need(isinstance(sha, str) and HEX64.fullmatch(sha), 'invalid approval_sha256 in the manifest')
    return version, sha


# The unified runtime_assets tarball holds every model of the release, so it is bounded as a whole as
# well as per member; the two members this script keeps have their own, tighter caps.
MAX_RUNTIMES_ARCHIVE_BYTES = 256 * 1024**2
MAX_RUNTIMES_MEMBERS = 4096
UNIFIED_KEYS = {'archive', 'sha256', 'bytes'}


def runtimes_assets(data, tag):
    """The optional runtime_assets record (v0.1.5+); None for a v0.1.0-v0.1.4 style release.

    The archive name is derived from the tag and compared to it, so a manifest can never point the
    download at another name, and the size is capped before curl is handed it as --max-filesize.
    An explicit null or malformed value is refused (fail-closed) rather than treated as legacy.
    """
    if 'runtime_assets' not in data:
        return None
    record = data['runtime_assets']
    need(isinstance(record, dict) and set(record) == UNIFIED_KEYS,
         'runtime_assets must have exactly the keys archive, sha256 and bytes')
    need(record['archive'] == f'rexl3-runtimes-{tag}.tar.gz',
         'runtime_assets.archive must be rexl3-runtimes-' + tag + '.tar.gz, not ' + repr(record['archive']))
    need(isinstance(record['sha256'], str) and HEX64.fullmatch(record['sha256']), 'runtime_assets has an invalid sha256')
    size = record['bytes']
    need(type(size) is int and size > 0, 'runtime_assets has an invalid size')
    need(size <= MAX_RUNTIMES_ARCHIVE_BYTES, 'runtime_assets size is out of range')
    return record


def cmd_manifest(manifest, runtime_id, tag, out):
    data = load(manifest)
    version, sha = pick(data, runtime_id, tag)
    record = runtimes_assets(data, tag)
    archive = record['archive'] if record else '-'
    rbytes = str(record['bytes']) if record else '0'
    Path(out).write_text(f'{version}\n{sha}\n{archive}\n{rbytes}\n', encoding='ascii')


def cmd_approval(approval_path, want_sha, runtime_id, version, out):
    have = digest(approval_path)
    need(have == want_sha, f'approval SHA-256 mismatch: {have}, the release manifest says {want_sha}')
    approval = load(approval_path)
    need(isinstance(approval, dict) and approval.get('schema') in SCHEMAS, 'unknown approval schema')
    need(approval.get('runtime_id') == runtime_id, 'the approval is for runtime ' + repr(approval.get('runtime_id')))
    need(type(approval.get('version')) is int and f"v{approval['version']}" == version,
         'the approval version does not match the manifest')
    bundle = approval.get('bundle')
    record_ok(bundle, 'bundle')
    need(bundle['bytes'] <= 4 * 1024**3, 'bundle size is out of range')
    members_ok(bundle)
    lines = [f"bundle\t{bundle['sha256']}\t{bundle['bytes']}\t-"]
    for path, item in sorted(engine_of(approval).items()):
        lines.append(f"{item['asset']}\t{item['sha256']}\t{item['bytes']}\t{path}")
    Path(out).write_text('\n'.join(lines) + '\n', encoding='ascii')


def members_ok(bundle):
    """The approval's bundle member list: required, non-empty, one record per file."""
    expected = bundle.get('members')
    need(isinstance(expected, dict) and expected, 'the approval has no bundle member list (bundle.members)')
    for name, record in expected.items():
        need(isinstance(name, str) and name, 'invalid bundle member name in the approval')
        record_ok(record, 'approval member ' + name)
        need(record.get('mode') in (0o644, 0o755), 'invalid approval member mode: ' + name)
    need(bundle.get('files') == len(expected), 'bundle file count does not match its member list')
    return expected


def cmd_file(path, sha, size, what):
    file_matches(path, {'sha256': sha, 'bytes': int(size)}, what)


def cmd_extract(approval_path, archive, assets_dir, stage):
    approval = load(approval_path)
    bundle = approval['bundle']
    engine = engine_of(approval)
    file_matches(archive, bundle, 'bundle')
    for path, item in engine.items():
        file_matches(Path(assets_dir) / item['asset'], item, 'engine binary ' + path)
    expected = members_ok(bundle)
    destination = Path(stage)
    need(not destination.exists() and not destination.is_symlink(), 'staging directory already exists')
    with tarfile.open(archive, 'r:gz') as tar:
        members, names, total = [], set(), 0
        for member in tar:
            name = member.name
            path = PurePosixPath(name)
            need(path.parts and not path.is_absolute() and str(path) == name, 'unsafe archive member: ' + repr(name))
            need('..' not in path.parts and '.git' not in path.parts and '\\' not in name, 'unsafe archive member: ' + repr(name))
            need(not any(ord(c) < 32 or ord(c) == 127 for c in name), 'unsafe archive member name')
            need(member.isfile() and not member.issparse() and not member.pax_headers,
                 'archive member is not a plain file (link, directory or special file): ' + repr(name))
            need(member.mode in (0o644, 0o755), f'archive member has mode {oct(member.mode)}: {name}')
            need(name not in names, 'duplicate archive member: ' + name)
            total += member.size
            need(0 <= member.size <= 1024**3 and total <= 8 * 1024**3 and len(members) < 10000, 'archive is too large')
            names.add(name)
            members.append(member)
        need(REQUIRED <= names, 'the archive lacks ' + ', '.join(sorted(REQUIRED - names)))
        need(not any(parent.as_posix() in names for name in names for parent in PurePosixPath(name).parents),
             'an archive member is also a parent directory of another member')
        need(not (set(engine) & names) and not (engine and 'bin' in names), 'the archive collides with an engine binary path')
        need(engine or 'bin/rexl3-serve' in names, 'no engine binary: neither named by the approval nor in the archive')
        need(names == set(expected), 'archive members differ from the approval: '
             + ', '.join(sorted(names ^ set(expected))[:10]))
        destination.mkdir(mode=0o755)
        for member in members:
            target = destination / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output)
            target.chmod(member.mode)
            want = expected[member.name]
            need(want['mode'] == member.mode, 'archive member mode differs from the approval: ' + member.name)
            file_matches(target, want, 'archive member ' + member.name)
    for path, item in sorted(engine.items()):
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        source = Path(assets_dir) / item['asset']
        with source.open('rb') as stream, target.open('xb') as output:
            shutil.copyfileobj(stream, output)
        file_matches(target, item, 'engine binary ' + path)
        target.chmod(0o755)
        source.unlink()
        print(f'rexl3-install: ENGINE_BINARY_INSTALLED {path} sha256 {item["sha256"]}')
    print('rexl3-install: ARCHIVE_VERIFIED_AND_EXTRACTED')


def cmd_extract_unified(manifest, archive, out, runtime_id, version, tag):
    """Take this model's approval and bundle out of the release-wide runtime_assets tarball.

    The tarball is checked against the manifest (name, size, SHA-256) before it is opened; every member
    is then checked before a byte is written, and only the two files this model needs are extracted.
    """
    data = load(manifest)
    need(pick(data, runtime_id, tag)[0] == version, 'the manifest version for ' + runtime_id + ' changed')
    record = runtimes_assets(data, tag)
    need(record is not None, 'the manifest has no runtime_assets record')
    need(Path(archive).name == record['archive'], 'the runtimes archive is not ' + record['archive'])
    file_matches(archive, record, 'runtimes archive')
    stem = f'{runtime_id}-{version}'
    wanted = {stem + '-approval.json': ('approval.json', 4 * 1024**2),
              stem + '-bundle.tar.gz': ('bundle.tar.gz', 128 * 1024**2)}
    destination = Path(out)
    need(destination.is_dir() and not destination.is_symlink(), 'the work directory is missing')
    members, names, total = {}, set(), 0
    with tarfile.open(archive, 'r:gz') as tar:
        need(not tar.pax_headers, 'runtimes archive carries global pax headers')
        for member in tar:
            need(len(names) < MAX_RUNTIMES_MEMBERS, 'runtimes archive has too many members')
            name = member.name
            need(member.isreg() and not member.issparse() and not member.pax_headers and member.mode == 0o644,
                 'runtimes archive member is not a plain file (mode 0644 required; link, directory or special file): ' + repr(name))
            need(bool(ASSET.fullmatch(name)) and not name.startswith('.') and '..' not in name
                 and '/' not in name and '\\' not in name
                 and not any(ord(c) < 32 or ord(c) == 127 for c in name),
                 'unsafe runtimes archive member: ' + repr(name))
            need(name not in names, 'duplicate runtimes archive member: ' + name)
            total += member.size
            need(0 < member.size <= MAX_RUNTIMES_ARCHIVE_BYTES and total <= 4 * MAX_RUNTIMES_ARCHIVE_BYTES,
                 'runtimes archive is too large or has an empty member')
            if name in wanted:
                need(member.size <= wanted[name][1], 'runtimes archive member is too large: ' + name)
            names.add(name)
            members[name] = member
        need(set(wanted) <= names, 'the runtimes archive lacks ' + ', '.join(sorted(set(wanted) - names)))
        for name, (local, limit) in wanted.items():
            target = destination / local
            need(not target.exists() and not target.is_symlink(),
                 'refusing to overwrite ' + local + ' in the work directory')
            member = members[name]
            written = 0
            source = tar.extractfile(member)
            need(source is not None, 'unreadable runtimes archive member: ' + name)
            with source, target.open('xb') as output:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    written += len(chunk)
                    need(written <= limit, 'runtimes archive member is too large: ' + name)
                    output.write(chunk)
            need(written == member.size, 'the runtimes archive member is truncated: ' + name)
            target.chmod(0o644)
    print(f"rexl3-install: RUNTIMES_ARCHIVE_VERIFIED_AND_EXTRACTED {record['archive']}")


def main(argv):
    commands = {'manifest': (cmd_manifest, 4), 'approval': (cmd_approval, 5), 'file': (cmd_file, 4),
                'extract': (cmd_extract, 4), 'extract_unified': (cmd_extract_unified, 6)}
    if len(argv) < 2 or argv[1] not in commands or len(argv) - 2 != commands[argv[1]][1]:
        print('rexl3-install: internal usage error', file=sys.stderr)
        return 2
    try:
        commands[argv[1]][0](*argv[2:])
    except Refused as error:
        print(f'rexl3-install: VERIFY_FAILED: {error}', file=sys.stderr)
        return 5
    except (OSError, tarfile.TarError, KeyError, TypeError, ValueError) as error:
        print(f'rexl3-install: VERIFY_FAILED: {type(error).__name__}: {error}', file=sys.stderr)
        return 5
    return 0


sys.exit(main(sys.argv))
PY
}

main() {
    parse_args "$@"
    preflight
    sources
    say "installing $RUNTIME_ID from release $TAG into $DEST"

    # 1. The release manifest at the tag names the recipe's version and its approval's SHA-256.
    fetch "$MANIFEST_URL" "$WORK/manifest.json" 4194304 120
    check manifest "$WORK/manifest.json" "$RUNTIME_ID" "$TAG" "$WORK/pick.txt" || exit 5
    local version approval_sha runtimes_archive runtimes_bytes
    { read -r version && read -r approval_sha && read -r runtimes_archive && read -r runtimes_bytes; } < "$WORK/pick.txt" \
        || die 5 'INTERNAL: truncated manifest pick output'
    [ -n "$runtimes_archive" ] && [ -n "$runtimes_bytes" ] || die 5 'INTERNAL: missing runtimes archive metadata'
    local stem="$RUNTIME_ID-$version"

    # 2a. A unified release (runtime_assets) publishes one tarball holding every model's approval and
    #     bundle. Fetch that single asset, check it against the manifest, and take only this model's two
    #     files out of it; the tarball stays in WORK and is deleted with it.
    if [ "$runtimes_archive" != - ]; then
        [[ "$runtimes_bytes" =~ ^[1-9][0-9]*$ ]] && [ "$runtimes_bytes" -le "$MAX_RUNTIMES_BYTES" ] \
            || die 5 "INTERNAL: runtimes archive byte cap out of range: $runtimes_bytes"
        fetch "$RELEASE_URL/$runtimes_archive" "$WORK/$runtimes_archive" "$runtimes_bytes" 3600
        check extract_unified "$WORK/manifest.json" "$WORK/$runtimes_archive" "$WORK" \
            "$RUNTIME_ID" "$version" "$TAG" || exit 5
        say "RUNTIMES_OK $runtimes_archive ($stem-approval.json and $stem-bundle.tar.gz)"
    fi

    # 2b. The approval must hash to the manifest's value before any field of it is read.
    if [ "$runtimes_archive" = - ]; then
        fetch "$RELEASE_URL/$stem-approval.json" "$WORK/approval.json" 16777216 300
    fi
    check approval "$WORK/approval.json" "$approval_sha" "$RUNTIME_ID" "$version" "$WORK/assets.tsv" || exit 5
    say "APPROVAL_OK $stem-approval.json sha256 $approval_sha"
    host_matches_binaries

    # 3. Each asset the approval names: download to a private name, check size and SHA-256.
    mkdir -m 0700 "$WORK/assets"
    local asset sha bytes path
    while IFS=$'\t' read -r asset sha bytes path; do
        if [ "$asset" = bundle ]; then
            if [ "$runtimes_archive" = - ]; then
                fetch "$RELEASE_URL/$stem-bundle.tar.gz" "$WORK/bundle.tar.gz" "$bytes" 3600
            fi
            check file "$WORK/bundle.tar.gz" "$sha" "$bytes" bundle || exit 5
            say "BUNDLE_OK $stem-bundle.tar.gz sha256 $sha"
        else
            fetch "$RELEASE_URL/$asset" "$WORK/assets/$asset" "$bytes" 7200
            check file "$WORK/assets/$asset" "$sha" "$bytes" "engine binary $path" || exit 5
            say "BINARY_OK $path ($asset) sha256 $sha"
        fi
    done < "$WORK/assets.tsv"

    # 4. Extract with every member checked, place the binaries, then publish the tree in one rename.
    check extract "$WORK/approval.json" "$WORK/bundle.tar.gz" "$WORK/assets" "$STAGE" || exit 5
    local two_node=0
    [ -e "$STAGE/bin/rexl3-cluster" ] && two_node=1
    mkdir -m 0755 "$WORK/release"
    mv -- "$WORK/manifest.json" "$WORK/approval.json" "$WORK/release/"
    mv -- "$WORK/bundle.tar.gz" "$WORK/release/$stem-bundle.tar.gz"
    mv -- "$WORK/release/approval.json" "$WORK/release/$stem-approval.json"
    # Publish DEST.release first, then DEST: an installed DEST always has its release record beside it.
    # If the second rename fails, DEST.release is moved back so the cleanup removes everything.
    for path in "$DEST" "$DEST.release"; do
        [[ ! -e "$path" && ! -L "$path" ]] || die 3 "DESTINATION_EXISTS: $path appeared while installing"
    done
    mv -T -- "$WORK/release" "$DEST.release" || die 3 "PUBLISH_FAILED: could not create $DEST.release"
    if ! mv -T -- "$STAGE" "$DEST"; then
        mv -T -- "$DEST.release" "$WORK/release" \
            || say "PUBLISH_FAILED: could not remove $DEST.release; delete it before installing again"
        die 3 "PUBLISH_FAILED: could not create $DEST; nothing was installed"
    fi
    STAGE=''
    DONE=1
    rm -rf -- "$WORK"

    say "INSTALLED $RUNTIME_ID $version from $TAG in $DEST"
    say "kept the approval, manifest and bundle archive in $DEST.release"
    cat <<EOF

Next, as your normal user (never with sudo):

  cd '$DEST'
  ./launch.sh --yes install-deps                    # asks for sudo, for the pinned system packages only
  ./launch.sh doctor                                # read-only checks of the GPU, driver and packages; must exit 0
  ./launch.sh print-command                         # the exact command, including the profile's port
  ./launch.sh --yes setup --accept-model-download   # downloads and verifies the pinned model
  ./launch.sh verify                                # re-checks the bundle and the model
  ./launch.sh --yes start                           # foreground; READY only after its own smoke request
EOF
    if [ "$two_node" = 1 ]; then
        cat <<'EOF'

This is a two-node recipe: install it on both nodes, then follow docs/SETUP.md in the
bundle for the site file (--site) that setup, verify and start need.
EOF
    fi
    printf '\nRead KNOWN_ISSUES.md in %s before you start.\n' "$DEST"
}

main "$@"
