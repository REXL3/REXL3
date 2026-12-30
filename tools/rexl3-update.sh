#!/usr/bin/env bash
# rexl3-update.sh: see, install and switch between REXL3 versions. No GitHub login.
#
#   bash rexl3-update.sh check              the version in use, the latest release and the latest main
#   bash rexl3-update.sh install latest     the latest release
#   bash rexl3-update.sh install vX.Y.Z     that release (v0.1.6 or later), also to go back to it
#   bash rexl3-update.sh install main       the latest main: the newest fixes and models, before a release
#
# A version holds every model. rexl3-install.sh, which must sit beside this script, checks and unpacks each one
# exactly as it does for a release:
#
#   ~/rexl3/<version>/<runtime-id>/     one folder per model of a version (vX.Y.Z, vX.Y.Z-<build> or main-<build>); they
#                                       share one copy of the server, about 0.5 GB for a whole version
#   ~/rexl3/current                     a link to the version in use
#
# A build of main is one record on the public main branch, updates/main.json, which names its files by SHA-256;
# the files come from the public package registry. When a release is newer than that record, `main` is that release.
# The launcher of v0.1.6 refuses a shared server, so the record lists that release a second time with a newer launcher; its
# servers, settings and packs are the release's own. It installs as v0.1.6-<build>.
#
# Nothing updates by itself, and an installed version is never changed. The link moves only when no server runs.
# Model weights are kept by the launcher per model revision, so they are downloaded again only when a pack
# changes. For a two-node model run the same command on both nodes, with the same folder, before starting it; its site
# file then needs no `binary_dir`. A site file that names one still points to the old version after an update: remove the field.
#
# A profile that is going to leave is announced first, in updates/leaving.json on the public main branch. `check` and `install` name
# it and what to use instead. When a switch would lose one that ran on this machine, `install` asks first. --yes is the answer
# where nobody can type one.
#
# --mirror URL (https:// or file://) reads URL/latest, URL/releases/<tag>/..., URL/updates/main.json, URL/updates/leaving.json
# and URL/blobs/<sha256> instead; that mirror is then the root of trust. --root DIR replaces ~/rexl3.
#
# Exit codes: 0 done; 2 usage; 3 refused (running server, missing tool, unexpected folder, no yes to losing a profile);
# 4 download failed; 5 a check failed.
set -euo pipefail
umask 022
command -v python3 >/dev/null 2>&1 || { echo 'rexl3-update: MISSING_TOOL: python3 3.11 or later is required' >&2; exit 3; }
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROGRAM=$(cat <<'PY'
import argparse, fcntl, filecmp, hashlib, json, os, re, subprocess, sys, tarfile, tempfile
from datetime import date
from pathlib import Path

RAW = 'https://raw.githubusercontent.com/REXL3/REXL3'
SITE = 'https://github.com/REXL3/REXL3/releases'
REGISTRY = 'https://ghcr.io/v2/rexl3/updates/blobs/sha256:'
TOKEN = 'https://ghcr.io/token?scope=repository:rexl3/updates:pull'
RID = re.compile(r'[a-z0-9]+([.-][a-z0-9]+)*')
HEX64 = re.compile(r'[0-9a-f]{64}')
ASSET = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,199}')
TAG = re.compile(r'v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)')
MAX_ARCHIVE = 256 * 1024**2     # rexl3-install.sh's own limit
MAX_BINARY = 4 * 1024**3
STATE = Path(os.environ.get('XDG_DATA_HOME') or Path.home() / '.local/share') / 'rexl3'     # where the launcher keeps its state


class Stop(Exception):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


def need(cond, text, code=5):
    if not cond:
        raise Stop(code, text)


def say(text):
    print('rexl3-update: ' + text, flush=True)


class Source:
    def __init__(self, mirror):
        self.mirror = mirror.rstrip('/') if mirror else None
        need(not mirror or re.match(r'https://.|file:///.', mirror), 'USAGE: --mirror must be an https:// or file:/// URL', 2)
        if mirror:
            say('MIRROR: every record and file comes from ' + self.mirror + ', so that mirror is the root of trust')
        self.auth = None

    def curl(self, url, out, limit, seconds, auth=None, missing_ok=False):
        command = ['curl', '--fail', '--silent', '--show-error', '--location',
                   '--proto', '=https,file' if self.mirror else '=https', '--proto-redir', '=https',
                   '--connect-timeout', '20', '--retry', '3', '--max-time', str(seconds), '--max-filesize', str(limit),
                   '--output', str(out)]
        # The registry's public read token goes through stdin, so it is never on a command line.
        if auth:
            command += ['--config', '-']
        done = subprocess.run(command + ['--', url], input=f'oauth2-bearer = "{auth}"\n' if auth else '',
                              capture_output=True, text=True)
        if done.returncode:
            if missing_ok and (done.returncode == 37 or ' 404' in done.stderr):
                return False
            raise Stop(4, f'DOWNLOAD_FAILED: {url}: {done.stderr.strip()}')
        need(Path(out).stat().st_size <= limit, 'a download is larger than its limit')
        return True

    def json(self, url, missing_ok=False):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'record.json'
            if not self.curl(url, out, 4 << 20, 60, missing_ok=missing_ok):
                return None
            try:
                return json.loads(out.read_text(encoding='utf-8'))
            except (UnicodeDecodeError, ValueError) as error:
                raise Stop(5, f'unreadable record {url}: {error}')

    def latest(self):
        """The latest release's tag. The site answers with a redirect to it."""
        if self.mirror:
            with tempfile.TemporaryDirectory() as tmp:
                self.curl(self.mirror + '/latest', Path(tmp) / 'latest', 64, 60)
                tag = (Path(tmp) / 'latest').read_text().strip()
        else:
            done = subprocess.run(['curl', '--fail', '--silent', '--show-error', '--head', '--proto', '=https', '--connect-timeout', '20',
                                   '--retry', '3', '--max-time', '60', '--output', '/dev/null', '--write-out', '%{redirect_url}',
                                   '--', SITE + '/latest'], capture_output=True, text=True)
            need(done.returncode == 0, 'DOWNLOAD_FAILED: ' + done.stderr.strip(), 4)
            tag = done.stdout.strip().rpartition('/')[2]
        need(TAG.fullmatch(tag), 'could not read the latest release: ' + repr(tag))
        return tag

    def file(self, out, item, url=None):
        """One file, checked against its record. Without a url it is a build's file, served by its hash."""
        auth = None
        if url is None and self.mirror:
            url = f"{self.mirror}/blobs/{item['sha256']}"
        elif url is None:
            if self.auth is None:
                self.auth = self.json(TOKEN)['token']
                need(re.fullmatch(r'[A-Za-z0-9._~+/=-]+', self.auth), 'unexpected registry token')
            url, auth = REGISTRY + item['sha256'], self.auth
        say(f"downloading {out.name} ({item['bytes'] / 1e6:.0f} MB)")
        self.curl(url, out, item['bytes'], 7200, auth=auth)
        with open(out, 'rb') as stream:
            have = hashlib.file_digest(stream, 'sha256').hexdigest()
        need(have == item['sha256'] and out.stat().st_size == item['bytes'],
             f"VERIFY_FAILED: {out.name} is {have}, the record says {item['sha256']}")


def order(tag):
    return tuple(int(part) for part in tag[1:].split('.'))


def file_ok(item, limit):
    return (isinstance(item, dict) and isinstance(item.get('sha256'), str) and HEX64.fullmatch(item['sha256'])
            and type(item.get('bytes')) is int and 0 < item['bytes'] <= limit)


class Version:
    """A release or a build of main, in the release manifest's own form."""

    def __init__(self, name, manifest, base, note='', repacked=False):
        # base: the release's URL, None for main. repacked: that release's servers, but its archive is a build's file.
        self.name, self.manifest, self.base, self.note, self.repacked = name, manifest, base, note, repacked
        archive = manifest.get('runtime_assets')
        need(isinstance(archive, dict) and file_ok(archive, MAX_ARCHIVE)
             and archive.get('archive') == f"rexl3-runtimes-{manifest['version']}.tar.gz", f'{name} has no valid runtimes archive')
        self.archive = archive
        models = manifest.get('models')
        need(isinstance(models, list) and models, f'{name} lists no models')
        self.models = {}
        for row in models:
            need(isinstance(row, dict) and isinstance(row.get('runtime_id'), str) and RID.fullmatch(row['runtime_id'])
                 and len(row['runtime_id']) <= 128 and row['runtime_id'] not in self.models
                 and isinstance(row.get('version'), str) and re.fullmatch(r'v[1-9][0-9]{0,5}', row['version'])
                 and isinstance(row.get('approval_sha256'), str) and HEX64.fullmatch(row['approval_sha256']),
                 f'{name} lists an invalid model')
            self.models[row['runtime_id']] = row


def main_record(source):
    """updates/main.json, or None when there is none yet."""
    data = source.json(f'{source.mirror or RAW + "/main"}/updates/main.json', missing_ok=True)
    need(data is None or (isinstance(data, dict) and data.get('schema') == 'rexl3.main-build.v1'
                          and isinstance(data.get('older', {}), dict)), 'invalid updates/main.json')
    return data


def as_manifest(tag, item):
    """A record's models and runtimes archive in a release manifest's form."""
    need(isinstance(item, dict) and file_ok(item.get('runtimes'), MAX_ARCHIVE), 'invalid updates/main.json')
    return {'version': tag, 'models': item.get('models'), 'runtime_assets': {'archive': f'rexl3-runtimes-{tag}.tar.gz', **{
        key: item['runtimes'][key] for key in ('sha256', 'bytes')}}}


def release(source, tag):
    base = f'{source.mirror}/releases/{tag}' if source.mirror else f'{SITE}/download/{tag}'
    again = (main_record(source) or {}).get('older', {}).get(tag)
    need(again is not None or order(tag) >= (0, 1, 7), f'the launcher of {tag} refuses a server its models share, and main lists no newer copy '
         f'of {tag}: install one model of it with rexl3-install.sh --tag {tag} --runtime-id <id>', 2)
    if again is not None:
        manifest = as_manifest(tag, again)
        return Version(f"{tag}-{again['runtimes']['sha256'][:12]}", manifest, base, f'{tag} with a newer launcher', repacked=True)
    manifest = source.json(base + '/manifest.json' if source.mirror else f'{RAW}/{tag}/releases/{tag}/manifest.json')
    need(isinstance(manifest, dict) and manifest.get('version') == tag, 'that is not the manifest of ' + tag)
    return Version(tag, manifest, base)


def main_build(source, latest):
    """The latest main, or None when it holds nothing newer than the latest release."""
    data = main_record(source)
    if data is None:
        return None
    need(isinstance(data.get('base_release'), str) and TAG.fullmatch(data['base_release'])
         and isinstance(data.get('reason'), str) and 0 < len(data['reason']) <= 300 and data['reason'].isprintable(),
         'invalid updates/main.json')
    if order(data['base_release']) < order(latest):
        return None
    manifest = as_manifest(data['base_release'], data)
    return Version('main-' + data['runtimes']['sha256'][:12], manifest, None, data['reason'])


def read_leaving(source):
    """{profile: its entry} of the profiles that leave or have left. The list only informs: when it cannot be read, nothing stops."""
    try:
        data = source.json(f'{source.mirror or RAW + "/main"}/updates/leaving.json', missing_ok=True)
        if data is None:
            return {}
        need(data['schema'] == 'rexl3.leaving.v1', 'a form this script does not know; get the newest rexl3-update.sh')
        for name, item in data['profiles'].items():
            use, last = item['use'] or {'profile': name, 'why': name}, item['last_release']
            need(all(RID.fullmatch(word) for word in (name, item['runtime_id'], use['profile']))
                 and all(0 < len(line) <= 200 and line.isprintable() for line in (item['reason'], use['why']))
                 and (last is None or TAG.fullmatch(last)) and date.fromisoformat(item['until']), 'invalid entry')
        return data['profiles']
    except (Stop, AttributeError, KeyError, TypeError, ValueError) as error:
        say('NOTE: the list of leaving profiles cannot be read, so none is named: ' + (str(error) if isinstance(error, Stop) else type(error).__name__))
        return {}


def tell(name, item, where='THIS VERSION'):
    """The notice on one profile: until when it stays, or how to keep it, and what to use instead."""
    use, last, until = item['use'], item['last_release'], date.fromisoformat(item['until'])
    if not item['left']:
        say(f'LEAVING: {name} stays in releases until at least {until:%B} {until.day}, {until.year}.')
        print(f"  Use {use['profile']} instead: {use['why']}." if use else f"  Nothing replaces it: {item['reason']}.")
        return
    say(f'NOT IN {where}: {name}.' + (f' Its last release is {last}.' if last else ' No release holds it.'))
    if last:
        print(f'  To keep it:  bash rexl3-update.sh install {last}')
    print(f"  To move on:  use {use['profile']}" if use else f"  Nothing replaces it: {item['reason']}.")


def binaries(archive, models):
    """The native files the models' approvals name. Each approval is the one the manifest lists."""
    found = {}
    with tarfile.open(archive, 'r:gz') as tar:
        for rid, row in models.items():
            member = tar.getmember(f"{rid}-{row['version']}-approval.json")
            need(member.isreg() and member.size <= 4 * 1024**2, 'invalid approval of ' + rid)
            data = tar.extractfile(member).read()
            need(hashlib.sha256(data).hexdigest() == row['approval_sha256'], f'VERIFY_FAILED: the approval of {rid} is not the listed one')
            for item in (json.loads(data).get('engine_binaries') or {}).values():
                need(file_ok(item, MAX_BINARY) and isinstance(item.get('asset'), str) and ASSET.fullmatch(item['asset']),
                     'invalid native file of ' + rid)
                record = {'sha256': item['sha256'], 'bytes': item['bytes']}
                need(found.setdefault(item['asset'], record) == record, item['asset'] + ' has two different records')
    return found


class Home:
    def __init__(self, root):
        self.root = Path(root)
        self.link = self.root / 'current'

    def current(self):
        """The version in use, or None."""
        if not self.link.is_symlink():
            need(not self.link.exists(), f'{self.link} is not a link this script made', 3)
            return None
        target = Path(os.readlink(self.link))
        need(target.parent == self.root and re.fullmatch(TAG.pattern + r'(-[0-9a-f]{12})?|main-[0-9a-f]{12}', target.name),
             f'{self.link} is not a link this script made', 3)
        return target.name

    def missing(self, version):
        """The models of a version that are not installed yet. One that is there must be the one the version lists."""
        left = []
        for rid, row in version.models.items():
            folder = self.root / version.name / rid
            if not folder.exists():
                left.append(rid)
                continue
            approval = folder.with_name(rid + '.release') / f"{rid}-{row['version']}-approval.json"
            need(approval.is_file() and hashlib.sha256(approval.read_bytes()).hexdigest() == row['approval_sha256'],
                 f'{folder} is not the {rid} of {version.name}; move that folder away and run this again', 3)
        return left

    def profiles(self, name):
        """{profile: its model} of an installed version."""
        found = {}
        for path in sorted((self.root / name).glob('*/profile.json')) if name else ():
            try:
                found |= dict.fromkeys(json.loads(path.read_text(encoding='utf-8'))['profiles'], path.parent.name)
            except (KeyError, OSError, TypeError, ValueError):
                continue
        return found

    def ran(self, profile, rid, name):
        """Whether `profile` ran on this machine. The launcher records only the last profile it started of a model, and on the second of
        two machines only the folders of its runs. So when the version `name` has none of the model, any run of it counts."""
        state = STATE / rid
        try:
            last = json.loads((state / 'instance.json').read_text(encoding='utf-8')).get('profile')
        except (AttributeError, OSError, ValueError):
            last = None
        return last == profile or (not (self.root / name / rid).exists() and (last is not None or any((state / 'cluster-runs').glob('*'))))

    def share(self, name, rid):
        """Every model of a version runs the same native files, so keep one copy: a model just installed gets hard links to
        the files of one installed before it, when they are equal byte for byte. An older model's folder is never touched."""
        for fresh in sorted((self.root / name / rid / 'bin').glob('*')):
            for old in sorted((self.root / name).glob('*/bin/' + fresh.name)):
                if old == fresh or old.is_symlink() or not filecmp.cmp(old, fresh, shallow=False):
                    continue
                link = fresh.with_name(f'.{fresh.name}.{os.getpid()}')
                try:
                    os.link(old, link)
                except OSError:   # a file system without hard links keeps the copies
                    return
                os.replace(link, fresh)
                break

    def refuse_running(self):
        """The launcher holds instance.lock for as long as a server runs."""
        for lock in STATE.rglob('instance.lock') if STATE.is_dir() else ():
            if lock.is_symlink():
                continue
            with lock.open('rb') as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise Stop(3, f'SERVER_RUNNING: {lock.relative_to(STATE).parts[0]} is running. Stop it with ./launch.sh stop in the '
                                  'folder it was started from, then run this again; what was downloaded is kept.')

    def switch(self, name):
        self.refuse_running()
        fresh = self.root / f'.current.{os.getpid()}'
        fresh.unlink(missing_ok=True)
        fresh.symlink_to(self.root / name)
        os.replace(fresh, self.link)


def fetch(source, home, version, here):
    """Download each file once, then let the release installer verify and unpack every model that is missing."""
    todo = home.missing(version)
    if not todo:
        return
    installer = Path(here) / 'rexl3-install.sh'
    need(installer.is_file(), f'MISSING_TOOL: rexl3-install.sh must be in {here}', 3)
    home.root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.rexl3-update.', dir=home.root) as tmp:
        tmp = Path(tmp)
        (tmp / 'manifest.json').write_text(json.dumps(version.manifest))
        archive = tmp / version.archive['archive']
        source.file(archive, version.archive, None if version.repacked else version.base and f'{version.base}/{archive.name}')
        for asset, item in sorted(binaries(archive, {rid: version.models[rid] for rid in todo}).items()):
            source.file(tmp / asset, item, version.base and f'{version.base}/{asset}')
        for count, rid in enumerate(todo, 1):
            say(f'installing {rid} ({count} of {len(todo)})')
            done = subprocess.run(['bash', str(installer), '--tag', version.manifest['version'], '--runtime-id', rid,
                                   '--dest', str(home.root / version.name / rid), '--mirror', tmp.as_uri()],
                                  capture_output=True, text=True)
            need(done.returncode == 0, f'the installer refused {rid}: {done.stderr.strip()}')
            home.share(version.name, rid)
    left = home.missing(version)
    need(not left, f"INSTALL_INCOMPLETE: {', '.join(left)}; the version in use has not changed", 5)


def name_leaving(source, home, have, name, yes):
    """Name the profiles of the version `name` that leave, and those of `have` that it lacks. Losing one that ran here needs a yes."""
    was, now, lost = home.profiles(have), home.profiles(name), []
    for profile, item in read_leaving(source).items():
        if item['left'] and profile in was and profile not in now:
            tell(profile, item)
            lost += [profile] if home.ran(profile, was[profile], name) else []
        elif not item['left'] and profile in now:
            tell(profile, item)
    if lost and not yes:
        text = ' and '.join(lost) + (' has' if len(lost) == 1 else ' have') + ' run on this machine.'
        need(sys.stdin and sys.stdin.isatty(), f'ASK_FIRST: {text} The version in use has not changed; what was downloaded is kept. Add --yes to switch.', 3)
        try:
            answer = input(f'rexl3-update: {text} Switch anyway? [y/N] ')
        except EOFError:
            answer = ''
        need(answer.strip().lower() in ('y', 'yes'), 'the version in use has not changed; what was downloaded is kept', 3)


def install(want, source, home, here, yes):
    if want == 'main':
        latest = source.latest()
        version = main_build(source, latest)
        if version is None:
            say(f'main holds nothing newer than {latest}; using that release')
            version = release(source, latest)
    else:
        version = release(source, source.latest() if want == 'latest' else want)
    have = home.current()
    fetch(source, home, version, here)
    name_leaving(source, home, have, version.name, yes)
    if have == version.name:
        say(f'{have} is already the version in use')
        return
    home.switch(version.name)
    say(f'now on {version.name}' + (f' (was {have})' if have else '') + (f': {version.note}' if version.note else ''))
    say(f"next: cd '{home.link}/<model>'; a model new to this machine needs README.md's steps, any other ./launch.sh --yes start")
    print('models: ' + ', '.join(version.models))


def check(source, home):
    have, latest = home.current(), source.latest()
    build = main_build(source, latest)
    print(f"in use:          {have or 'nothing installed with this script yet'}")
    print(f'latest release:  {latest}' + (' (in use)' if have and have.partition('-')[0] == latest else ''))
    print('latest main:     ' + (f'{build.name}: {build.note}' + (' (in use)' if have == build.name else '') if build
                                 else 'nothing newer than the latest release'))
    was = home.profiles(have)
    for profile, item in read_leaving(source).items():
        if profile in was:
            tell(profile, item, 'NEWER VERSIONS')


def main():
    parser = argparse.ArgumentParser(prog='rexl3-update.sh')
    parser.add_argument('--here', required=True, help=argparse.SUPPRESS)
    parser.add_argument('command', choices=('check', 'install'))
    parser.add_argument('version', nargs='?', help='latest, main or a release such as v0.1.6')
    parser.add_argument('--yes', action='store_true', help='switch even when a profile that ran on this machine is not in the version')
    parser.add_argument('--mirror')
    parser.add_argument('--root', default=str(Path.home() / 'rexl3'))
    args = parser.parse_args()
    try:
        need(sys.version_info >= (3, 11), 'MISSING_TOOL: python3 3.11 or later is required', 3)
        need(os.getuid() != 0, 'RUN_AS_NORMAL_USER: do not run this as root or with sudo', 3)
        if args.command == 'check':
            need(args.version is None, 'USAGE: check takes no version', 2)
        else:
            need(args.version in ('latest', 'main') or TAG.fullmatch(args.version or ''),
                 'USAGE: install latest, install main, or install a release such as v0.1.6', 2)
        source, home = Source(args.mirror), Home(Path(args.root).absolute())
        if args.command == 'check':
            check(source, home)
        else:
            install(args.version, source, home, args.here, args.yes)
        return 0
    except Stop as error:
        print(f'rexl3-update: {error}', file=sys.stderr)
        return error.code
    except (KeyError, TypeError, ValueError, tarfile.TarError) as error:
        print(f'rexl3-update: VERIFY_FAILED: {type(error).__name__}: {error}', file=sys.stderr)
        return 5


sys.exit(main())
PY
)
exec python3 -I -B -c "$PROGRAM" --here "$HERE" "$@"
