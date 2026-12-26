"""Tests for tools/rexl3-update.sh: synthetic releases and main builds served from file:// URLs. No network."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rexl3_install import FILES, make_tar, sha  # noqa: E402

SCRIPT = Path(__file__).resolve().parent / 'rexl3-update.sh'
ONE, TWO = 'demo-one-1.00', 'demo-two-node-2.00'


@unittest.skipIf(os.getuid() == 0, 'the updater refuses root')
class UpdateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.mirror, self.root = self.dir / 'mirror', self.dir / 'root'
        (self.mirror / 'blobs').mkdir(parents=True)
        (self.mirror / 'updates').mkdir()
        self.release('v1.0.0')

    def files(self, build, version, broken=None, FILES=FILES):
        """A runtimes archive of two models, the second with a cluster binary, and its native files."""
        native = {'rexl3-serve': b'\x7fELF serve ' + build, 'rexl3-cluster': b'\x7fELF cluster ' + build}
        entries, rows = [], []
        for rid in (ONE, TWO):
            bundle = make_tar([(name, data, mode) for name, (data, mode) in FILES.items()])
            approval = json.dumps({
                'schema': 'rexl3.update-approval.v1', 'runtime_id': rid, 'version': 3,
                'bundle': {'archive': 'b', 'sha256': sha(bundle) if rid != broken else '0' * 64, 'bytes': len(bundle), 'files': len(FILES),
                           'members': {n: {'bytes': len(d), 'mode': m, 'sha256': sha(d)} for n, (d, m) in FILES.items()}},
                'engine_binaries': {'bin/' + n: {'asset': n + '-x', 'mode': 0o755, 'sha256': sha(d), 'bytes': len(d)}
                                    for n, d in native.items() if rid == TWO or n == 'rexl3-serve'}}).encode()
            entries += [(f'{rid}-v3-approval.json', approval, 0o644), (f'{rid}-v3-bundle.tar.gz', bundle, 0o644)]
            rows.append({'runtime_id': rid, 'version': 'v3', 'approval_sha256': sha(approval)})
        return make_tar(entries), rows, {n + '-x': d for n, d in native.items()}

    def release(self, tag):
        archive, rows, native = self.files(tag.encode(), tag)
        folder = self.mirror / 'releases' / tag
        folder.mkdir(parents=True)
        name = f'rexl3-runtimes-{tag}.tar.gz'
        for asset, data in {name: archive, **native}.items():
            (folder / asset).write_bytes(data)
        (folder / 'manifest.json').write_text(json.dumps({'version': tag, 'models': rows, 'runtime_assets': {
            'archive': name, 'sha256': sha(archive), 'bytes': len(archive)}}))
        (self.mirror / 'latest').write_text(tag + '\n')

    def main(self, build, base='v1.0.0', broken=None, **edit):
        archive, rows, native = self.files(build, base, broken)
        for data in (archive, *native.values()):
            (self.mirror / 'blobs' / sha(data)).write_bytes(data)
        (self.mirror / 'updates/main.json').write_text(json.dumps({
            'schema': 'rexl3.main-build.v1', 'base_release': base, 'reason': 'Fixed ' + build.decode(), 'models': rows,
            'runtimes': {'sha256': sha(archive), 'bytes': len(archive)}} | edit))
        return 'main-' + sha(archive)[:12]

    def run_(self, *args, code=0, script=SCRIPT):
        done = subprocess.run(['bash', str(script), *args, '--root', str(self.root), '--mirror', self.mirror.as_uri()],
                              capture_output=True, text=True, timeout=60, env={**os.environ, 'XDG_DATA_HOME': str(self.dir / 'xdg')})
        self.assertEqual(done.returncode, code, done.stdout + done.stderr)
        self.assertEqual([p for p in self.root.glob('.*')], [], 'nothing temporary stays behind')
        return done.stdout + done.stderr

    def serves(self, build):
        for rid in (ONE, TWO):
            self.assertEqual((self.root / 'current' / rid / 'bin/rexl3-serve').read_bytes(), b'\x7fELF serve ' + build)
        self.assertEqual((self.root / 'current' / TWO / 'bin/rexl3-cluster').read_bytes(), b'\x7fELF cluster ' + build)
        self.assertFalse((self.root / 'current' / ONE / 'bin/rexl3-cluster').exists())

    def test_release_main_and_back(self):
        self.assertIn('nothing installed', self.run_('check'))
        self.run_('install', 'latest')
        self.serves(b'v1.0.0')
        self.assertIn('nothing newer than the latest release', self.run_('check'))
        name = self.main(b'fix')
        self.assertIn(f'{name}: Fixed fix', self.run_('check'))
        self.run_('install', 'main')
        self.serves(b'fix')
        self.assertIn(f'{name}: Fixed fix (in use)', self.run_('check'))
        self.assertIn('already the version in use', self.run_('install', 'main'))
        self.run_('install', 'v1.0.0')
        self.serves(b'v1.0.0')

    def test_a_version_keeps_one_copy_of_the_server(self):
        def server(version, rid):
            return self.root / version / rid / 'bin/rexl3-serve'
        self.run_('install', 'latest')
        self.assertTrue(server('v1.0.0', ONE).samefile(server('v1.0.0', TWO)))
        self.assertEqual([p.name for p in (self.root / 'v1.0.0' / TWO / 'bin').iterdir() if p.name.startswith('.')], [])
        name = self.main(b'fix')
        self.run_('install', 'main')
        self.assertFalse(server(name, ONE).samefile(server('v1.0.0', ONE)))
        # A model installed earlier is never touched, and a changed file is never spread to a new one.
        old = server('v1.0.0', ONE)
        inode = old.stat().st_ino
        subprocess.run(['rm', '-r', str(old.parents[1].with_name(TWO)), str(old.parents[1].with_name(TWO + '.release'))], check=True)
        old.write_bytes(b'\x7fELF serve v1.0.X')
        self.run_('install', 'v1.0.0')
        self.assertEqual((old.stat().st_ino, server('v1.0.0', TWO).read_bytes()), (inode, b'\x7fELF serve v1.0.0'))

    def older(self, tag='v1.0.0'):
        """The record's second copy of a release: the same servers, one launcher file changed. Only its archive is a build's file."""
        name = next(iter(FILES))
        archive, rows, _ = self.files(tag.encode(), tag, FILES={**FILES, name: (b'newer launcher', FILES[name][1])})
        (self.mirror / 'blobs' / sha(archive)).write_bytes(archive)
        return name, {tag: {'runtimes': {'sha256': sha(archive), 'bytes': len(archive)}, 'models': rows}}

    def test_a_release_the_record_lists_again_comes_with_its_newer_launcher(self):
        file, older = self.older()
        build = self.main(b'fix', older=older)
        again = 'v1.0.0-' + older['v1.0.0']['runtimes']['sha256'][:12]
        for want in ('latest', 'v1.0.0'):
            said = self.run_('install', want)
            self.assertEqual(os.readlink(self.root / 'current'), str(self.root / again))
            self.serves(b'v1.0.0')      # its servers are not among the build's files: they came from the release
            self.assertEqual((self.root / 'current' / ONE / file).read_bytes(), b'newer launcher')
            self.assertIn('v1.0.0 (in use)', self.run_('check'))
            self.assertIn('with a newer launcher' if want == 'latest' else 'now on ' + again, said)
            self.assertTrue((self.root / again / ONE / 'bin/rexl3-serve').samefile(self.root / again / TWO / 'bin/rexl3-serve'))
            self.run_('install', 'main')
            self.serves(b'fix')
            self.assertEqual(os.readlink(self.root / 'current'), str(self.root / build))
        self.assertFalse((self.root / 'v1.0.0').exists())

    def test_an_installer_that_installs_nothing_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            here = Path(tmp)
            (here / 'rexl3-update.sh').write_bytes(SCRIPT.read_bytes())
            (here / 'rexl3-install.sh').write_text('exit 0\n')
            self.main(b'fix')
            said = self.run_('install', 'main', code=5, script=here / 'rexl3-update.sh')
        self.assertIn('INSTALL_INCOMPLETE: ' + ONE, said)
        self.assertFalse((self.root / 'current').exists())

    def test_a_release_whose_launcher_refuses_a_shared_server_needs_its_newer_copy(self):
        self.release('v0.1.6')
        for want in ('v0.1.6', 'latest', 'main'):       # before main holds a tested build
            self.assertIn('main lists no newer copy of v0.1.6', self.run_('install', want, code=2))
        self.main(b'fix', base='v0.1.6')
        self.assertIn('rexl3-install.sh --tag v0.1.6', self.run_('install', 'v0.1.6', code=2))
        self.assertFalse((self.root / 'current').exists())
        self.main(b'fix', base='v0.1.6', older=self.older('v0.1.6')[1])
        self.run_('install', 'v0.1.6')
        self.serves(b'v0.1.6')

    def test_a_damaged_older_entry_is_refused(self):
        file, older = self.older()
        for bad in ([], {'v1.0.0': {}}, {'v1.0.0': {**older['v1.0.0'], 'models': []}}, {'v1.0.0': {**older['v1.0.0'], 'runtimes': {'sha256': '../x', 'bytes': 1}}},
                    {'v1.0.0': {**older['v1.0.0'], 'models': [{**row, 'approval_sha256': '0' * 64} for row in older['v1.0.0']['models']]}}):
            self.main(b'fix', older=bad)
            self.run_('install', 'v1.0.0', code=5)
            self.assertFalse((self.root / 'current').exists())

    def test_main_is_never_older_than_the_latest_release(self):
        self.main(b'fix')
        self.release('v1.0.1')
        self.assertIn('nothing newer than the latest release', self.run_('check'))
        self.assertIn('using that release', self.run_('install', 'main'))
        self.serves(b'v1.0.1')

    def test_any_running_server_blocks_the_switch_but_not_the_download(self):
        self.run_('install', 'latest')
        name = self.main(b'fix')
        lock = self.dir / 'xdg/rexl3/some-other-model/state/p/instance.lock'
        lock.parent.mkdir(parents=True)
        with lock.open('w') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self.assertIn('some-other-model is running', self.run_('install', 'main', code=3))
            self.serves(b'v1.0.0')
            self.assertTrue((self.root / name / TWO).is_dir())
        self.assertNotIn('downloading', self.run_('install', 'main'))
        self.serves(b'fix')

    def test_a_failure_part_way_leaves_the_old_version_and_resumes(self):
        self.run_('install', 'latest')
        name = self.main(b'fix', broken=TWO)
        self.assertIn('refused ' + TWO, self.run_('install', 'main', code=5))
        self.serves(b'v1.0.0')
        self.assertTrue((self.root / name / ONE).is_dir())
        self.release('v1.0.1')
        whole = self.root / 'v1.0.1'
        self.run_('install', 'latest')
        for path in (whole / TWO, whole / (TWO + '.release')):
            subprocess.run(['rm', '-r', str(path)], check=True)
        self.assertIn('(1 of 1)', self.run_('install', 'latest'))
        self.serves(b'v1.0.1')

    def test_changed_files_are_refused(self):
        self.run_('install', 'latest')
        self.main(b'fix')
        blob = self.mirror / 'blobs' / sha(b'\x7fELF serve fix')
        blob.write_bytes(b'\x7fELF serve fiX')
        self.assertIn('VERIFY_FAILED', self.run_('install', 'main', code=5))
        self.serves(b'v1.0.0')

    def test_a_folder_someone_else_made_is_not_used(self):
        (self.root / 'v1.0.0' / ONE).mkdir(parents=True)
        self.assertIn('move that folder away', self.run_('install', 'latest', code=3))
        self.assertFalse((self.root / 'current').exists())

    def test_bad_records_are_refused(self):
        for edit in ({'schema': 'x'}, {'base_release': '../x'}, {'reason': 'a\x1b[2Jb'}, {'models': []}, {'runtimes': {}},
                     {'models': [{'runtime_id': '../x', 'version': 'v3', 'approval_sha256': '0' * 64}]},
                     {'models': [{'runtime_id': ONE, 'version': 'v3', 'approval_sha256': '0' * 64}]}):
            self.main(b'fix', **edit)
            self.run_('install', 'main', code=5)
            self.assertFalse((self.root / 'current').exists())

    def test_usage(self):
        for args in (('install',), ('install', '../x'), ('install', ONE), ('install', 'v0.1.5'), ('check', 'main')):
            self.run_(*args, code=2)
        self.run_('install', 'v9.9.9', code=4)


if __name__ == '__main__':
    unittest.main()
