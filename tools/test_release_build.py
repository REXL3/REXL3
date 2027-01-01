"""A release that copies the tested build on main: what it publishes, and everything it must refuse."""
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools import assemble_release_notes as notes
from tools import attest_release as a
from tools import check_update as u
from tools import cut_release as c
from tools import release_build as b
from tools import release_manifest as r

REPO, VERSION, HEAD = 'REXL3/REXL3', 'v0.1.7', 'e' * 40
COMMIT, TREE = 'ab12cd34' * 5, 'b' * 40
SERVER, SOURCE = 'rexl3-serve-0.1.7-ab12cd34-linux-aarch64-sm121', 'rexl3-engine-source-0.1.7-ab12cd34.tar.gz'
ARCHIVE = f'rexl3-runtimes-{VERSION}.tar.gz'


class Api(c.Api):
    """GitHub with one approved and merged release pull request."""

    def __init__(self, merge, digests=True):
        self.merge, self.digests, self.repo = merge, digests, REPO
        self.ref = self.release = None
        self.data, self.calls = {}, []

    def assets(self):
        return [{'id': n, 'name': name, 'size': len(data), 'state': 'uploaded'} | ({'digest': 'sha256:' + b.sha(data)} if self.digests else {})
                for n, (name, data) in enumerate(sorted(self.data.items()), 1)]

    def get(self, path, raw=False, **_):
        if '/pulls?' in path:
            return [{'number': 9, 'merged_at': 'x', 'merge_commit_sha': self.merge, 'user': {'login': 'one'}, 'head': {'sha': HEAD}}]
        if '/reviews' in path:
            return [{'state': 'APPROVED', 'user': {'login': 'two'}, 'commit_id': HEAD}]
        if path.endswith('/immutable-releases'):
            return b'{"enabled": true}'
        if '/git/ref/tags/' in path:
            return self.ref and {'object': {'sha': self.ref, 'type': 'commit'}}
        if '/compare/' in path:
            return {'status': 'identical'}
        assert '/releases/' in path and c.DEV_REPO not in path, path
        return self.release and self.release | {'assets': self.assets()}

    def post(self, path, data, **_):
        self.calls.append(path.rpartition('/')[2])
        if path.endswith('/git/refs'):
            self.ref = data['sha']
            return {}
        self.release = {'id': 7, 'tag_name': data['tag_name'], 'draft': True, 'prerelease': False, 'immutable': True}
        return self.release

    def upload(self, release_id, name, data):
        self.data[name] = data
        return {'size': len(data)}

    def patch(self, path, data, **_):
        self.calls.append('publish')
        self.release |= data

    def download(self, path):
        return sorted(self.data.items())[int(path.rpartition('/')[2]) - 1][1]


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root, self.files = Path(tmp.name, 'repo'), Path(tmp.name, 'files')
        self.files.mkdir()
        for name, text in {'.github/CODEOWNERS': '* @one @two\n', 'crates/x.rs': 'fn x() {}\n', 'CHANGELOG.md': f'# Changelog\n\n## [{VERSION}]\n',
                           'tools/rexl3-install.sh': 'install\n', 'tools/rexl3-update.sh': 'update\n', f'releases/{VERSION}/NOTES.md': 'notes\n',
                           'updates/leaving.json': '{"schema": "rexl3.leaving.v1", "profiles": {}}\n'}.items():
            self.write(name, text)
        self.put(SERVER, b'server'), self.put(SOURCE, b'source'), self.put('rexl3-quant.tar.gz', b'quantizer')
        for name in b.SCRIPTS:
            self.put(name, (self.root / 'tools' / name).read_bytes())
        subprocess.run(['git', 'init', '-q', '-b', 'main', str(self.root)], check=True)
        self.commit()
        self.approvals = {rid: {'schema': b.APPROVAL, 'runtime_id': rid, 'version': n, 'source_commit': COMMIT, 'source_tree': TREE,
                                'bundle': {'sha256': b.sha(rid.encode()), 'bytes': len(rid)},
                                'engine_binaries': {'bin/rexl3-serve': {'asset': SERVER, 'sha256': b.sha(b'server')}}}
                          for n, rid in enumerate(('alpha-1.00', 'beta-2.00'), 1)}
        self.record = {'schema': 'rexl3.main-build.v1', 'base_release': 'v0.1.6', 'engine_commit': COMMIT, 'engine_digest': u.digest(self.root, 'HEAD'),
                       'quality': {'alpha': '1' * 64}, 'receipts': [{'build': 'PASS', 'baseline': 'PASS', 'head': COMMIT, 'tree': TREE,
                                                                     'choice': 'alpha', 'binary-sha256': b.sha(b'server')}]}
        self.manifest = {'schema': r.MANIFEST_SCHEMA, 'version': VERSION, 'notes': f'releases/{VERSION}/NOTES.md',
                         'engine': {'dev_commit': COMMIT, 'dev_tree': TREE,
                                    'artifacts': {p.name: b.sha(p.read_bytes()) for p in self.files.iterdir() if p.name != SOURCE},
                                    'source_archives': {SOURCE: {'sha256': b.sha(b'source'), 'bytes': 6}}}}
        self.pack()

    def write(self, name, text):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def put(self, name, data):
        (self.files / name).write_bytes(data)

    def commit(self):
        git = ['git', '-C', str(self.root), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid']
        subprocess.run([*git, 'add', '-A'], check=True)
        subprocess.run([*git, 'commit', '-qm', 'x', '--allow-empty'], check=True)
        self.head = subprocess.run([*git, 'rev-parse', 'HEAD'], check=True, capture_output=True, text=True).stdout.strip()

    def pack(self, extra=None):
        """The archive of self.approvals, and a record and manifest that name it."""
        members, rows = dict(extra or {}), []
        for rid, doc in self.approvals.items():
            raw = json.dumps(doc).encode()
            members |= {f"{rid}-v{doc['version']}-approval.json": raw, f"{rid}-v{doc['version']}-bundle.tar.gz": rid.encode()}
            rows.append({'runtime_id': rid, 'version': f"v{doc['version']}", 'approval_sha256': b.sha(raw)})
        (self.files / ARCHIVE).unlink(missing_ok=True)
        block = r.build_unified_runtimes_archive(members, self.files / ARCHIVE)
        self.record |= {'models': rows, 'runtimes': {key: block[key] for key in ('sha256', 'bytes')}}
        self.manifest |= {'runtime_assets': block, 'models': [row | {'family': 'f', 'model': row['runtime_id'].partition('-')[0]} for row in rows]}
        self.save()

    def save(self):
        self.write('updates/main.json', json.dumps(self.record))
        self.manifest['main_build'] = b.sha((self.root / 'updates/main.json').read_bytes())
        self.write(f'releases/{VERSION}/manifest.json', json.dumps(self.manifest))
        self.commit()

    def cut(self, mode='dry', api=None, files=True):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.cut(api or Api(self.head), REPO, VERSION, mode, repo_root=self.root, files=self.files if files else None)
        return out.getvalue()

    def refused(self, words, mode='dry', **kwargs):
        api = Api(self.head)
        with self.assertRaisesRegex(ValueError, words):
            self.cut(mode, api=api, **kwargs)
        self.assertEqual(api.calls, [], 'nothing may be written before a refusal')


class CutTest(Fixture):
    def test_publish_verify_and_attest_cover_exactly_the_named_files(self):
        for digests in (True, False):
            api = Api(self.head, digests)
            self.cut('publish', api=api)
            self.assertEqual(api.calls, ['refs', 'releases', 'publish'])
            self.assertEqual(api.data, {p.name: p.read_bytes() for p in self.files.iterdir()})
            self.assertEqual(api.ref, self.head)
            self.assertIn('VERIFIED', self.cut('verify', api=api, files=False))
            subjects = a.release_subjects(api, REPO, VERSION, self.root, self.head, self.head)
            self.assertEqual(dict(subjects), {name: b.sha(data) for name, data in api.data.items()})

    def test_the_dry_run_checks_the_folder_only_when_it_is_given(self):
        self.assertIn('FILES_OK 6 files', self.cut())
        self.assertNotIn('FILES_OK', self.cut(files=False))
        self.refused('needs --files', 'publish', files=False)

    def test_a_changed_missing_or_extra_file_is_refused(self):
        for name in sorted(p.name for p in self.files.iterdir()):
            keep = (self.files / name).read_bytes()
            self.put(name, keep + b'x')
            self.refused('differs from the manifest: ' + name, 'publish')
            (self.files / name).unlink()
            self.refused('exactly the release files: ' + name, 'publish')
            self.put(name, keep)
        self.put('other', b'')
        self.refused('exactly the release files: other', 'publish')

    def test_a_published_file_with_other_bytes_is_refused(self):
        for digests in (True, False):
            for name in (SERVER, SOURCE, ARCHIVE):
                api = Api(self.head, digests)
                self.cut('publish', api=api)
                api.data[name] = api.data[name][:-1] + b'?'
                with self.assertRaisesRegex(ValueError, 'published (file|engine source) differs from the manifest: ' + name):
                    self.cut('verify', api=api, files=False)

    def test_the_checkout_must_be_the_release_commit(self):
        old = self.head
        self.write('README.md', 'later\n')
        self.commit()
        with self.assertRaisesRegex(ValueError, 'the release commit is ' + old):
            self.cut(api=Api(old))
        self.write('README.md', 'not committed\n')
        self.refused('local changes')


class RecordTest(Fixture):
    def test_engine_source_that_was_not_tested_is_refused(self):
        self.write('crates/x.rs', 'fn y() {}\n')
        self.commit()
        self.refused('not the source that was tested')

    def test_a_record_that_moved_on_is_refused(self):
        self.write('updates/main.json', json.dumps(self.record | {'reason': 'newer'}))
        self.commit()
        self.refused('main_build is not the SHA-256')

    def test_each_part_of_the_record_must_fit(self):
        receipt = self.record['receipts'][0]
        for words, change in {
                'finish these quality runs before the release: alpha': {'quality': {'alpha': None}},
                'dev_commit is not': {'engine_commit': 'c' * 40},
                'not before this release': {'base_release': VERSION},
                'no gate receipt': {'receipts': []},
                'receipt of alpha did not pass': {'receipts': [receipt | {'baseline': 'FAIL'}]},
                'receipt of other did not pass': {'receipts': [receipt, receipt | {'choice': 'other', 'binary-sha256': '9' * 64}]},
                'tested server is not': {'receipts': [receipt | {'binary-sha256': '9' * 64}]},
                'not the ones of the build: beta-2.00': {'models': self.record['models'][:1]},
                'runtimes archive is not the one': {'runtimes': {'sha256': '9' * 64, 'bytes': 1}}}.items():
            with self.subTest(words):
                keep = copy.deepcopy(self.record)
                self.record |= change
                self.save()
                self.refused(words)
                self.record = keep

    def test_the_published_scripts_are_the_ones_on_main(self):
        self.write('tools/rexl3-update.sh', 'newer\n')
        self.commit()
        self.refused('rexl3-update.sh is not the one in tools/')

    def test_an_approval_of_another_build_or_server_is_refused(self):
        for words, change in {'not one of this build': {'source_commit': 'c' * 40}, 'names no server': {'engine_binaries': {}},
                              'does not publish': {'engine_binaries': {'bin/rexl3-serve': {'asset': 'other', 'sha256': b.sha(b'server')}}},
                              'digest differs': {'bundle': {'sha256': '9' * 64, 'bytes': len('beta-2.00')}}}.items():
            with self.subTest(words):
                keep = copy.deepcopy(self.approvals)
                self.approvals['beta-2.00'] |= change
                self.pack()
                self.refused(words)
                self.approvals = keep

    def test_a_file_the_approvals_do_not_name_is_refused(self):
        self.pack({'stray.txt': b'x'})
        self.refused('unexpected unified runtime archive member: stray.txt')


class ManifestTest(Fixture):
    def test_what_the_key_needs_and_excludes(self):
        self.assertEqual(r.validate_manifest(self.manifest, VERSION), self.manifest)

        def changed(edit):
            doc = copy.deepcopy(self.manifest)
            edit(doc)
            return doc
        for words, edit in {
                'needs runtime_assets': lambda d: d.pop('runtime_assets'),
                'no evidence_assets': lambda d: d.update(evidence_assets='dev-release'),
                'no engine_release_tag': lambda d: d['engine'].update(engine_release_tag='engine-v0.1.7-ab12cd34'),
                'the one engine source': lambda d: d['engine'].pop('source_archives'),
                'engine source archive of dev_commit': lambda d: d['engine'].update(dev_commit='c' * 40),
                'carries no model forward': lambda d: d['models'][0].update(carried_forward=False),
                'SHA-256|hash': lambda d: d.update(main_build='yes')}.items():
            with self.subTest(words), self.assertRaisesRegex(ValueError, words):
                r.validate_manifest(changed(edit), VERSION)
        with self.assertRaisesRegex(ValueError, 'incomplete manifest engine'):
            r.validate_manifest(changed(lambda d: d.pop('main_build')), VERSION)

    def test_the_notes_say_where_the_results_are(self):
        table = notes.supported_models_table(self.manifest, self.root)
        self.assertEqual(table.count('test results in `updates/main.json`'), 2)
        self.assertIn(self.manifest['main_build'], notes.provenance_section(self.manifest, self.root))
        listed = notes.assets_section(self.manifest, self.root)
        for name, digest in b.files(self.manifest).items():
            self.assertIn(f'`{name}` sha256 `{digest}`', listed)
        self.assertNotIn('sealed', listed)


if __name__ == '__main__':
    unittest.main()
