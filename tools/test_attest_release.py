"""attest_release.py: published release assets checked against the release commit, mocked at the API boundary."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import attest_release as a
from tools import cut_release as c
from tools.test_cut_release import MERGE, PR_HEAD, REPO, VERSION, CutFixture, FakeApi, PUBLISHED_NAMES
from tools.test_release_evidence import encoded, sha, write

MAIN = 'f' * 40


class PublishedApi(FakeApi):
    """FakeApi after a --publish: the product release's uploaded bytes are downloadable."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.compare_status = 'ahead'
        self.replaced = {}

    def get(self, path, raw=False, **kwargs):
        if path.startswith(f'/repos/{REPO}/releases/assets/'):
            asset_id = int(path.rsplit('/', 1)[1])
            name = next(asset['name'] for asset in self.releases[VERSION]['assets'] if asset['id'] == asset_id)
            return self.replaced.get(name, dict(self.uploads)[name])
        if path.startswith(f'/repos/{REPO}/compare/'):
            self.compared = path
            return {'status': self.compare_status}
        return super().get(path, raw=raw, **kwargs)


class AttestReleaseTest(CutFixture):
    def setUp(self):
        super().setUp()
        self.published = PublishedApi(self.fixtures, [{'state': 'APPROVED', 'commit_id': PR_HEAD,
                                                       'user': {'login': 'am423'}}])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.cut(self.published, REPO, VERSION, 'publish', repo_root=str(self.root)), 0)
        self.release = self.published.releases[VERSION]
        self.release['immutable'] = True

    def subjects(self, release_commit=MERGE):
        return a.release_subjects(self.published, REPO, VERSION, str(self.root), release_commit, MAIN)

    def test_every_published_asset_is_a_subject_with_its_uploaded_digest(self):
        subjects = self.subjects()
        self.assertEqual({name for name, _ in subjects}, PUBLISHED_NAMES)
        self.assertEqual(dict(subjects), {name: sha(data) for name, data in self.published.uploads})
        self.assertEqual([name for name, _ in subjects], sorted(PUBLISHED_NAMES))
        self.assertEqual(self.published.compared, f'/repos/{REPO}/compare/{MERGE}...{MAIN}')

    def test_expected_digests_come_from_the_release_commit(self):
        manifest = c.check_local_main(str(self.root), VERSION)
        expected = a.expected_digests(manifest, str(self.root))
        approval_hash = sha(self.approval.read_bytes())
        self.assertEqual(expected['synthetic-demo-v1-approval.json'], approval_hash)
        self.assertEqual(expected['synthetic-demo-v1-bundle.tar.gz'], self.doc['bundle']['sha256'])
        self.assertEqual(expected['synthetic-demo-v1-source.tar.gz'], self.doc['source_asset']['sha256'])
        self.assertEqual(expected['synthetic-demo-v1-engine-source.tar.gz'], self.doc['engine_source_asset']['sha256'])
        self.assertEqual(expected['synthetic-demo-v1-evidence.tar.gz'], self.doc['evidence_asset']['sha256'])
        self.assertEqual(expected['rexl3-serve.tar.gz'], self.engine_digest)

    def test_refuses_a_release_that_is_not_immutable(self):
        for value in (False, None, 'true'):
            self.release['immutable'] = value
            with self.assertRaisesRegex(ValueError, 'not immutable'):
                self.subjects()
        del self.release['immutable']
        with self.assertRaisesRegex(ValueError, 'not immutable'):
            self.subjects()

    def test_refuses_a_draft_or_prerelease(self):
        self.release['prerelease'] = True
        with self.assertRaisesRegex(ValueError, 'draft or a prerelease'):
            self.subjects()

    def test_refuses_replaced_asset_bytes(self):
        self.published.replaced['synthetic-demo-v1-bundle.tar.gz'] = b'not the sealed bundle'
        asset = next(x for x in self.release['assets'] if x['name'] == 'synthetic-demo-v1-bundle.tar.gz')
        asset['size'] = len(b'not the sealed bundle')
        asset['digest'] = 'sha256:' + sha(b'not the sealed bundle')
        with self.assertRaisesRegex(ValueError, 'asset bytes differ from the release commit: synthetic-demo-v1-bundle'):
            self.subjects()

    def test_refuses_a_github_digest_that_disagrees(self):
        asset = next(x for x in self.release['assets'] if x['name'] == 'rexl3-serve.tar.gz')
        asset['digest'] = 'sha256:' + '0' * 64
        with self.assertRaisesRegex(ValueError, 'GitHub asset digest differs'):
            self.subjects()

    def test_refuses_a_size_that_disagrees(self):
        asset = next(x for x in self.release['assets'] if x['name'] == 'rexl3-serve.tar.gz')
        asset['size'] += 1
        with self.assertRaisesRegex(ValueError, 'asset size differs'):
            self.subjects()

    def test_refuses_an_extra_or_missing_asset(self):
        extra = dict(self.release['assets'][0], id=999, name='extra.bin')
        self.release['assets'].append(extra)
        with self.assertRaisesRegex(ValueError, 'published assets differ from the release commit: extra.bin'):
            self.subjects()
        self.release['assets'] = self.release['assets'][:-2]
        with self.assertRaisesRegex(ValueError, 'published assets differ'):
            self.subjects()

    def test_refuses_a_tag_that_is_not_the_checked_out_commit(self):
        with self.assertRaisesRegex(ValueError, 'tag does not point at the checked-out release commit'):
            self.subjects(release_commit='a' * 40)

    def test_refuses_a_release_commit_main_does_not_contain(self):
        for status in ('behind', 'diverged', None):
            self.published.compare_status = status
            with self.assertRaisesRegex(ValueError, 'main does not contain the release commit'):
                self.subjects()
        self.published.compare_status = 'identical'
        self.assertEqual(len(self.subjects()), len(PUBLISHED_NAMES))

    def test_refuses_a_sealed_approval_that_differs_from_the_manifest(self):
        tree = self.root / 'runtimes' / 'qwen3.8' / 'qwen3.8-27b' / 'v1'
        doc = json.loads((tree / 'approval.json').read_text())
        doc['approved_by'] = 'someone-else'
        write(tree, 'approval.json', encoded(doc))
        with self.assertRaisesRegex(ValueError, 'sealed approval differs from the manifest hash'):
            self.subjects()

    def test_refuses_a_manifest_engine_digest_the_asset_does_not_have(self):
        self.manifest['engine']['artifacts'] = {'rexl3-serve.tar.gz': '1' * 64}
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(self.manifest))
        with self.assertRaisesRegex(ValueError, 'asset bytes differ from the release commit: rexl3-serve.tar.gz'):
            self.subjects()

    def test_refuses_an_engine_binary_whose_sealed_digest_disagrees_with_the_manifest(self):
        manifest = c.check_local_main(str(self.root), VERSION)
        tree = self.root / 'runtimes' / 'qwen3.8' / 'qwen3.8-27b' / 'v1'
        doc = json.loads((tree / 'approval.json').read_text())
        doc['engine_binaries'] = {'bin/rexl3-serve': {'asset': 'rexl3-serve.tar.gz', 'sha256': '2' * 64}}
        with patch.object(a.e, 'load_json', return_value=doc), \
                patch.object(a.e, 'sha256_file', return_value=manifest['models'][0]['approval_sha256']), \
                patch.object(a.e, 'validate_engine_binaries'), \
                patch.object(a.c, 'model_assets', return_value=set()):
            with self.assertRaisesRegex(ValueError, 'two digests for one release asset: rexl3-serve.tar.gz'):
                a.expected_digests(manifest, str(self.root))

    def test_refuses_an_unsafe_asset_name(self):
        self.manifest['engine']['artifacts'] = {'bad name\nx': self.engine_digest}
        with self.assertRaisesRegex(ValueError, 'unsafe release asset name'):
            a.expected_digests(self.manifest, str(self.root))

    def test_refuses_an_invalid_version_or_commit(self):
        with self.assertRaisesRegex(ValueError, 'invalid product version'):
            a.release_subjects(self.published, REPO, 'v0.1', str(self.root), MERGE, MAIN)
        with self.assertRaises(ValueError):
            a.release_subjects(self.published, REPO, VERSION, str(self.root), 'HEAD', MAIN)

    def test_main_writes_the_subjects_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'subjects.sha256'
            stdout = io.StringIO()
            with patch.object(a.c, 'Api', return_value=self.published), contextlib.redirect_stdout(stdout):
                code = a.main(['--version', VERSION, '--repo', REPO, '--repo-root', str(self.root),
                               '--release-commit', MERGE, '--main-commit', MAIN, '--out', str(out), '--token', 't'])
            self.assertEqual(code, 0)
            lines = out.read_text().splitlines()
            self.assertEqual(lines, [f'{sha(data)}  {name}' for name, data in sorted(self.published.uploads)])
            self.assertIn(f'SUBJECTS_OK {VERSION} {len(PUBLISHED_NAMES)} asset(s) at {MERGE}', stdout.getvalue())

    def test_main_refuses_without_writing(self):
        self.release['immutable'] = False
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'subjects.sha256'
            stderr = io.StringIO()
            with patch.object(a.c, 'Api', return_value=self.published), contextlib.redirect_stderr(stderr):
                code = a.main(['--version', VERSION, '--repo', REPO, '--repo-root', str(self.root),
                               '--release-commit', MERGE, '--main-commit', MAIN, '--out', str(out), '--token', 't'])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())
            self.assertIn('ATTEST_REFUSED: release is not immutable', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
