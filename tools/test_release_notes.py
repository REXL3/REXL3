"""assemble_release_notes.py: fragment parsing, template rendering, CHANGELOG entry, refusals."""
import tempfile
import unittest
from pathlib import Path

from tools import assemble_release_notes as n
from tools import release_evidence as e
from tools.test_approve_profile import SyntheticSeal
from tools.test_release_evidence import write, encoded, sha

VERSION = 'v0.1.0'
HEX40 = 'a' * 40
HEX64 = 'b' * 64
ENGINE_TAG = 'engine-v0.1.2-4208d848'
DEV_COMMIT = '4208d848' * 5


def manifest(version=VERSION):
    return {'schema': 'rexl3.release-manifest.v1', 'version': version,
            'engine': {'dev_commit': DEV_COMMIT, 'dev_tree': HEX40, 'engine_release_tag': ENGINE_TAG,
                       'artifacts': {'rexl3-serve.tar.gz': HEX64}},
            'models': [{'family': 'qwen3.8', 'model': 'qwen3.8-27b', 'version': 'v1',
                        'runtime_id': 'qwen38-27b-dflash2-exl3-4.00', 'approval_sha256': HEX64}],
            'notes': 'first release'}


class NotesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.template = self.root / 'docs/templates/RELEASE_NOTES.md'
        self.template.parent.mkdir(parents=True)
        self.template.write_text('# REXL3 v{{VERSION}} release notes\n\n## Highlights\n\n{{HIGHLIGHTS}}\n\n'
                                 '## New features and improvements\n\n{{NEW_FEATURES}}\n\n'
                                 '## Supported models\n\n{{SUPPORTED_MODELS}}\n\n## Assets and checksums\n\n{{ASSETS}}\n\n'
                                 '## Provenance\n\n{{PROVENANCE}}\n')
        self.fragments = self.root / 'changes/unreleased'
        self.fragments.mkdir(parents=True)
        write(self.root, 'changes/unreleased/slug.md', b'## Highlights\n- First release.\n## New features and improvements\n- Faster.\n')
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(manifest()))

    def test_assembles_notes_and_changelog(self):
        code = n.assemble(str(self.root), VERSION)
        self.assertEqual(code, 0)
        notes = (self.root / f'releases/{VERSION}/NOTES.md').read_text()
        self.assertIn('First release.', notes)
        self.assertIn('Faster.', notes)
        self.assertIn('qwen3.8/qwen3.8-27b v1', notes)
        self.assertIn('rexl3-serve.tar.gz', notes)
        self.assertIn(DEV_COMMIT, notes)
        self.assertIn('All models are sealed from the same dev engine release commit.', notes)
        changelog = (self.root / 'CHANGELOG.md').read_text()
        self.assertIn(f'[{VERSION}]', changelog)
        self.assertIn('First release.', changelog)
        self.assertIn('- Models: qwen3.8/qwen3.8-27b v1.', changelog)
        self.assertNotIn('vv1', changelog)

    def test_provenance_lists_each_carried_models_own_engine_commit(self):
        doc = manifest()
        doc['models'][0].update(carried_forward=True,
                                qualified_engine_release_tag='engine-v0.1.1-99999999',
                                qualification_tier='T0', scope_diff_base=HEX40)
        doc['models'].append({'family': 'qwen3.8', 'model': 'qwen3.8-flash-next', 'version': 'v1',
                              'runtime_id': 'qwen38-flash-next-exl3-3.05', 'approval_sha256': HEX64})
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(doc))
        tree = self.root / 'runtimes/qwen3.8/qwen3.8-27b/v1'
        write(tree, 'approval.json', encoded({'source_commit': HEX40}))
        self.assertEqual(n.assemble(str(self.root), VERSION), 0)
        notes = (self.root / f'releases/{VERSION}/NOTES.md').read_text()
        self.assertIn(f'Models sealed from the engine dev commit `{DEV_COMMIT}`: qwen3.8/qwen3.8-flash-next v1.', notes)
        self.assertIn(f'qwen3.8/qwen3.8-27b v1 carries forward its previously sealed approval at commit `{HEX40}`', notes)
        self.assertIn('engine release `engine-v0.1.1-99999999`', notes)

    def test_profiles_that_leave_are_listed_until_they_are_gone(self):
        self.template.write_text(self.template.read_text().replace('## Supported models', '{{LEAVING}}\n\n## Supported models'))
        manifest_ = n.validate_manifest(manifest(), VERSION)
        fragments = n.parse_fragments(self.fragments)

        def notes(**edit):
            entry = {'runtime_id': 'example-7b', 'reason': 'Another one does the same', 'use': {'profile': 'example-8b-single', 'runtime_id': 'example-8b',
                     'why': 'same memory, twice the context'}, 'issue': 7, 'announced': '2027-01-01', 'announced_after': 'v0.0.8', 'until': '2027-03-01',
                     'last_release': None, 'left': None, 'urgent': None} | edit
            write(self.root, 'updates/leaving.json', encoded({'schema': 'rexl3.leaving.v1', 'profiles': {'example-7b-single': entry} if edit != {'none': 1} else {}}))
            return n.render(self.template.read_text(), VERSION, manifest_, fragments, repo_root=self.root)
        plain = n.render(self.template.read_text(), VERSION, manifest_, fragments, repo_root=self.root)
        self.assertNotIn('Leaving', plain)
        self.assertIn('Faster.\n\n## Supported models', plain)
        self.assertEqual(notes(none=1), plain)
        self.assertIn('## Leaving\n\n- `example-7b-single` stays in releases until at least 2027-03-01. Use `example-8b-single` instead: same memory, twice the '
                      'context. Reason: Another one does the same (#7).\n\n## Supported models', notes(use={'profile': 'example-8b-single', 'runtime_id': 'example-8b',
                                                                                                         'why': 'same memory, twice the context'}))
        gone = {'left': '2027-03-02', 'last_release': 'v0.0.9'}
        self.assertNotIn('Leaving', notes(**gone))                        # it left before the last release: said already
        write(self.root, 'releases/v0.0.9/manifest.json', b'{}')
        self.assertIn('- `example-7b-single` is not in this release. Its last release is v0.0.9, which stays installable. Nothing replaces it. '
                      'Reason: Its licence was withdrawn (#7).', notes(**gone, use=None, urgent='Its licence was withdrawn'))

    def test_repeat_assembly_is_idempotent(self):
        n.assemble(str(self.root), VERSION)
        before = (self.root / f'releases/{VERSION}/NOTES.md').read_bytes()
        self.assertEqual(n.assemble(str(self.root), VERSION), 0)
        self.assertEqual((self.root / f'releases/{VERSION}/NOTES.md').read_bytes(), before)
        # a different entry for the same version is refused, never overwritten
        (self.root / 'CHANGELOG.md').write_text('# Changelog\n\n## [v0.1.0] - 2026-10-26\n\ndifferent\n')
        with self.assertRaisesRegex(ValueError, 'different entry'):
            n.assemble(str(self.root), VERSION)

    def test_unknown_heading_is_refused(self):
        write(self.root, 'changes/unreleased/bad.md', b'## Highlights\n- ok.\n## Random\n- no.\n')
        with self.assertRaisesRegex(ValueError, 'unknown heading'):
            n.assemble(str(self.root), VERSION)

    def test_empty_fragment_is_refused(self):
        write(self.root, 'changes/unreleased/empty.md', b'')
        with self.assertRaisesRegex(ValueError, 'empty fragment'):
            n.assemble(str(self.root), VERSION)

    def test_fragment_without_heading_is_refused(self):
        write(self.root, 'changes/unreleased/nohead.md', b'just prose\n')
        with self.assertRaisesRegex(ValueError, 'no recognized ## heading'):
            n.assemble(str(self.root), VERSION)

    def test_duplicate_slug_is_refused(self):
        write(self.root, 'changes/unreleased/slug.md', b'## Highlights\n- one.\n')
        write(self.root, 'changes/unreleased/slug-2.md', b'## Highlights\n- two.\n')
        n.assemble(str(self.root), VERSION)

    def test_the_rules_readme_is_not_a_fragment(self):
        # changes/unreleased/README.md documents the fragment rules with headings of its own; it used to be read
        # as a fragment and refused every assembly with "unknown heading".
        rules = Path(n.__file__).resolve().parent.parent / 'changes/unreleased/README.md'
        self.assertTrue(rules.is_file())
        write(self.root, 'changes/unreleased/README.md', rules.read_bytes())
        write(self.root, 'changes/unreleased/qwen3.8-27b.md', b'## Known issues\n- A dotted slug is a fragment.\n')
        self.assertEqual(n.assemble(str(self.root), VERSION), 0)
        notes = (self.root / f'releases/{VERSION}/NOTES.md').read_text()
        self.assertIn('First release.', notes)
        self.assertNotIn('When a fragment is required', notes)
        self.assertIn('- A dotted slug is a fragment.', n.parse_fragments(self.fragments)['KNOWN_ISSUES'])

    def test_a_file_not_named_as_a_slug_is_refused(self):
        for name in ('Fix_Thing.md', 'Readme.md', 'bad--slug.md'):
            with self.subTest(name=name):
                path = self.fragments / name
                path.write_bytes(b'## Bug fixes\n- a fix.\n')
                with self.assertRaisesRegex(ValueError, 'not a lowercase kebab-case'):
                    n.assemble(str(self.root), VERSION)
                path.unlink()

    def test_only_the_rules_readme_is_no_fragments(self):
        (self.fragments / 'slug.md').unlink()
        write(self.root, 'changes/unreleased/README.md', b'# Release-notes fragments\n\n## Rules\n\n- rules.\n')
        with self.assertRaisesRegex(ValueError, 'no fragments'):
            n.assemble(str(self.root), VERSION)

    def test_manifest_schema_is_enforced(self):
        bad = manifest()
        bad['engine']['dev_commit'] = 'short'
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(bad))
        with self.assertRaises(ValueError):
            n.assemble(str(self.root), VERSION)


class EvidenceColumnTest(unittest.TestCase):
    """The Evidence column and the Assets section, with and without `evidence_assets: "dev-release"`."""
    FAMILY, MODEL = 'qwen3.8', 'qwen3.8-27b'
    FREE_TEXT = 'synthetic-demo-v1-evidence.tar.gz'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'prod'
        seal = SyntheticSeal(self.tmp.name)
        approval, self.approval, _ = seal.published_fixture_model(self.FAMILY, self.MODEL)
        self.approval_bytes = approval.read_bytes()
        write(self.root / 'runtimes' / self.FAMILY / self.MODEL / 'v1', 'approval.json', self.approval_bytes)
        self.doc = manifest()
        self.doc['models'][0].update(runtime_id='synthetic-demo', approval_sha256=sha(self.approval_bytes),
                                     evidence=self.FREE_TEXT)
        template = Path(n.__file__).resolve().parent.parent / 'docs/templates/RELEASE_NOTES.md'
        write(self.root, 'docs/templates/RELEASE_NOTES.md', template.read_bytes())
        write(self.root, 'changes/unreleased/slug.md', b'## Highlights\n- A release.\n')
        self.save()

    def save(self):
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(self.doc))

    def notes(self):
        self.assertEqual(n.assemble(str(self.root), VERSION), 0)
        return (self.root / f'releases/{VERSION}/NOTES.md').read_text()

    def test_without_the_key_the_column_and_the_assets_are_unchanged(self):
        row = f'| qwen3.8/qwen3.8-27b |  |  |  |  |  |  | {self.FREE_TEXT} |'
        approval_line = f"- qwen3.8/qwen3.8-27b v1: approval sha256 `{self.doc['models'][0]['approval_sha256']}`"
        self.assertEqual(n.supported_models_table(self.doc).splitlines()[2], row)
        self.assertEqual(n.assets_section(self.doc),
                         f'- `rexl3-serve.tar.gz` sha256 `{HEX64}`\n' + approval_line)
        # the production tree is not read for a manifest without the key
        self.assertEqual(n.assets_section(self.doc, self.root / 'absent'), n.assets_section(self.doc))
        notes = self.notes()
        self.assertIn(row + '\n', notes)
        self.assertIn(approval_line + '\n', notes)
        self.assertNotIn('development release `', notes.split('## Assets and checksums')[1].split('## Provenance')[0])
        self.assertNotIn('not published', notes)

    def test_with_the_key_the_notes_name_the_sealed_archive_and_say_it_is_not_published(self):
        self.doc['evidence_assets'] = 'dev-release'
        self.save()
        notes = self.notes()
        evidence = self.approval['evidence_asset']
        table = notes.split('## Supported models')[1].split('## New features')[0]
        self.assertIn('| not a release asset; see Assets and checksums |', table)
        # the manifest's free-text asset name is never shown as if it were a download
        self.assertNotIn(self.FREE_TEXT, notes)
        assets = notes.split('## Assets and checksums')[1].split('## Provenance')[0]
        self.assertIn(f"- qwen3.8/qwen3.8-27b v1: approval sha256 `{sha(self.approval_bytes)}`; qualification evidence "
                      f"`{evidence['archive']}` sha256 `{evidence['sha256']}` ({evidence['bytes']} bytes), bound by the "
                      f"sealed approval and held on the private development release `{self.approval['approve_tag']}`\n",
                      assets)
        self.assertIn('are not published with this release and cannot be downloaded from it', assets)
        self.assertIn('available to the maintainers', assets)
        self.assertEqual(self.notes(), notes)  # idempotent

    def test_with_the_key_the_approval_must_be_the_one_the_manifest_pins(self):
        self.doc['evidence_assets'] = 'dev-release'
        self.save()
        tree = self.root / 'runtimes' / self.FAMILY / self.MODEL / 'v1'
        other = dict(self.approval, evidence_asset=dict(self.approval['evidence_asset'], sha256='0' * 64))
        (tree / 'approval.json').write_bytes(encoded(other))
        with self.assertRaisesRegex(ValueError, 'local approval bytes differ from the manifest'):
            n.assemble(str(self.root), VERSION)
        (tree / 'approval.json').unlink()
        with self.assertRaises((ValueError, OSError)):
            n.assemble(str(self.root), VERSION)
        self.assertFalse((self.root / f'releases/{VERSION}/NOTES.md').exists())
        with self.assertRaisesRegex(ValueError, 'need the production tree'):
            n.assets_section(self.doc)
        with self.assertRaisesRegex(ValueError, 'need the production tree'):
            n.supported_models_table(self.doc)

    def test_an_invalid_value_is_refused(self):
        self.doc['evidence_assets'] = 'private'
        self.save()
        with self.assertRaisesRegex(ValueError, 'invalid evidence_assets'):
            n.assemble(str(self.root), VERSION)
        with self.assertRaisesRegex(ValueError, 'invalid evidence_assets'):
            n.assets_section(self.doc, self.root)


if __name__ == '__main__':
    unittest.main()
