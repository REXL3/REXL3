"""One unified runtime archive for every model: manifest block, deterministic builder, hardened verifier,
and the cut/attest/notes paths that publish it instead of three assets per model.

Every asset the old layout published per model (the sealed approval, the runtime bundle and the wrapper
corresponding source) still travels with the release and is still checked against its sealed approval: it
is a member of one deterministic archive instead of a separate release asset.
"""
import contextlib
import gzip
import hashlib
import io
import json
import shutil
import tarfile
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest.mock import patch

from tools import assemble_release_notes as n
from tools import attest_release as a
from tools import cut_release as c
from tools import release_evidence as e
from tools import release_manifest as rm
from tools import test_cut_release as tcr
from tools.test_approve_profile import SyntheticSeal
from tools.test_cut_release import (FakeApi, MERGE, PR_HEAD, REPO, MODEL as FIRST_MODEL, FAMILY)
from tools.test_release_evidence import encoded, sha, write
from tools.test_release_manifest import base_manifest

VERSION = 'v0.1.5'
DEV = 'REXL3/REXL3-dev'
SECOND = ('qwen3.8', 'qwen3.8-flash-next')
MODELS = ((FAMILY, FIRST_MODEL, 'v1'), (SECOND[0], SECOND[1], 'v2'))
HEX64 = 'd' * 64
ENGINE_ARTIFACTS = {'rexl3-serve': b'SYNTHETIC SERVE\n', 'rexl3-cluster': b'SYNTHETIC CLUSTER\n',
                    'rexl3-install.sh': b'#!/bin/sh\n# SYNTHETIC TEST ONLY\n'}
# The changelog fragment this change shipped with, as it stood in changes/unreleased/ before the v0.1.5 cut
# consumed it. Pinned here so the parser check does not depend on the folder still holding it after a release.
OWN_FRAGMENT_NAME = 'unified-runtime-assets.md'
OWN_FRAGMENT = (
    '## New features and improvements\n'
    '\n'
    '- Added optional `runtime_assets` manifest support (`rexl3-runtimes-v<X.Y.Z>.tar.gz`) to collapse public'
    ' GitHub Releases to 5 shared assets regardless of model count, verifying outer and every inner sealed member'
    ' on publish and attestation while keeping `v0.1.0`\u2013`v0.1.4` verification unchanged (#224).\n'
)


# --- pure helpers -------------------------------------------------------------------------------

def runtime_block(version=VERSION, **fields):
    block = {'archive': f'rexl3-runtimes-{version}.tar.gz', 'sha256': HEX64, 'bytes': 1024}
    block.update(fields)
    return block


def manifest_with(version=VERSION, **block):
    doc = base_manifest()
    doc['version'] = version
    doc['engine']['engine_release_tag'] = 'engine-v0.1.1-11111111'
    doc['engine']['dev_commit'] = '11111111' * 5
    doc['engine']['artifacts']['rexl3-install.sh'] = HEX64
    doc['runtime_assets'] = runtime_block(version, **block)
    return doc


def regular(name, data, mode=0o644, mtime=0, uid=0):
    info = tarfile.TarInfo(name)
    info.size, info.mode, info.mtime = len(data), mode, mtime
    info.uid, info.gid, info.uname, info.gname = uid, 0, '', ''
    info.type = tarfile.REGTYPE
    return info, data


def handcrafted(members, gzip_name=''):
    """Tar+gzip bytes from (TarInfo, bytes|None) pairs, so a hostile member shape can be built."""
    out = io.BytesIO()
    with gzip.GzipFile(filename=gzip_name, mode='wb', fileobj=out, mtime=0, compresslevel=9) as compressed:
        with tarfile.open(fileobj=compressed, mode='w', format=tarfile.GNU_FORMAT) as tar:
            for info, data in members:
                tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return out.getvalue()


def summaries(archive):
    """[(name, type, linkname)] of a tar's headers, for asserting a hostile archive was built as intended."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        return [(m.name, m.type, m.linkname) for m in tar]


def members_of(archive):
    """{name: bytes} of an archive's regular members."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode='r:gz') as tar:
        return {m.name: tar.extractfile(m).read() for m in tar if m.isfile()}


class RuntimeAssetsKeyTest(unittest.TestCase):
    """The optional top-level `runtime_assets` block: exact shape, bound name, no collisions."""

    def test_a_manifest_without_the_key_is_unchanged(self):
        doc = base_manifest()
        self.assertNotIn('runtime_assets', doc)
        self.assertIsNone(rm.runtimes_unified(doc))
        self.assertEqual(rm.validate_manifest(doc, doc['version']), doc)

    def test_the_block_is_accepted_and_returned(self):
        doc = manifest_with()
        self.assertEqual(rm.validate_manifest(doc, VERSION), doc)
        self.assertEqual(rm.runtimes_unified(doc), doc['runtime_assets'])
        # the returned record is the manifest's own, not a rewrite of it
        self.assertIs(rm.runtimes_unified(doc), doc['runtime_assets'])

    def test_the_archive_name_is_bound_to_the_manifest_version(self):
        for name in ('rexl3-runtimes-v0.1.4.tar.gz', 'rexl3-runtimes-0.1.5.tar.gz', 'rexl3-runtimes-v0.1.5.tgz',
                     'rexl3-runtimes-v0.1.5.tar.gz.bak', 'rexl3-runtimes-v0.1.5.tar', 'runtime-assets.tar.gz',
                     'dir/rexl3-runtimes-v0.1.5.tar.gz', '../rexl3-runtimes-v0.1.5.tar.gz', ''):
            with self.subTest(name=name):
                doc = manifest_with(archive=name)
                with self.assertRaises(ValueError):
                    rm.validate_manifest(doc, VERSION)
                with self.assertRaises(ValueError):
                    rm.runtimes_unified(doc)

    def test_a_bad_sha256_or_size_is_refused(self):
        for field, value in (('sha256', 'D' * 64), ('sha256', 'd' * 63), ('sha256', 'd' * 65), ('sha256', None),
                             ('sha256', 7), ('bytes', True), ('bytes', False), ('bytes', 0), ('bytes', -1),
                             ('bytes', 8.0), ('bytes', '8'), ('bytes', None)):
            with self.subTest(field=field, value=value):
                doc = manifest_with(**{field: value})
                with self.assertRaises(ValueError):
                    rm.validate_manifest(doc, VERSION)
                with self.assertRaises(ValueError):
                    rm.runtimes_unified(doc)

    def test_the_block_must_have_exactly_the_three_keys(self):
        for block in (lambda: dict(runtime_block(), extra='x'), lambda: {'archive': f'rexl3-runtimes-{VERSION}.tar.gz'},
                      lambda: {k: v for k, v in runtime_block().items() if k != 'bytes'}, lambda: 'dev-release',
                      lambda: None, lambda: [runtime_block()]):
            doc = base_manifest()
            doc['version'] = VERSION
            doc['runtime_assets'] = block()
            with self.subTest(block=doc['runtime_assets']):
                with self.assertRaises(ValueError):
                    rm.validate_manifest(doc, VERSION)

    def test_an_archive_name_that_collides_with_an_engine_asset_is_refused(self):
        name = f'rexl3-runtimes-{VERSION}.tar.gz'
        doc = base_manifest()
        doc['version'] = VERSION
        doc['runtime_assets'] = runtime_block()
        doc['engine']['artifacts'] = {'rexl3-install.sh': HEX64, name: HEX64}
        with self.assertRaisesRegex(ValueError, 'collides'):
            rm.validate_manifest(doc, VERSION)
        with self.assertRaisesRegex(ValueError, 'collides'):
            rm.runtimes_unified(doc)
        # engine.source_archives names are their own closed shape, so that name can never collide;
        # the block's own check still refuses one placed there on an unvalidated manifest.
        doc = base_manifest()
        doc['version'] = VERSION
        doc['engine']['artifacts']['rexl3-install.sh'] = HEX64
        doc['runtime_assets'] = runtime_block()
        doc['engine'][rm.SOURCE_ARCHIVES] = {name: {'sha256': HEX64, 'bytes': 8}}
        with self.assertRaisesRegex(ValueError, 'collides'):
            rm.runtimes_unified(doc)
        with self.assertRaises(ValueError):
            rm.validate_manifest(doc, VERSION)

    def test_missing_installer_in_engine_artifacts_is_refused(self):
        doc = manifest_with()
        del doc['engine']['artifacts']['rexl3-install.sh']
        with self.assertRaisesRegex(ValueError, 'rexl3-install.sh'):
            rm.validate_manifest(doc, VERSION)
        with self.assertRaisesRegex(ValueError, 'rexl3-install.sh'):
            rm.runtimes_unified(doc)

    def test_the_key_inside_engine_or_a_model_entry_is_refused(self):
        doc = manifest_with()
        del doc['runtime_assets']
        doc['engine']['runtime_assets'] = runtime_block()
        with self.assertRaisesRegex(ValueError, 'top-level manifest key, not an engine key'):
            rm.validate_manifest(doc, VERSION)
        doc = manifest_with()
        del doc['runtime_assets']
        doc['models'][0]['runtime_assets'] = runtime_block()
        with self.assertRaisesRegex(ValueError, 'top-level manifest key, not a model key'):
            rm.validate_manifest(doc, VERSION)

    def test_a_misspelt_key_is_refused_instead_of_ignored(self):
        for key in ('runtime_asset', 'runtime-assets', 'Runtime_Assets', 'runtimeAssets', 'runtimes_assets',
                    'runtime_assets '):
            doc = manifest_with()
            del doc['runtime_assets']
            doc[key] = runtime_block()
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'unknown top-level manifest key'):
                rm.validate_manifest(doc, VERSION)

    def test_the_helper_validates_a_manifest_it_was_handed_unvalidated(self):
        for block in ({'archive': f'rexl3-runtimes-{VERSION}.tar.gz', 'sha256': 'nope', 'bytes': 4},
                      {'archive': 'rexl3-runtimes-v9.9.9.tar.gz', 'sha256': HEX64, 'bytes': 4},
                      {'archive': f'rexl3-runtimes-{VERSION}.tar.gz', 'sha256': HEX64, 'bytes': 0}):
            with self.subTest(block=block), self.assertRaises(ValueError):
                rm.runtimes_unified({'version': VERSION, 'runtime_assets': block})

    def test_a_legacy_manifest_that_carries_only_known_keys_still_validates(self):
        doc = base_manifest()
        self.assertIn(rm.RUNTIME_ASSETS, rm.TOP_LEVEL_KEYS)
        self.assertEqual(rm.validate_manifest(doc, doc['version']), doc)


class ArchiveBuilderTest(unittest.TestCase):
    """The builder is deterministic and refuses anything but flat, regular members."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.entries = {'b-model-v1-bundle.tar.gz': b'BUNDLE-B\n', 'a-model-v1-approval.json': b'{}\n',
                        'a-model-v1-source.tar.gz': b'SOURCE-A\n'}

    def build(self, entries, name='out.tar.gz'):
        return rm.build_unified_runtimes_archive(entries, self.dir / name)

    def test_the_same_members_give_byte_identical_archives(self):
        first = self.build(self.entries, 'first.tar.gz')
        shuffled = dict(reversed(list(self.entries.items())))
        second = self.build(shuffled, 'second.tar.gz')
        self.assertEqual(first['sha256'], second['sha256'])
        self.assertEqual(first['bytes'], second['bytes'])
        self.assertEqual((self.dir / 'first.tar.gz').read_bytes(), (self.dir / 'second.tar.gz').read_bytes())

    def test_the_record_describes_the_written_file(self):
        record = self.build(self.entries, 'rexl3-runtimes-v0.1.5.tar.gz')
        data = (self.dir / 'rexl3-runtimes-v0.1.5.tar.gz').read_bytes()
        self.assertEqual(record, {'archive': 'rexl3-runtimes-v0.1.5.tar.gz', 'sha256': sha(data), 'bytes': len(data)})
        self.assertEqual(rm.runtimes_unified({'version': VERSION, 'runtime_assets': record}), record)

    def test_the_gzip_and_tar_headers_carry_no_time_or_owner(self):
        self.build(self.entries)
        data = (self.dir / 'out.tar.gz').read_bytes()
        self.assertEqual(data[:10], b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff')  # mtime 0, no name, max compression
        with tarfile.open(fileobj=io.BytesIO(data), mode='r:gz') as tar:
            for member in tar:
                self.assertEqual((member.mtime, member.uid, member.gid, member.uname, member.gname, member.mode),
                                 (0, 0, 0, '', '', 0o644))
                self.assertTrue(member.isfile())
            self.assertEqual([member.name for member in tar.getmembers()], sorted(self.entries))

    def test_unsafe_or_non_flat_member_names_are_refused(self):
        for name in ('../escape', 'dir/member', '/absolute', '.hidden', 'a..b', '', 'x' * 300, 'a\x00b', 'a b'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.build({name: b'x'})

    def test_an_empty_or_non_bytes_member_set_is_refused(self):
        for entries in ({}, {'a': 'text'}, {'a': None}):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                self.build(entries)

    def test_an_existing_destination_is_never_overwritten(self):
        self.build(self.entries)
        with self.assertRaises(FileExistsError):
            self.build(self.entries)


class ArchiveVerifierTest(unittest.TestCase):
    """The verifier refuses every member shape and every difference from the sealed expectations."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.entries = {'one-bundle.tar.gz': b'BUNDLE\n', 'one-approval.json': b'{}\n'}
        self.record = rm.build_unified_runtimes_archive(self.entries, self.dir / 'r.tar.gz')
        self.expected = {name: (sha(data), len(data)) for name, data in self.entries.items()}
        self.data = (self.dir / 'r.tar.gz').read_bytes()

    def test_the_built_archive_verifies_from_bytes_and_from_a_path(self):
        rm.verify_unified_runtimes_archive(self.data, self.expected)
        rm.verify_unified_runtimes_archive(self.dir / 'r.tar.gz', self.expected)
        rm.verify_unified_runtimes_archive(bytearray(self.data), self.expected)

    def test_a_member_whose_bytes_differ_is_refused(self):
        tampered = handcrafted([regular(name, b'X' + data[1:]) for name, data in sorted(self.entries.items())])
        with self.assertRaisesRegex(ValueError, 'member digest differs'):
            rm.verify_unified_runtimes_archive(tampered, self.expected)

    def test_a_member_whose_size_differs_is_refused(self):
        wrong = dict(self.expected, **{'one-approval.json': (self.expected['one-approval.json'][0], 4)})
        with self.assertRaisesRegex(ValueError, 'member size differs'):
            rm.verify_unified_runtimes_archive(self.data, wrong)
        wrong = {'one-approval.json': (self.expected['one-approval.json'][0], 9),
                 'one-bundle.tar.gz': self.expected['one-bundle.tar.gz']}
        with self.assertRaisesRegex(ValueError, 'member size differs'):
            rm.verify_unified_runtimes_archive(self.data, wrong)

    def test_a_missing_or_extra_member_is_refused(self):
        sealed = members_of(self.data)
        self.assertEqual(set(sealed), set(self.expected))
        dropped = sorted(sealed)[0]
        leftover = dict(sealed)
        del leftover[dropped]
        with self.assertRaisesRegex(ValueError, 'missing unified runtime archive member: ' + dropped):
            rm.verify_unified_runtimes_archive(handcrafted([regular(n, d) for n, d in sorted(leftover.items())]),
                                               self.expected)
        extra = handcrafted([regular(n, d) for n, d in sorted(sealed.items())] + [regular('extra.tar.gz', b'EXTRA\n')])
        with self.assertRaisesRegex(ValueError, 'unexpected unified runtime archive member: extra.tar.gz'):
            rm.verify_unified_runtimes_archive(extra, self.expected)

    def test_a_duplicate_member_is_refused(self):
        doubled = handcrafted([regular('one-approval.json', b'{}\n'), regular('one-approval.json', b'{}\n')])
        with self.assertRaisesRegex(ValueError, 'duplicate unified runtime archive member'):
            rm.verify_unified_runtimes_archive(doubled, {'one-approval.json': (sha(b'{}\n'), 3)})

    def test_a_non_regular_member_is_refused(self):
        def link(kind, **extra):
            info = tarfile.TarInfo('one-approval.json')
            info.type, info.linkname, info.size, info.mode = kind, 'target', 0, 0o644
            return info, None, extra

        for kind, label in ((tarfile.SYMTYPE, 'symlink'), (tarfile.LNKTYPE, 'hardlink'), (tarfile.DIRTYPE, 'dir'),
                            (tarfile.FIFOTYPE, 'fifo'), (tarfile.CHRTYPE, 'device'), (tarfile.BLKTYPE, 'device')):
            with self.subTest(kind=label):
                info, data, _ = link(kind)
                archive = handcrafted([(info, data)])
                self.assertEqual(summaries(archive)[0][1], kind)  # the hostile header really was written
                with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
                    rm.verify_unified_runtimes_archive(archive, {'one-approval.json': ('0' * 64, 0)})

    def test_a_path_traversal_or_dotted_member_is_refused(self):
        for name in ('../one-approval.json', 'dir/one-approval.json', '.hidden', '/one-approval.json'):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
                rm.verify_unified_runtimes_archive(handcrafted([regular(name, b'{}\n')]),
                                                  {'one-approval.json': (sha(b'{}\n'), 3)})

    def test_a_non_tar_or_corrupt_gzip_stream_is_refused(self):
        for data in (b'not a tar archive', b'\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff' + b'\x00' * 20,
                     self.data[:len(self.data) // 2], b''):
            with self.subTest(size=len(data)), self.assertRaisesRegex(ValueError, 'invalid unified runtime archive'):
                rm.verify_unified_runtimes_archive(data, self.expected)

    def test_unusable_expectations_are_refused(self):
        for expected in ({}, {'a\x00b': (HEX64, 1)}, {'../a': (HEX64, 1)}, {'a': HEX64},
                         {'a': (HEX64, -1)}, {'a': (HEX64, True)}, {'a': ('BAD', 1)}):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                rm.verify_unified_runtimes_archive(self.data, expected)


class UnifiedApi(FakeApi):
    """A dev release routed by tag and a product release whose uploaded bytes are downloadable."""

    def __init__(self, fixtures, reviews, dev_releases, dev_tags, **kwargs):
        super().__init__(fixtures, reviews, **kwargs)
        self.dev_releases = dev_releases
        self.dev_tags = dev_tags
        self.served = {}

    def get(self, path, raw=False, **kwargs):
        if path.startswith(f'/repos/{REPO}/releases/assets/'):
            asset_id = int(path.rsplit('/', 1)[1])
            name = next(asset['name'] for asset in self.releases[VERSION]['assets'] if asset['id'] == asset_id)
            return self.served.get(name, dict(self.uploads)[name])
        if f'/repos/{DEV}/releases/tags/' in path:
            return self.dev_releases.get(urllib.parse.unquote(path.rsplit('/', 1)[1]))
        if f'/repos/{DEV}/git/ref/tags/' in path:
            commit = self.dev_tags.get(urllib.parse.unquote(path.rsplit('/', 1)[1]))
            return None if commit is None else {'object': {'sha': commit, 'type': 'commit'}}
        return super().get(path, raw=raw, **kwargs)


class UnifiedFixture(unittest.TestCase):
    """Two models sealed from one engine release, published as one unified runtime archive."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        # cut_release's work directories (mkdtemp) land in this test's directory and go with it
        stage_root = patch.object(tempfile, 'tempdir', self.tmp.name)
        stage_root.start()
        self.addCleanup(stage_root.stop)
        self.seal_dir = base / 'seal'
        self.seal_dir.mkdir()
        self.seal = SyntheticSeal(self.seal_dir)
        self.tag = f'engine-v0.1.2-{self.seal.commit[:8]}'
        self.shared_source = e.shared_engine_source_name(self.tag)
        self.approvals = {}
        registry = {'schema': 'rexl3.approval-registry.v1', 'approvals': {}}
        models = []
        for family, model, version in MODELS:
            n = int(version[1:])
            doc = self.seal.seal(version=n)
            # each version's evidence archive is the same receipt bundle under its own name
            staged_evidence = self.seal.assets / f'.staged-evidence-{n}.tar.gz'
            e.write_evidence_archive(self.seal.assets, doc['evidence_asset']['members'], staged_evidence)
            (self.seal.assets / doc['evidence_asset']['archive']).write_bytes(staged_evidence.read_bytes())
            doc['approve_tag'] = self.tag
            prefix = f"{doc['runtime_id']}-v{n}"
            renamed = {'bundle': f'{prefix}-bundle.tar.gz', 'source_asset': f'{prefix}-source.tar.gz',
                       'evidence_asset': f'{prefix}-evidence.tar.gz', 'engine_source_asset': self.shared_source}
            for field, name in renamed.items():
                (self.seal.assets / name).write_bytes((self.seal.assets / doc[field]['archive']).read_bytes())
                doc[field]['archive'] = name
            path = write(self.seal.assets, f'{prefix}-approval.json', encoded(doc))
            registry['approvals'][f'{family}/{model}/{version}'] = {
                'approval_sha256': sha(path.read_bytes()), 'source_commit': self.seal.commit,
                'source_tree': self.seal.tree, 'runtime_id': doc['runtime_id'], 'approve_tag': self.tag}
            self.approvals[(family, model, version)] = (doc, path, prefix)
            models.append((family, model, version, path, self.seal))
        self.root = base / 'prod'
        # prod_root writes the manifest, notes and changelog under the version this test uses
        with patch.object(tcr, 'VERSION', VERSION):
            self.manifest = tcr.prod_root(self.root, registry, self.seal.approved, models, self.tag,
                                          {name: sha(data) for name, data in ENGINE_ARTIFACTS.items()})
        self.manifest['engine'][rm.SOURCE_ARCHIVES] = {
            self.shared_source: {'sha256': self.approvals[(FAMILY, FIRST_MODEL, 'v1')][0]['engine_source_asset']['sha256'],
                                 'bytes': self.approvals[(FAMILY, FIRST_MODEL, 'v1')][0]['engine_source_asset']['bytes']}}
        self.manifest['evidence_assets'] = 'dev-release'
        self.entries = {}
        for (family, model, version), (doc, path, prefix) in self.approvals.items():
            self.entries[prefix + '-approval.json'] = path.read_bytes()
            for kind, field in (('bundle', 'bundle'), ('source', 'source_asset')):
                name = f'{prefix}-{kind}.tar.gz'
                self.entries[name] = (self.seal.assets / name).read_bytes()
                self.assertEqual((doc[field]['sha256'], doc[field]['bytes']),
                                 (sha(self.entries[name]), len(self.entries[name])))
        self.members = {name: (sha(data), len(data)) for name, data in self.entries.items()}
        self.dist = base / 'dist'
        self.dist.mkdir()
        self.archive = rm.build_unified_runtimes_archive(self.entries, self.dist / f'rexl3-runtimes-{VERSION}.tar.gz')
        self.manifest[rm.RUNTIME_ASSETS] = self.archive
        self.write_manifest()
        # the dev release the approvals were sealed from, plus the engine artifacts
        self.dev_assets = {}
        self.dev_bytes = {}
        for _, (doc, path, prefix) in sorted(self.approvals.items()):
            for name in (f'{prefix}-approval.json', f'{prefix}-bundle.tar.gz', f'{prefix}-source.tar.gz',
                         self.shared_source, f'{prefix}-evidence.tar.gz'):
                self.dev_assets.setdefault(name, (self.seal.assets / name).read_bytes())
        for name, data in ENGINE_ARTIFACTS.items():
            self.dev_assets[name] = data
        dev_release = {'id': 50, 'tag_name': self.tag, 'draft': False, 'prerelease': False, 'assets': []}
        for asset_id, (name, data) in enumerate(sorted(self.dev_assets.items()), start=1):
            dev_release['assets'].append({'id': asset_id, 'name': name, 'size': len(data),
                                          'digest': 'sha256:' + sha(data)})
            self.dev_bytes[asset_id] = data
        self.dev_releases = {self.tag: dev_release}
        self.dev_tags = {self.tag: self.seal.commit}
        self.fixtures = {'assets': self.dev_bytes}
        self.manifest_path = self.root / f'releases/{VERSION}/manifest.json'

    def write_manifest(self, manifest=None):
        rm.validate_manifest(manifest or self.manifest, VERSION)
        write(self.root, f'releases/{VERSION}/manifest.json', encoded(manifest or self.manifest))

    def api(self):
        return UnifiedApi(self.fixtures, [{'state': 'APPROVED', 'commit_id': PR_HEAD, 'user': {'login': 'am423'}}],
                          self.dev_releases, self.dev_tags)

    def publish(self):
        api = self.api()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.cut(api, REPO, VERSION, 'publish', repo_root=str(self.root)), 0)
        api.releases[VERSION]['immutable'] = True
        return api

    def archive_bytes(self):
        return (self.dist / f'rexl3-runtimes-{VERSION}.tar.gz').read_bytes()


class ModelAssetsTest(UnifiedFixture):
    def test_the_release_has_exactly_five_assets_whatever_the_model_count(self):
        self.assertEqual(len(self.approvals), 2)
        self.assertEqual(c.model_assets(self.manifest, self.root),
                         {'rexl3-serve', 'rexl3-cluster', 'rexl3-install.sh', self.shared_source,
                          f'rexl3-runtimes-{VERSION}.tar.gz'})
        self.assertEqual(len(c.model_assets(self.manifest, self.root)), 5)

    def test_the_per_model_assets_are_gone_but_the_evidence_rule_still_applies(self):
        names = c.model_assets(self.manifest, self.root)
        for (_, _, version), (doc, path, prefix) in self.approvals.items():
            self.assertNotIn(f'{prefix}-approval.json', names)
            self.assertNotIn(f'{prefix}-bundle.tar.gz', names)
            self.assertNotIn(f'{prefix}-source.tar.gz', names)
        # published evidence archives stay separate assets when the manifest does not keep them on the dev release
        del self.manifest['evidence_assets']
        published = c.model_assets(self.manifest, self.root)
        for _, _, prefix in self.approvals.values():
            self.assertIn(f'{prefix}-evidence.tar.gz', published)
        self.assertIn(self.archive['archive'], published)

    def test_without_the_key_the_per_model_set_is_unchanged(self):
        legacy = dict(self.manifest)
        del legacy['runtime_assets']
        names = c.model_assets(legacy, self.root)
        for _, _, prefix in self.approvals.values():
            self.assertIn(f'{prefix}-approval.json', names)
            self.assertIn(f'{prefix}-bundle.tar.gz', names)
            self.assertIn(f'{prefix}-source.tar.gz', names)
        self.assertNotIn(self.archive['archive'], names)

    def test_the_runtime_asset_members_are_the_sealed_files(self):
        self.assertEqual(rm.runtime_asset_members(self.manifest, self.root), self.members)


class DownloadTest(UnifiedFixture):
    def test_the_download_builds_the_manifest_archive_and_stages_nothing_else(self):
        work = c.download_dev_assets(self.api(), self.manifest, self.root)
        self.addCleanup(shutil.rmtree, work, True)
        self.assertEqual({p.name for p in work.iterdir() if p.is_file()}, c.model_assets(self.manifest, self.root))
        self.assertEqual((work / self.archive['archive']).read_bytes(), self.archive_bytes())
        # every stage still holds the full per-model verification material
        for (family, model, version), (doc, path, prefix) in self.approvals.items():
            stage = work / '.stage' / family / model / version
            self.assertEqual((stage / 'approval.json').read_bytes(), path.read_bytes())
            self.assertEqual((stage / f'{prefix}-evidence.tar.gz').read_bytes(),
                             (self.seal.assets / f'{prefix}-evidence.tar.gz').read_bytes())

    def test_a_manifest_sha_or_size_that_differs_from_the_built_archive_is_refused(self):
        for field, value in (('sha256', '0' * 64), ('bytes', self.archive['bytes'] + 1)):
            with self.subTest(field=field):
                self.manifest['runtime_assets'] = dict(self.archive, **{field: value})
                self.write_manifest()
                api = self.api()
                with self.assertRaisesRegex(ValueError, 'unified runtime archive differs from the manifest'):
                    c.download_dev_assets(api, self.manifest, self.root)
                self.assertEqual(api.uploads, [])
                self.assertEqual(api.releases, {})
        with self.assertRaises(ValueError):
            c.download_dev_assets(self.api(), dict(self.manifest, runtime_assets=dict(self.archive, bytes=0)),
                                  self.root)

    def test_a_tampered_dev_bundle_is_still_refused_before_the_archive_is_built(self):
        prefix = self.approvals[(FAMILY, FIRST_MODEL, 'v1')][2]
        name = f'{prefix}-bundle.tar.gz'
        asset = next(x for x in self.dev_releases[self.tag]['assets'] if x['name'] == name)
        tampered = self.dev_bytes[asset['id']][:-1] + b'X'
        # GitHub's own size and digest describe the replaced bytes; only the sealed approval can tell them apart
        self.dev_bytes[asset['id']] = tampered
        asset.update(size=len(tampered), digest='sha256:' + sha(tampered))
        with self.assertRaisesRegex(ValueError, 'asset hash/bytes/inventory mismatch'):
            c.download_dev_assets(self.api(), self.manifest, self.root)


class PublishVerifyTest(UnifiedFixture):
    def test_publish_uploads_the_five_assets_and_verify_round_trips(self):
        api = self.publish()
        expected = c.model_assets(self.manifest, self.root)
        self.assertEqual({asset['name'] for asset in api.releases[VERSION]['assets']}, expected)
        self.assertEqual({name for name, _ in api.uploads}, expected)
        self.assertEqual(dict(api.uploads)[self.archive['archive']], self.archive_bytes())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.cut(api, REPO, VERSION, 'verify', repo_root=str(self.root)), 0)

    def test_verify_refuses_a_replaced_runtime_archive(self):
        api = self.publish()
        name = self.archive['archive']
        replacement = handcrafted([regular(m, b'X') for m in sorted(self.members)])
        api.served[name] = replacement
        asset = next(x for x in api.releases[VERSION]['assets'] if x['name'] == name)
        asset.update(size=len(replacement), digest='sha256:' + sha(replacement))
        with self.assertRaisesRegex(ValueError, 'published runtime archive differs from the manifest'):
            c.verify_published(api, REPO, VERSION, MERGE, self.manifest, repo_root=self.root)

    def test_verify_refuses_a_runtime_archive_whose_members_were_replaced(self):
        # The outer record matches (a release commit can name any archive), but a member is not the sealed file.
        api = self.publish()
        rogue = handcrafted([regular(name, b'ROGUE') for name in sorted(self.members)])
        self.manifest['runtime_assets'] = {'archive': self.archive['archive'], 'sha256': sha(rogue), 'bytes': len(rogue)}
        self.write_manifest()
        asset = next(x for x in api.releases[VERSION]['assets'] if x['name'] == self.archive['archive'])
        api.served[self.archive['archive']] = rogue
        asset.update(size=len(rogue), digest='sha256:' + sha(rogue))
        with self.assertRaisesRegex(ValueError, 'member (size|digest) differs'):
            c.verify_published(api, REPO, VERSION, MERGE, self.manifest, repo_root=self.root)


class AttestTest(UnifiedFixture):
    def setUp(self):
        super().setUp()
        self.published = self.publish()

    def subjects(self, release_commit=MERGE):
        return a.release_subjects(self.published, REPO, VERSION, str(self.root), release_commit, 'f' * 40)

    def rogue(self, archive, *, name=None):
        """Serve ``archive`` as the published runtime archive and name it in the release commit's manifest."""
        name = name or self.archive['archive']
        self.published.served[name] = archive
        asset = next(x for x in self.published.releases[VERSION]['assets'] if x['name'] == name)
        asset.update(size=len(archive), digest='sha256:' + sha(archive))
        self.manifest['runtime_assets'] = {'archive': name, 'sha256': sha(archive), 'bytes': len(archive)}
        self.write_manifest()

    def test_every_published_asset_is_a_subject(self):
        subjects = self.subjects()
        self.assertEqual({name for name, _ in subjects}, c.model_assets(self.manifest, self.root))
        self.assertEqual(dict(subjects), {name: sha(data) for name, data in self.published.uploads})
        self.assertIn((self.archive['archive'], self.archive['sha256']), subjects)

    def test_expected_digests_replaces_the_per_model_files_with_one_archive(self):
        manifest = c.check_local_main(str(self.root), VERSION)
        expected = a.expected_digests(manifest, str(self.root))
        self.assertEqual(set(expected), c.model_assets(manifest, str(self.root)))
        self.assertEqual(expected[self.archive['archive']], self.archive['sha256'])
        self.assertIn(self.shared_source, expected)
        for item in manifest['models']:
            prefix = f"{item['runtime_id']}-{item['version']}"
            for kind in ('approval.json', 'bundle.tar.gz', 'source.tar.gz'):
                self.assertNotIn(f'{prefix}-{kind}', expected)
            # the sealed approval is still checked against the release commit, byte for byte
            tree = self.root / 'runtimes' / item['family'] / item['model'] / item['version']
            self.assertEqual(e.sha256_file(tree / 'approval.json'), item['approval_sha256'])

    def test_a_replaced_outer_archive_is_refused(self):
        replacement = b'not the published archive'
        asset = next(x for x in self.published.releases[VERSION]['assets'] if x['name'] == self.archive['archive'])
        self.published.served[self.archive['archive']] = replacement
        asset.update(size=len(replacement), digest='sha256:' + sha(replacement))
        with self.assertRaisesRegex(ValueError, 'asset bytes differ from the release commit'):
            self.subjects()

    def test_a_replaced_inner_member_is_refused(self):
        tampered = handcrafted([regular(name, b'ROGUE') for name in sorted(self.members)])
        self.rogue(tampered)
        with self.assertRaisesRegex(ValueError, 'member (size|digest) differs'):
            self.subjects()

    def test_a_missing_or_extra_member_is_refused(self):
        sealed = members_of(self.archive_bytes())
        missing = handcrafted([regular(name, data) for name, data in sorted(sealed.items())[1:]])
        self.rogue(missing)
        with self.assertRaisesRegex(ValueError, 'missing unified runtime archive member'):
            self.subjects()
        extra = handcrafted([regular(name, data) for name, data in sorted(sealed.items())]
                            + [regular('extra.tar.gz', b'x')])
        self.rogue(extra)
        with self.assertRaisesRegex(ValueError, 'unexpected unified runtime archive member'):
            self.subjects()

    def test_a_duplicate_member_is_refused(self):
        name = sorted(self.members)[0]
        sealed = members_of(self.archive_bytes())
        doubled = handcrafted([regular(name, sealed[name]), regular(name, sealed[name])])
        self.rogue(doubled)
        with self.assertRaisesRegex(ValueError, 'duplicate unified runtime archive member'):
            self.subjects()

    def test_a_symlinked_or_non_regular_member_is_refused(self):
        info = tarfile.TarInfo(sorted(self.members)[0])
        info.type, info.linkname, info.size, info.mode = tarfile.SYMTYPE, 'target', 0, 0o644
        self.rogue(handcrafted([(info, None)] + [regular(name, b'x') for name in sorted(self.members)[1:]]))
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            self.subjects()

    def test_a_path_traversal_member_is_refused(self):
        self.rogue(handcrafted([regular('../' + name, b'x') for name in sorted(self.members)]))
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            self.subjects()

    def test_an_archive_that_is_not_a_tar_is_refused(self):
        self.rogue(b'not an archive')
        with self.assertRaisesRegex(ValueError, 'invalid unified runtime archive'):
            self.subjects()

    def test_a_sealed_approval_that_differs_from_the_manifest_still_refuses(self):
        tree = self.root / 'runtimes' / FAMILY / FIRST_MODEL / 'v1'
        doc = json.loads((tree / 'approval.json').read_text())
        doc['approved_by'] = 'someone-else'
        write(tree, 'approval.json', encoded(doc))
        with self.assertRaisesRegex(ValueError, 'sealed approval differs from the manifest hash'):
            self.subjects()


class DeriveCommandTest(unittest.TestCase):
    """`release_manifest.py --runtime-assets-dir DIR` computes the block from the release's assets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name) / 'assets'
        self.dir.mkdir()
        self.assets = {'a-model-v1-approval.json': b'{}\n', 'a-model-v1-bundle.tar.gz': b'BUNDLE\n',
                       'a-model-v1-source.tar.gz': b'SOURCE\n'}
        for name, data in self.assets.items():
            (self.dir / name).write_bytes(data)
        (self.dir / '.stage').mkdir()  # a work directory, never a member

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = rm.main(list(args))
        return code, out.getvalue()

    def test_missing_manifest_is_refused_unless_unverified_dir_is_passed(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rm.main(['--repo-root', self.tmp.name, '--version', VERSION,
                                      '--runtime-assets-dir', str(self.dir)]), 2)
        self.assertFalse((self.dir / f'rexl3-runtimes-{VERSION}.tar.gz').exists())

    def test_the_block_names_the_directorys_files(self):
        code, out = self.run_cli('--version', VERSION, '--runtime-assets-dir', str(self.dir), '--unverified-dir')
        self.assertEqual(code, 0)
        block = json.loads(out)['runtime_assets']
        self.assertEqual(block['archive'], f'rexl3-runtimes-{VERSION}.tar.gz')
        self.assertEqual(block['bytes'], (self.dir / block['archive']).stat().st_size)
        self.assertEqual(block['sha256'], sha((self.dir / block['archive']).read_bytes()))
        self.assertEqual(rm.runtimes_unified({'version': VERSION, 'runtime_assets': block}), block)
        self.assertEqual(members_of((self.dir / block['archive']).read_bytes()), self.assets)

    def test_a_rerun_over_the_same_assets_gives_the_same_block(self):
        first, second = [], []
        for out in (first, second):
            code, text = self.run_cli('--version', VERSION, '--runtime-assets-dir', str(self.dir), '--unverified-dir')
            self.assertEqual(code, 0)
            out.append(json.loads(text)['runtime_assets'])
        self.assertEqual(first, second)

    def test_exactly_one_mode_is_required(self):
        for args in (('--version', VERSION), ('--version', VERSION, '--source-archives',
                                              '--runtime-assets-dir', str(self.dir))):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(rm.main(list(args)), 2)

    def test_a_missing_directory_is_refused(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rm.main(['--version', VERSION, '--runtime-assets-dir', str(self.dir / 'nope')]), 2)

    def test_a_directory_inside_the_asset_set_is_refused(self):
        (self.dir / 'nested').mkdir()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rm.main(['--version', VERSION, '--runtime-assets-dir', str(self.dir)]), 2)
        self.assertFalse((self.dir / f'rexl3-runtimes-{VERSION}.tar.gz').exists())

    def test_a_symlinked_asset_is_refused(self):
        target = Path(self.tmp.name) / 'elsewhere.tar.gz'
        target.write_bytes(b'BUNDLE\n')
        (self.dir / 'linked.tar.gz').symlink_to(target)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(rm.main(['--version', VERSION, '--runtime-assets-dir', str(self.dir)]), 2)


class AdversarialHardeningTest(UnifiedFixture):
    def test_manifest_verified_derive_ignores_strays_and_refuses_tampered_members(self):
        d = Path(self.tmp.name) / 'stage-dir'
        d.mkdir()
        members = rm.runtime_asset_members(self.manifest, self.root)
        for name in members:
            (d / name).write_bytes(self.entries[name])
        # Stray binary + evidence file in the same directory must NOT be packed when manifest is passed.
        (d / 'rexl3-serve-stray').write_bytes(b'ELF-BINARY')
        (d / 'stray-evidence.tar.gz').write_bytes(b'EVIDENCE')
        rec = rm.derive_runtime_assets(self.manifest['version'], d, manifest=self.manifest, repo_root=self.root)
        self.assertEqual(rec['sha256'], self.archive['sha256'])
        self.assertEqual(rec['bytes'], self.archive['bytes'])
        # Tamper one sealed member -> refused!
        first = sorted(members)[0]
        (d / first).write_bytes(b'TAMPERED')
        with self.assertRaisesRegex(ValueError, 'differs from sealed approval'):
            rm.derive_runtime_assets(self.manifest['version'], d, manifest=self.manifest, repo_root=self.root)

    def test_adversarial_archive_hardening_rejects_plus_mode_pax_and_oversized(self):
        # '+' rejected (exact regex lockstep with rexl3-install.sh)
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            rm.member_name('foo+bar-v1-approval.json')
        # mode 0o755 rejected (strict 0o644 data files only)
        buf = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.GNU_FORMAT) as tar:
                ti = tarfile.TarInfo('a-v1-approval.json')
                ti.size, ti.mode, ti.mtime = 4, 0o755, 0
                tar.addfile(ti, io.BytesIO(b'data'))
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            rm.verify_unified_runtimes_archive(buf.getvalue(), {'a-v1-approval.json': (sha(b'data'), 4)})
        # global pax headers rejected
        buf2 = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf2, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT, pax_headers={'comment': 'evil'}) as tar:
                ti = tarfile.TarInfo('a-v1-approval.json')
                ti.size, ti.mode, ti.mtime = 4, 0o644, 0
                tar.addfile(ti, io.BytesIO(b'data'))
        with self.assertRaisesRegex(ValueError, 'global pax headers'):
            rm.verify_unified_runtimes_archive(buf2.getvalue(), {'a-v1-approval.json': (sha(b'data'), 4)})
        # per-member pax headers rejected (not only global pax headers)
        buf3 = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf3, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as tar:
                ti = tarfile.TarInfo('a-v1-approval.json')
                ti.size, ti.mode, ti.mtime, ti.uid, ti.gid, ti.uname, ti.gname = 4, 0o644, 0, 0, 0, '', ''
                ti.pax_headers = {'comment': 'member-evil'}
                tar.addfile(ti, io.BytesIO(b'data'))
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            rm.verify_unified_runtimes_archive(buf3.getvalue(), {'a-v1-approval.json': (sha(b'data'), 4)})
        # CONTTYPE member rejected
        ti_cont = tarfile.TarInfo('a-v1-approval.json')
        ti_cont.size, ti_cont.mode, ti_cont.mtime, ti_cont.uid, ti_cont.gid = 4, 0o644, 0, 0, 0
        ti_cont.uname, ti_cont.gname, ti_cont.type = '', '', tarfile.CONTTYPE
        with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
            rm.verify_unified_runtimes_archive(handcrafted([(ti_cont, b'data')]),
                                               {'a-v1-approval.json': (sha(b'data'), 4)})
        # non-zero uid/gid/mtime rejected
        for kwargs in ({'uid': 1000}, {'mtime': 12345}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, 'unsafe unified runtime archive member'):
                    rm.verify_unified_runtimes_archive(
                        handcrafted([regular('a-v1-approval.json', b'data', **kwargs)]),
                        {'a-v1-approval.json': (sha(b'data'), 4)})
        # trailing concatenated gzip member rejected
        good = handcrafted([regular('a-v1-approval.json', b'data')])
        extra_gz = gzip.compress(b'extra')
        with self.assertRaisesRegex(ValueError, 'trailing bytes or concatenated gzip'):
            rm.verify_unified_runtimes_archive(good + extra_gz, {'a-v1-approval.json': (sha(b'data'), 4)})
        # unsorted member order rejected
        unsorted = handcrafted([regular('b-v1-approval.json', b'2'), regular('a-v1-approval.json', b'1')])
        with self.assertRaisesRegex(ValueError, 'not sorted canonically'):
            rm.verify_unified_runtimes_archive(unsorted, {'a-v1-approval.json': (sha(b'1'), 1),
                                                          'b-v1-approval.json': (sha(b'2'), 1)})
        # >256 MiB manifest bytes rejected
        bad = dict(self.manifest)
        bad['runtime_assets'] = dict(self.archive, bytes=rm.MAX_RUNTIMES_ARCHIVE_BYTES + 1)
        with self.assertRaisesRegex(ValueError, 'invalid runtime assets size'):
            rm.runtimes_unified(bad)

    def test_stage_runtime_assets_computes_block_from_dev_release_and_checks_manifest(self):
        # Stage directly from sealed dev release without runtime_assets in manifest yet
        no_ra = dict(self.manifest)
        del no_ra[rm.RUNTIME_ASSETS]
        self.write_manifest(no_ra)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = c.cut(self.api(), REPO, VERSION, 'stage-runtime-assets', repo_root=self.root)
        self.assertEqual(rc, 0)
        computed = json.loads(out.getvalue())['runtime_assets']
        self.assertEqual(computed, self.archive)
        # If manifest already carries a wrong runtime_assets hash, staging refuses it before --publish
        wrong = dict(self.manifest)
        wrong[rm.RUNTIME_ASSETS] = dict(self.archive, sha256='0' * 64)
        self.write_manifest(wrong)
        with self.assertRaisesRegex(ValueError, 'differs from the manifest'):
            c.cut(self.api(), REPO, VERSION, 'stage-runtime-assets', repo_root=self.root)

    def test_own_changelog_fragment_parses_under_assemble_release_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            frag = Path(tmp) / OWN_FRAGMENT_NAME
            frag.write_text(OWN_FRAGMENT, encoding='utf-8')
            parsed = n.parse_fragments(frag.parent)
        self.assertTrue(any('#224' in item for item in parsed['NEW_FEATURES']))


class NotesTest(UnifiedFixture):
    def test_the_notes_list_the_one_archive_and_each_sealed_approval_hash(self):
        section = n.assets_section(self.manifest, self.root)
        self.assertIn(f"`{self.archive['archive']}` sha256 `{self.archive['sha256']}` ({self.archive['bytes']} bytes)",
                      section)
        self.assertIn('one release asset', section)
        for (family, model, version), (doc, path, prefix) in self.approvals.items():
            line = next(row for row in section.splitlines() if f'{family}/{model} {version}:' in row)
            self.assertIn(f"approval sha256 `{sha(path.read_bytes())}`", line)
            self.assertIn(f"inside `{self.archive['archive']}`", line)
            # no per-model runtime download is claimed
            self.assertNotIn(f'`{prefix}-bundle.tar.gz`', line)
            self.assertNotIn(f'`{prefix}-source.tar.gz`', line)

    def test_a_legacy_manifest_still_lists_the_per_model_approvals_alone(self):
        legacy = dict(self.manifest)
        del legacy['runtime_assets']
        section = n.assets_section(legacy, self.root)
        self.assertNotIn(self.archive['archive'], section)
        self.assertNotIn('inside', section)


if __name__ == '__main__':
    unittest.main()
