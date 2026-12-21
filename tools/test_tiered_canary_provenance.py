"""Tests for optional tiered-canary qualification provenance in tools/release_evidence.py.

Covers:
  - choice_closure_sha256 (optional strict 64-hex digest on qualification receipts; absent on legacy seals);
  - bound same-build topology_carried_from harness carries (capability, doctor, lifecycle only), checked
    through validate_receipt, receipt_files and verify_assets against the trusted approval registry;
  - adversarial rejections (non-harness gate, self-carry, source_profile mismatch, missing cross-choice
    keys, cross-build carry, binary/release-lock mismatch, topology mismatch, unpinned registry entry);
  - release-notes fragment parsing under assemble_release_notes.parse_fragments.
"""
import copy
import tarfile
import tempfile
import unittest
from pathlib import Path

from tools import assemble_release_notes as notes
from tools import release_evidence as e
from tools.test_approve_profile import SyntheticSeal
from tools.test_release_evidence import encoded, sha, write

HEX64_A = 'a' * 64
HEX64_B = 'b' * 64
CANON_PROFILE = 'qwen38-single-262k'
CANON_RUNTIME = 'qwen38-27b-dflash2-exl3-4.00'


def make_sealed_receipt_fixture(base):
    """Seal one synthetic approval and return its evidence root, receipt path and expected identity."""
    (base / 'seal').mkdir(parents=True, exist_ok=True)
    seal = SyntheticSeal(base / 'seal')
    doc = seal.seal(version=1)
    choice = next(iter(doc['profiles']))
    ev_root = seal.assets
    rp = ev_root / doc['profiles'][choice]['receipt']['path']
    receipt = e.load_json(rp)
    expected = {k: receipt[k] for k in e.IDENTITY_KEYS}
    return seal, doc, choice, ev_root, rp, receipt, expected


def apply_topology_carry(ev_root, rp, receipt, *, gate='doctor',
                         source_profile=CANON_PROFILE, source_runtime=CANON_RUNTIME,
                         topology_carried_from=None, source_commit=None, source_tree=None,
                         source_binary=None, source_release_lock=None, source_topology=None,
                         source_receipt_sha=HEX64_B, include_cross_keys=True, closure=HEX64_A):
    """Rewrite a sealed receipt under ev_root to carry ``gate`` via same-build topology carry."""
    if topology_carried_from is None:
        topology_carried_from = source_profile
    sc = source_commit or receipt['engine_commit']
    st = source_tree or receipt['engine_tree']
    sb = source_binary or receipt['binary_sha256']
    sl = source_release_lock or receipt['release_lock_sha256']
    stopo = source_topology if source_topology is not None else copy.deepcopy(receipt['topology'])
    if closure is not None:
        receipt['choice_closure_sha256'] = closure
    src_obs = copy.deepcopy(e.load_json(ev_root / receipt['identity_receipt']['path']))
    src_obs['engine_commit'] = sc
    src_obs['engine_tree'] = st
    src_obs['binary_sha256'] = sb
    src_obs['release_lock_sha256'] = sl
    src_obs['runtime_id'] = source_runtime
    src_obs['profile'] = source_profile
    src_obs['topology'] = stopo
    for row in src_obs.get('ranks') or []:
        row['engine_commit'] = sc
        row['engine_tree'] = st
        row['binary_sha256'] = sb
    src_obs_rel = f'carried/{gate}-source-identity.json'
    src_obs_path = write(ev_root, src_obs_rel, encoded(src_obs))

    ev_ref = receipt['gates'][gate]['evidence'][0]
    raw_path = ev_root / ev_ref['path']
    raw = e.load_json(raw_path)
    raw['engine_commit'] = sc
    raw['engine_tree'] = st
    raw['binary_sha256'] = sb
    raw['release_lock_sha256'] = sl
    raw['runtime_id'] = source_runtime
    raw['profile'] = source_profile
    raw['topology'] = stopo
    raw_path.write_bytes(encoded(raw))
    ev_ref['sha256'] = sha(raw_path.read_bytes())

    rerun = sorted(g for g in e.GATES if g != gate)
    spec = {
        'source_engine_commit': sc,
        'source_engine_tree': st,
        'source_binary_sha256': sb,
        'source_receipt_sha256': source_receipt_sha,
        'rerun_gates': rerun,
        'topology_carried_from': topology_carried_from,
    }
    if include_cross_keys:
        spec['source_profile'] = source_profile
        spec['source_runtime_id'] = source_runtime
        spec['source_identity_receipt'] = {'path': src_obs_rel, 'sha256': sha(src_obs_path.read_bytes())}
    receipt['carried_gates'] = {gate: spec}
    receipt['rerun_gates'] = rerun
    rp.write_bytes(encoded(receipt))
    return src_obs_rel, rerun


class ChoiceClosureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        _, _, _, self.ev_root, self.rp, self.receipt, self.expected = make_sealed_receipt_fixture(Path(self.tmp.name))

    def test_legacy_receipt_without_closure_verifies_unchanged(self):
        doc = e.validate_receipt(self.rp, evidence_root=self.ev_root, expected=self.expected)
        self.assertNotIn('choice_closure_sha256', doc)

    def test_valid_choice_closure_sha256_is_accepted(self):
        self.receipt['choice_closure_sha256'] = HEX64_A
        self.rp.write_bytes(encoded(self.receipt))
        got = e.validate_receipt(self.rp, evidence_root=self.ev_root, expected=self.expected)
        self.assertEqual(got['choice_closure_sha256'], HEX64_A)

    def test_malformed_choice_closure_sha256_is_refused(self):
        for bad in ('', 'a' * 63, 'a' * 65, 'A' * 64, 'g' * 64, None, 123, True):
            with self.subTest(bad=bad):
                doc = copy.deepcopy(self.receipt)
                doc['choice_closure_sha256'] = bad
                self.rp.write_bytes(encoded(doc))
                with self.assertRaises(ValueError):
                    e.validate_receipt(self.rp, evidence_root=self.ev_root, expected=self.expected)


class TopologyCarryReceiptTest(unittest.TestCase):
    def _case(self, name, **kwargs):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        _, _, _, ev_root, rp, receipt, expected = make_sealed_receipt_fixture(Path(tmp.name))
        apply_topology_carry(ev_root, rp, receipt, **kwargs)
        return ev_root, rp, expected

    def test_all_three_harness_gates_accept_bound_same_build_topology_carry(self):
        for gate in sorted(e.TOPOLOGY_CARRY_GATES):
            with self.subTest(gate=gate):
                ev_root, rp, expected = self._case(gate, gate=gate)
                got = e.validate_receipt(rp, evidence_root=ev_root, expected=expected)
                self.assertEqual(got['carried_gates'][gate]['topology_carried_from'], CANON_PROFILE)

    def test_non_harness_gate_with_topology_carried_from_is_refused(self):
        for gate in ('quality', 'context', 'vision'):
            with self.subTest(gate=gate):
                ev_root, rp, expected = self._case(gate, gate=gate)
                with self.assertRaisesRegex(ValueError, 'only valid for harness gates'):
                    e.validate_receipt(rp, evidence_root=ev_root, expected=expected)
        ev_root, rp, expected = self._case('exactness', gate='exactness')
        with self.assertRaisesRegex(ValueError, 'can never be carried'):
            e.validate_receipt(rp, evidence_root=ev_root, expected=expected)

    def test_self_carry_is_refused(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        _, _, _, ev_root, rp, receipt, expected = make_sealed_receipt_fixture(Path(tmp.name))
        apply_topology_carry(ev_root, rp, receipt, gate='doctor',
                             source_profile=expected['profile'], source_runtime=expected['runtime_id'])
        with self.assertRaisesRegex(ValueError, 'cannot name the receipt profile itself'):
            e.validate_receipt(rp, evidence_root=ev_root, expected=expected)

    def test_unmatched_source_profile_or_missing_cross_keys_is_refused(self):
        ev1, rp1, exp1 = self._case('mismatch', gate='doctor',
                                    source_profile=CANON_PROFILE, topology_carried_from='other-profile-262k')
        with self.assertRaisesRegex(ValueError, 'must equal source_profile'):
            e.validate_receipt(rp1, evidence_root=ev1, expected=exp1)

        ev2, rp2, exp2 = self._case('nocross', gate='doctor', include_cross_keys=False)
        with self.assertRaisesRegex(ValueError, 'requires source_profile, source_runtime_id and source_identity_receipt'):
            e.validate_receipt(rp2, evidence_root=ev2, expected=exp2)

    def test_cross_build_or_different_binary_or_lock_or_topology_is_refused(self):
        cases = (
            ('diff_commit', {'source_commit': '9' * 40}, 'same engine build and binary'),
            ('diff_binary', {'source_binary': '9' * 64}, 'same engine build and binary'),
            ('diff_lock', {'source_release_lock': '9' * 64}, 'release_lock_sha256 differs'),
            ('diff_topo', {'source_topology': {'ranks': 2}}, 'topology differs'),
        )
        for name, kwargs, regex in cases:
            with self.subTest(name=name):
                ev_root, rp, expected = self._case(name, gate='lifecycle', **kwargs)
                with self.assertRaisesRegex(ValueError, regex):
                    e.validate_receipt(rp, evidence_root=ev_root, expected=expected)


class VerifyAssetsTopologyCarryTest(unittest.TestCase):
    """End-to-end receipt_files + verify_assets proof with trusted approval registry pinning."""

    def _seal_with_topology_carry(self, *, register_canonical=True, wrong_canonical_receipt=False,
                                  wrong_canonical_binary=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        seal, doc, choice, ev_root, rp, receipt, _ = make_sealed_receipt_fixture(Path(tmp.name))
        src_obs_rel, rerun = apply_topology_carry(ev_root, rp, receipt, gate='doctor', source_receipt_sha=HEX64_B)

        doc['profiles'][choice]['receipt']['sha256'] = sha(rp.read_bytes())
        doc['profiles'][choice]['carried_gates'] = copy.deepcopy(receipt['carried_gates'])
        doc['profiles'][choice]['rerun_gates'] = list(rerun)

        files = e.receipt_files(doc, ev_root)
        self.assertIn(src_obs_rel, files)
        new_ev = seal.assets / doc['evidence_asset']['archive']
        if new_ev.exists():
            new_ev.unlink()
        e.write_evidence_archive(ev_root, files, new_ev)
        doc['evidence_asset'] = e.asset_record(new_ev)
        ap_path = write(seal.assets, 'approval.json', encoded(doc))

        reg = {
            'schema': 'rexl3.approval-registry.v1',
            'approvals': {
                f"{doc['runtime_id']}/v{doc['version']}": {
                    'approval_sha256': sha(ap_path.read_bytes()),
                    'source_commit': seal.commit,
                    'source_tree': seal.tree,
                    'runtime_id': doc['runtime_id'],
                    'approve_tag': doc['approve_tag'],
                },
            },
        }
        if register_canonical:
            reg['approvals']['qwen3.8/qwen3.8-27b/v1'] = {
                'approval_sha256': 'c' * 64,
                'source_commit': seal.commit,
                'source_tree': seal.tree,
                'runtime_id': CANON_RUNTIME,
                'binary_sha256': ('0' * 64) if wrong_canonical_binary else receipt['binary_sha256'],
                'profiles': {
                    CANON_PROFILE: {
                        'receipt': {'sha256': ('0' * 64) if wrong_canonical_receipt else HEX64_B},
                    },
                },
            }
        return ap_path, reg, seal.approved

    def test_verify_assets_accepts_pinned_same_build_topology_carry(self):
        ap_path, reg, approved = self._seal_with_topology_carry()
        doc, _ = e.verify_assets(ap_path, registry=reg, approved_templates=approved)
        choice = next(iter(doc['profiles']))
        self.assertEqual(doc['profiles'][choice]['carried_gates']['doctor']['topology_carried_from'], CANON_PROFILE)

    def test_verify_assets_refuses_unpinned_or_mismatched_canonical_source(self):
        ap1, reg1, app1 = self._seal_with_topology_carry(register_canonical=False)
        with self.assertRaisesRegex(ValueError, 'not pinned in the trusted registry'):
            e.verify_assets(ap1, registry=reg1, approved_templates=app1)

        ap2, reg2, app2 = self._seal_with_topology_carry(wrong_canonical_receipt=True)
        with self.assertRaisesRegex(ValueError, 'source receipt identity mismatch'):
            e.verify_assets(ap2, registry=reg2, approved_templates=app2)

        ap3, reg3, app3 = self._seal_with_topology_carry(wrong_canonical_binary=True)
        with self.assertRaisesRegex(ValueError, 'source binary identity mismatch'):
            e.verify_assets(ap3, registry=reg3, approved_templates=app3)


# The changelog fragment this change shipped with, as it stood in changes/unreleased/ before the v0.1.5 cut
# consumed it. Pinned here so the parser check does not depend on the folder still holding it after a release.
OWN_FRAGMENT_NAME = 'tiered-canary-provenance-verifier.md'
OWN_FRAGMENT = (
    '## New features and improvements\n'
    '\n'
    '- Accepted optional `choice_closure_sha256` and bound same-build `topology_carried_from` harness-gate'
    ' provenance (`capability`, `doctor`, `lifecycle`) in `tools/release_evidence.py`, pinned end-to-end against'
    ' the trusted approval registry while keeping `v0.1.0`\u2013`v0.1.4` verification unchanged (#225).\n'
)


class FragmentTest(unittest.TestCase):
    def test_own_changelog_fragment_parses_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            frag_dir = Path(tmp)
            (frag_dir / OWN_FRAGMENT_NAME).write_text(OWN_FRAGMENT, encoding='utf-8')
            parsed = notes.parse_fragments(frag_dir)
        self.assertTrue(any('#225' in item for item in parsed['NEW_FEATURES']))


if __name__ == '__main__':
    unittest.main()
