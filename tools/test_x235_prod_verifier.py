"""Adversarial tests for the X235 ``tiered-canary`` provenance the prod verifier accepts.

Everything here is synthetic CPU-only fixture data: never qualification or native execution
evidence. The contract under test is additive and fail-closed:

  * a receipt/approval with NO tiered-canary provenance verifies exactly as before, so every
    v0.1.0-v0.1.4 seal keeps verifying identically;
  * when optional provenance is present (``choice_closure_sha256``, ``validation_policy``,
    ``release_canary``, ``canary_covered``, ``topology_carried_from``) it is validated strictly
    and every forged or contradictory form is refused.
"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

try:
    from tools import release_evidence as e
    from tools.test_release_evidence import encoded, sha, write
except ImportError:  # `python3 -m unittest discover -s tools`
    import release_evidence as e
    from test_release_evidence import encoded, sha, write

GATES = ('doctor', 'lifecycle', 'capability', 'vision', 'context', 'exactness',
         'prefix_cache', 'performance', 'quality')
HEX64 = '1' * 64


def other_build():
    """An earlier engine build: different commit/tree/binary/lock, same stable choice identity."""
    return dict(engine_commit='f' * 40, engine_tree='f' * 40, binary_sha256='9' * 64,
                release_lock_sha256='9' * 64)


class ProvenanceFixture(unittest.TestCase):
    """One strictly valid vision-on receipt (``single``) under a synthetic evidence root."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        resolved = {'max_context': 1048576,
                    'capabilities': {'images': True, 'audio': False},
                    'ranks': [{'rank': 0, 'argv': ['synthetic-serve', '--max-model-len', '1048576'],
                               'env': {'SYNTHETIC_FIXTURE': '1'}}]}
        self.expected = dict(runtime_id='synthetic-demo', profile='single', pack='target',
                             engine_commit='a' * 40, engine_tree='b' * 40,
                             binary_sha256='c' * 64, profile_sha256='d' * 64,
                             model_lock_sha256='e' * 64, release_lock_sha256='f' * 64,
                             effective_profile_digest=e.canonical_digest(resolved),
                             effective_profile_source='owned-launcher-observation',
                             effective_max_context=1048576,
                             capabilities={'images': True, 'audio': False}, topology={'ranks': 1})
        self.doc = dict(schema='rexl3.qualification.v1', **self.expected, gates={})
        for gate in GATES:
            case = {'name': 'synthetic-positive', 'status': 'PASS',
                    'modality': 'image' if gate == 'vision' else 'text', 'expectation': 'supported'}
            raw = {'schema': 'rexl3.gate-evidence.v1', 'gate': gate, **self.expected, 'cases': [case]}
            p = write(self.root, gate + '.json', encoded(raw))
            self.doc['gates'][gate] = dict(status='PASS', passed=1, total=1, failed=0, skipped=0,
                                           evidence=[{'path': p.name, 'sha256': sha(p.read_bytes())}])
        observation = {'schema': 'rexl3.launcher-observation.v1', **self.expected,
                       'resolved_config': resolved, 'ranks': [
                           {'rank': 0, 'pid': 123, 'start_time_ticks': 456, 'hostname': 'synthetic-host',
                            'binary_sha256': self.expected['binary_sha256'],
                            'engine_commit': self.expected['engine_commit'],
                            'engine_tree': self.expected['engine_tree'],
                            'argv': ['synthetic-serve', '--max-model-len', '1048576'],
                            'env': {'SYNTHETIC_FIXTURE': '1'}, 'ready': True}]}
        p = write(self.root, 'identity.json', encoded(observation))
        self.doc['identity_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        self.receipt = self.root / 'receipt.json'

    def validate(self):
        self.receipt.write_bytes(encoded(self.doc))
        return e.validate_receipt(self.receipt, evidence_root=self.root, expected=self.expected)

    def canary_receipt(self, **changes):
        """A sibling archetype canary receipt (different runtime_id/profile, all-PASS gates)."""
        canary = copy.deepcopy(self.doc)
        for key in ('canary_covered',):
            canary.pop(key, None)
        canary.update(runtime_id='synthetic-canary', profile='tp2',
                      validation_policy=e.TIERED_CANARY_POLICY, release_canary=True)
        canary.update(changes)
        return write(self.root, 'canary-receipt.json', encoded(canary))

    def add_canary_covered(self, **overrides):
        """Write valid tiered-canary provenance on ``self.doc``, then apply adversarial overrides."""
        canary = self.canary_receipt()
        self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
        self.doc['choice_closure_sha256'] = HEX64
        block = dict(tier='T1', new=False, reasons=[], closure_equal=True,
                     covered_by_choice='tp2', covered_by_archetype='dense_dflash2_vlm',
                     covered_by_receipt={'path': 'canary-receipt.json', 'sha256': sha(canary.read_bytes())})
        for key, value in overrides.items():
            if value is Ellipsis:
                block.pop(key, None)
            else:
                block[key] = value
        self.doc['canary_covered'] = block
        return canary

    def carry_with_topology(self, gate='doctor', **provenance):
        """Declare ``gate`` carried from an earlier build, optionally with X235 topology provenance."""
        other = other_build()
        p = self.root / (gate + '.json')
        raw = json.loads(p.read_bytes())
        for key in ('engine_commit', 'engine_tree', 'binary_sha256', 'release_lock_sha256'):
            raw[key] = other[key]
        p.write_bytes(encoded(raw))
        self.doc['gates'][gate]['evidence'][0]['sha256'] = sha(p.read_bytes())
        rerun = [g for g in GATES if g != gate]
        record = {'source_engine_commit': other['engine_commit'],
                  'source_engine_tree': other['engine_tree'],
                  'source_binary_sha256': other['binary_sha256'],
                  'source_receipt_sha256': 'a' * 64,
                  'rerun_gates': rerun}
        record.update(provenance)
        self.doc['rerun_gates'] = rerun
        self.doc['carried_gates'] = {gate: record}


class LegacyCompatibility(ProvenanceFixture):
    """No provenance: byte-identical verification for every pre-v0.1.5 seal."""

    def test_a_legacy_receipt_verifies_unchanged(self):
        before = encoded(self.doc)
        self.assertEqual(self.validate(), self.doc)
        self.assertEqual(encoded(self.doc), before, 'validation must not rewrite the receipt')

    def test_a_legacy_carried_gate_without_topology_provenance_still_verifies(self):
        self.carry_with_topology('doctor')
        self.assertNotIn('topology_carried_from', self.doc['carried_gates']['doctor'])
        self.assertEqual(self.validate(), self.doc)

    def test_an_absent_policy_is_not_written_and_is_not_required(self):
        self.assertNotIn('validation_policy', self.doc)
        self.assertEqual(self.validate(), self.doc)

    def test_the_default_policy_is_never_named(self):
        # `strict` is the default; writing it is a forgery of the provenance contract.
        for value in ('strict', 'Strict', 'strict ', '', True, ['tiered-canary']):
            with self.subTest(value=value):
                self.setUp()
                self.doc['validation_policy'] = value
                with self.assertRaisesRegex(ValueError, 'validation_policy|unknown validation_policy'):
                    self.validate()

    def test_only_the_tiered_canary_policy_is_accepted(self):
        self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
        self.assertEqual(self.validate(), self.doc)


class ChoiceClosureProvenance(ProvenanceFixture):
    """X235 PR-V2: the optional choice closure digest is strict 64-hex, never symbolic."""

    def test_a_valid_closure_digest_is_accepted(self):
        self.doc['choice_closure_sha256'] = HEX64
        self.assertEqual(self.validate(), self.doc)

    def test_every_malformed_closure_digest_is_refused(self):
        bad = {'uppercase': 'A' * 64, 'short': '1' * 63, 'long': '1' * 65, 'symbolic': 'HEAD',
               'truncated': '1' * 12, 'empty': '', 'int': 1, 'null': None, 'list': [HEX64]}
        for label, value in bad.items():
            with self.subTest(label):
                self.setUp()
                self.doc['choice_closure_sha256'] = value
                with self.assertRaises(ValueError):
                    self.validate()


class ReleaseCanaryFlag(ProvenanceFixture):
    """X235 PR-V3: a canary receipt declares ``release_canary: true`` (a boolean, never a string)."""

    def test_a_canary_may_declare_itself(self):
        self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
        self.doc['choice_closure_sha256'] = 'a' * 64
        self.doc['release_canary'] = True
        self.assertEqual(self.validate(), self.doc)

    def test_a_canary_without_policy_or_closure_is_refused(self):
        self.doc['release_canary'] = True
        with self.assertRaisesRegex(ValueError, 'release_canary requires validation_policy'):
            self.validate()
        self.setUp()
        self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
        self.doc['release_canary'] = True
        with self.assertRaisesRegex(ValueError, 'release_canary requires choice_closure_sha256'):
            self.validate()

    def test_a_non_canary_may_declare_false(self):
        self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
        self.doc['release_canary'] = False
        self.assertEqual(self.validate(), self.doc)

    def test_truthy_and_falsy_non_booleans_are_refused(self):
        for value in ('true', 1, 0, '', [], {}):
            with self.subTest(value=value):
                self.setUp()
                self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
                self.doc['release_canary'] = value
                with self.assertRaisesRegex(ValueError, 'release_canary must be a boolean'):
                    self.validate()


class CanaryCoveredProvenance(ProvenanceFixture):
    """X235 PR-V3: a non-canary T1 choice's coverage proof, strictly and fail-closed."""

    def test_a_valid_canary_covered_receipt_is_accepted(self):
        self.add_canary_covered()
        self.assertEqual(self.validate(), self.doc)

    def test_coverage_without_the_policy_is_refused(self):
        self.add_canary_covered()
        del self.doc['validation_policy']
        with self.assertRaisesRegex(ValueError, 'canary_covered requires validation_policy'):
            self.validate()

    def test_coverage_without_a_closure_digest_is_refused(self):
        self.add_canary_covered()
        del self.doc['choice_closure_sha256']
        with self.assertRaisesRegex(ValueError, 'canary_covered requires choice_closure_sha256'):
            self.validate()

    def test_a_canary_is_never_canary_covered(self):
        self.add_canary_covered()
        self.doc['release_canary'] = True
        with self.assertRaisesRegex(ValueError, 'a release canary is never canary_covered'):
            self.validate()

    def test_only_tier_t1_may_be_covered(self):
        for tier in ('T0', 'T2', 'T3', 't1', '', None, 1):
            with self.subTest(tier=tier):
                self.setUp()
                self.add_canary_covered(tier=tier)
                with self.assertRaisesRegex(ValueError, 'canary_covered requires tier T1'):
                    self.validate()

    def test_a_new_choice_is_never_covered(self):
        for value in (True, 'false', 0, None):
            with self.subTest(value=value):
                self.setUp()
                self.add_canary_covered(new=value)
                with self.assertRaisesRegex(ValueError, 'not valid for a new choice'):
                    self.validate()
        self.setUp()
        self.add_canary_covered(new=...)
        with self.assertRaisesRegex(ValueError, 'invalid canary_covered provenance'):
            self.validate()

    def test_any_trigger_reason_blocks_coverage(self):
        for reasons in (['shared kernel file changed'], ['capability: server sampling/template files'], 'none', 1):
            with self.subTest(reasons=reasons):
                self.setUp()
                self.add_canary_covered(reasons=reasons)
                with self.assertRaisesRegex(ValueError, 'canary_covered requires an empty reasons list'):
                    self.validate()

    def test_an_unproven_or_non_boolean_closure_is_refused(self):
        # `closure_equal` must be the boolean True: absent, false, or truthy strings never downgrade.
        for value in (False, 'true', 1, None):
            with self.subTest(value=value):
                self.setUp()
                self.add_canary_covered(closure_equal=value)
                with self.assertRaisesRegex(ValueError, 'canary_covered requires a proven equal closure'):
                    self.validate()
        self.setUp()
        self.add_canary_covered(closure_equal=...)
        with self.assertRaisesRegex(ValueError, 'invalid canary_covered provenance'):
            self.validate()

    def test_the_block_shape_is_closed(self):
        for block in (True, {}, [], 'tp2', dict(tier='T1')):
            with self.subTest(block=block):
                self.setUp()
                self.doc['validation_policy'] = e.TIERED_CANARY_POLICY
                self.doc['choice_closure_sha256'] = HEX64
                self.doc['canary_covered'] = block
                with self.assertRaisesRegex(ValueError, 'invalid canary_covered provenance'):
                    self.validate()

    def test_an_extra_key_is_refused(self):
        self.add_canary_covered(weekly_sweep_required=True)
        with self.assertRaisesRegex(ValueError, 'invalid canary_covered provenance'):
            self.validate()

    def test_a_missing_field_is_refused(self):
        for key in ('tier', 'new', 'reasons', 'closure_equal', 'covered_by_choice',
                    'covered_by_archetype', 'covered_by_receipt'):
            with self.subTest(key=key):
                self.setUp()
                self.add_canary_covered(**{key: ...})
                with self.assertRaisesRegex(ValueError, 'invalid canary_covered provenance'):
                    self.validate()

    def test_choice_and_archetype_must_be_valid_choice_ids(self):
        for key in ('covered_by_choice', 'covered_by_archetype'):
            for value in ('', 'Bad Choice', 'Upper', '-leading', 1, None, ['tp2']):
                with self.subTest(key=key, value=value):
                    self.setUp()
                    self.add_canary_covered(**{key: value})
                    with self.assertRaisesRegex(ValueError, 'invalid %s in canary_covered' % key):
                        self.validate()

    def test_coverage_cannot_name_its_own_choice(self):
        for value in ('single', 'synthetic-demo'):
            with self.subTest(value=value):
                self.setUp()
                self.add_canary_covered(covered_by_choice=value)
                with self.assertRaisesRegex(ValueError, 'cannot name the receipt itself'):
                    self.validate()

    def test_coverage_cannot_point_at_its_own_receipt(self):
        self.add_canary_covered()
        self.receipt.write_bytes(encoded(self.doc))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': self.receipt.name,
                                                           'sha256': sha(self.receipt.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'cannot point at its own receipt'):
            self.validate()

    def test_the_covering_receipt_is_hash_pinned(self):
        self.add_canary_covered()
        self.doc['canary_covered']['covered_by_receipt']['sha256'] = '2' * 64
        with self.assertRaisesRegex(ValueError, 'canary receipt hash drift'):
            self.validate()

    def test_the_covering_receipt_must_exist_under_the_evidence_root(self):
        self.add_canary_covered()
        self.doc['canary_covered']['covered_by_receipt']['path'] = 'missing-canary.json'
        with self.assertRaises(ValueError):
            self.validate()

    def test_the_covering_receipt_reference_shape_is_closed(self):
        for ref in ('canary-receipt.json', {'path': 'canary-receipt.json'},
                    {'path': 'canary-receipt.json', 'sha256': HEX64, 'mode': 420}, []):
            with self.subTest(ref=ref):
                self.setUp()
                self.add_canary_covered(covered_by_receipt=ref)
                with self.assertRaisesRegex(ValueError, 'canary receipt reference required'):
                    self.validate()

    def test_the_cover_must_name_the_canary_receipt(self):
        self.add_canary_covered()
        self.doc['canary_covered']['covered_by_choice'] = 'other-choice'
        with self.assertRaisesRegex(ValueError, 'does not name the canary receipt'):
            self.validate()

    def test_a_forged_canary_must_declare_itself(self):
        # A sibling receipt that never declares release_canary is not a canary.
        self.add_canary_covered()
        forged = json.loads((self.root / 'canary-receipt.json').read_bytes())
        del forged['release_canary']
        p = write(self.root, 'forged-canary.json', encoded(forged))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'does not declare release_canary'):
            self.validate()

    def test_the_cover_itself_cannot_be_covered(self):
        self.add_canary_covered()
        forged = json.loads((self.root / 'canary-receipt.json').read_bytes())
        forged['canary_covered'] = dict(self.doc['canary_covered'])
        p = write(self.root, 'chained-canary.json', encoded(forged))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'cannot itself be canary_covered'):
            self.validate()

    def test_the_cover_must_declare_the_policy(self):
        self.add_canary_covered()
        forged = json.loads((self.root / 'canary-receipt.json').read_bytes())
        del forged['validation_policy']
        p = write(self.root, 'policy-less-canary.json', encoded(forged))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'lacks the tiered-canary policy'):
            self.validate()

    def test_the_cover_must_be_an_all_pass_qualification(self):
        self.add_canary_covered()
        forged = json.loads((self.root / 'canary-receipt.json').read_bytes())
        forged['gates']['capability'] = dict(forged['gates']['capability'], status='FAIL')
        p = write(self.root, 'failing-canary.json', encoded(forged))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'not an all-PASS qualification'):
            self.validate()

    def test_a_non_receipt_cannot_be_the_cover(self):
        self.add_canary_covered()
        forged = json.loads((self.root / 'canary-receipt.json').read_bytes())
        forged['schema'] = 'rexl3.gate-evidence.v1'
        p = write(self.root, 'not-a-receipt.json', encoded(forged))
        self.doc['canary_covered']['covered_by_receipt'] = {'path': p.name, 'sha256': sha(p.read_bytes())}
        with self.assertRaisesRegex(ValueError, 'must be a qualification receipt'):
            self.validate()


class TopologyDedupProvenance(ProvenanceFixture):
    """X235 PR-V1: harness gates may name their canonical topology host; nothing else may."""

    def test_a_harness_gate_may_carry_from_its_topology_host(self):
        for gate in sorted(e.TOPOLOGY_CARRY_GATES):
            with self.subTest(gate=gate):
                self.setUp()
                self.carry_with_topology(gate, topology_carried_from='qwen38-single-262k')
                self.assertEqual(self.validate(), self.doc)

    def test_a_non_harness_gate_may_not_carry_from_topology(self):
        # exactness/prefix_cache are rerun-only (refused earlier), so they cannot exercise this rule.
        for gate in ('vision', 'context', 'performance', 'quality'):
            with self.subTest(gate=gate):
                self.setUp()
                self.carry_with_topology(gate, topology_carried_from='qwen38-single-262k')
                with self.assertRaisesRegex(ValueError, 'only valid for harness gates'):
                    self.validate()

    def test_topology_provenance_may_not_name_the_receipt_profile(self):
        for gate in sorted(e.TOPOLOGY_CARRY_GATES):
            with self.subTest(gate=gate):
                self.setUp()
                self.carry_with_topology(gate, topology_carried_from='single')
                with self.assertRaisesRegex(ValueError, 'cannot name the receipt profile itself'):
                    self.validate()

    def test_the_topology_source_must_be_a_valid_choice_id(self):
        for value in ('', 'Bad Choice', 'Upper', '-leading', 1, None, ['host']):
            with self.subTest(value=value):
                self.setUp()
                self.carry_with_topology('doctor', topology_carried_from=value)
                with self.assertRaisesRegex(ValueError, 'invalid topology_carried_from'):
                    self.validate()

    def test_topology_provenance_does_not_excuse_a_fresh_rerun_gate(self):
        self.carry_with_topology('doctor', topology_carried_from='qwen38-single-262k')
        self.doc['carried_gates']['doctor']['rerun_gates'] = []
        with self.assertRaisesRegex(ValueError, 'rerun_gates must name at least one'):
            self.validate()

    def test_topology_provenance_is_shape_checked_on_its_own(self):
        source = {'source_engine_commit': 'a' * 40, 'source_engine_tree': 'b' * 40,
                  'source_binary_sha256': 'c' * 64, 'source_receipt_sha256': 'd' * 64,
                  'rerun_gates': ['exactness']}
        e.validate_carried_gate_source(dict(source, topology_carried_from='qwen38-single-262k'))
        for value in ('Bad Choice', 1, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'invalid topology_carried_from'):
                    e.validate_carried_gate_source(dict(source, topology_carried_from=value))


class ApprovalProvenanceMirror(unittest.TestCase):
    """The approval mirrors its receipts' tiered-canary provenance; absent means absent on both sides."""

    def setUp(self):
        self.covered = dict(tier='T1', new=False, reasons=[], closure_equal=True, covered_by_choice='tp2',
                            covered_by_archetype='dense_dflash2_vlm',
                            covered_by_receipt={'path': 'canary-receipt.json', 'sha256': HEX64})

    def approval(self, **changes):
        doc = {'profiles': {'single': {'receipt': {'path': 'r.json', 'sha256': HEX64},
                                       'identity': {}, 'canary_covered': copy.deepcopy(self.covered)}},
               'validation_policy': e.TIERED_CANARY_POLICY}
        doc.update(changes)
        return doc

    def receipt(self, **changes):
        doc = {'canary_covered': copy.deepcopy(self.covered), 'validation_policy': e.TIERED_CANARY_POLICY}
        doc.update(changes)
        return doc

    def test_absent_provenance_verifies_identically(self):
        e.validate_approval_canary_provenance({'profiles': {'single': {'receipt': {}, 'identity': {}}}},
                                              {'single': {'schema': 'rexl3.qualification.v1'}})

    def test_a_mirrored_record_is_accepted(self):
        e.validate_approval_canary_provenance(self.approval(), {'single': self.receipt()})

    def test_an_unknown_or_default_policy_is_refused(self):
        for policy in ('strict', 'Tiered-Canary', '', 1, ['tiered-canary']):
            with self.subTest(policy=policy):
                with self.assertRaisesRegex(ValueError, 'unknown validation_policy'):
                    e.validate_approval_canary_provenance(self.approval(validation_policy=policy),
                                                          {'single': self.receipt()})

    def test_provenance_without_the_policy_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'requires validation_policy'):
            e.validate_approval_canary_provenance({'profiles': {'single': {'receipt': {}, 'identity': {}}}},
                                                  {'single': self.receipt()})

    def test_a_canary_flag_also_requires_the_policy(self):
        with self.assertRaisesRegex(ValueError, 'requires validation_policy'):
            e.validate_approval_canary_provenance({'profiles': {'single': {'receipt': {}, 'identity': {}}}},
                                                  {'single': {'release_canary': True}})

    def test_a_mismatched_record_is_refused(self):
        forged = copy.deepcopy(self.covered)
        forged['covered_by_choice'] = 'someone-else'
        with self.assertRaisesRegex(ValueError, 'does not match the receipt'):
            e.validate_approval_canary_provenance(self.approval(), {'single': self.receipt(canary_covered=forged)})

    def test_a_record_on_one_side_only_is_refused(self):
        approval = self.approval()
        del approval['profiles']['single']['canary_covered']
        with self.assertRaisesRegex(ValueError, 'approval omits canary_covered'):
            e.validate_approval_canary_provenance(approval, {'single': self.receipt()})

    def test_an_approval_only_record_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'does not match the receipt'):
            e.validate_approval_canary_provenance(self.approval(),
                                                  {'single': {'schema': 'rexl3.qualification.v1'}})

    def test_a_receipt_policy_that_differs_from_the_approval_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'differs from the approval'):
            e.validate_approval_canary_provenance(self.approval(validation_policy=e.TIERED_CANARY_POLICY),
                                                  {'single': self.receipt(validation_policy='strict')})


if __name__ == '__main__':
    unittest.main()
