"""local-validation: LOCAL-VALIDATION v1 parsing, reviewer qualification, head/model binding, status attach.

No network: check_local_validation.api_json is patched; the status POST is captured via a fake opener.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import check_local_validation as l

REPO = 'REXL3/REXL3'
PR = 7
HEAD = 'a' * 40
OWNERS = {'am423', 'vcruz305'}


def review(login, state='APPROVED', body=None, commit_id=HEAD):
    return {'state': state, 'commit_id': commit_id, 'user': {'login': login}, 'body': body}


def block(head=HEAD, model='qwen3.8/qwen3.8-27b', pr=PR, **overrides):
    fields = {'pr': str(pr), 'head': head, 'model': model, 'host': 'gb10-1',
              'check_model_branch': 'PASS', 'assets': 'PASS', 'doctor': 'PASS', 'smoke': 'PASS',
              'gates': 'doctor lifecycle capability vision context exactness prefix_cache performance quality'}
    fields.update(overrides)
    return 'LOCAL-VALIDATION v1\n' + '\n'.join(f'{k}: {v}' for k, v in fields.items())


def pr_doc(state='open', author='vcruz305', ref='model/qwen3.8-27b'):
    return {'state': state, 'user': {'login': author}, 'head': {'ref': ref}}


class ParseBlockTest(unittest.TestCase):
    def test_valid_block(self):
        fields = l.parse_block(block())
        self.assertIsNotNone(fields)
        self.assertEqual(fields['head'], HEAD)
        self.assertEqual(fields['model'], 'qwen3.8/qwen3.8-27b')
        self.assertEqual(fields['check_model_branch'], 'PASS')

    def test_missing_or_extra_keys(self):
        # parse_block returns a dict whenever the header and required keys are present; semantic
        # validation happens at evaluation time (PASS fields, gates text).
        self.assertIsNone(l.parse_block('no block here'))
        self.assertIsNone(l.parse_block('LOCAL-VALIDATION v1\nhead: x'))
        fields = l.parse_block(block(pr='wrong'))
        self.assertIsNotNone(fields)
        self.assertEqual(fields['pr'], 'wrong')
        fields = l.parse_block(block(gates=''))
        self.assertIsNotNone(fields)
        self.assertEqual(fields['gates'], '')


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.owners_file = Path(self.tmp.name) / 'CODEOWNERS'
        self.owners_file.write_text('* @am423 @vcruz305\n')
        self.reviews = []

    def api_fake(self, path, token, **kwargs):
        if '/reviews' in path:
            return self.reviews
        raise AssertionError('unexpected API call: ' + path)

    def run_check(self, files, pr_doc, reviews=None):
        if reviews is not None:
            self.reviews = reviews
        with patch.object(l, 'api_json', side_effect=self.api_fake):
            return l.check_local_validation(REPO, PR, HEAD, 'token', OWNERS,
                                            pr_files=files, pr_doc=pr_doc)

    def test_not_a_model_pr_is_a_no_op_success(self):
        state, _ = self.run_check([{'filename': 'tools/check.py'}], pr_doc(ref='engine/check'))
        self.assertEqual(state, 'success')

    def test_release_model_and_registry_prs_need_the_other_maintainer(self):
        registry = [{'filename': 'runtimes/templates/APPROVALS.json'}]
        notes = [{'filename': 'releases/v0.1.7/NOTES.md'}, {'filename': 'crates/engine/src/lib.rs'}]
        for files, ref in ((registry, 'model/qwen3.8-27b-approval'), (notes, 'release/v0.1.7'), (registry, 'engine/any')):
            stale = review('am423', commit_id='b' * 40)
            for name, reviews, want in (
                    ('none', [], 'failure'),
                    ('approved', [review('am423')], 'success'),
                    ('by the author', [review('vcruz305')], 'failure'),
                    ('by someone else', [review('somebody')], 'failure'),
                    ('of an older head', [stale], 'failure'),
                    ('comment only', [review('am423', 'COMMENTED')], 'failure'),
                    ('approved, then a comment', [review('am423'), review('am423', 'COMMENTED')], 'success'),
                    ('approved, then changes requested', [review('am423'), review('am423', 'CHANGES_REQUESTED')], 'failure'),
                    ('dismissed', [review('am423', 'DISMISSED')], 'failure'),
                    ('deleted account', [review('am423') | {'user': None}], 'failure')):
                with self.subTest(ref=ref, review=name):
                    self.assertEqual(self.run_check(files, pr_doc(ref=ref), reviews=reviews)[0], want)

    def test_an_engine_pr_needs_no_approval_from_this_check(self):
        state, _ = self.run_check([{'filename': 'crates/engine/src/lib.rs'}], pr_doc(ref='engine/fix'), reviews=[])
        self.assertEqual(state, 'success')

    def test_model_pr_without_a_qualifying_review_fails(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        state, _ = self.run_check(files, pr_doc(), reviews=[review('am423', body='lgtm')])
        self.assertEqual(state, 'failure')

    def test_qualifying_review_passes(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        state, _ = self.run_check(files, pr_doc(), reviews=[review('am423', body=block())])
        self.assertEqual(state, 'success')

    def test_author_or_non_maintainer_reviews_do_not_qualify(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        for login in ('vcruz305', 'somebody'):
            state, _ = self.run_check(files, pr_doc(), reviews=[review(login, body=block())])
            self.assertEqual(state, 'failure', login)

    def test_stale_head_or_wrong_model_block_fails(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        for body in (block(head='b' * 40), block(model='qwen3.8/other'), block(pr=9)):
            with self.subTest(body=body):
                state, _ = self.run_check(files, pr_doc(), reviews=[review('am423', body=body)])
                self.assertEqual(state, 'failure')

    def test_stale_review_commit_is_rejected_even_when_the_body_names_the_head(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        stale = review('am423', body=block(), commit_id='b' * 40)
        state, _ = self.run_check(files, pr_doc(), reviews=[stale])
        self.assertEqual(state, 'failure')

    def test_malformed_block_is_ignored(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        state, _ = self.run_check(files, pr_doc(),
                                  reviews=[review('am423', body='LOCAL-VALIDATION v1\nhead: ' + HEAD + '\npr: 7\nmodel: x')])
        self.assertEqual(state, 'failure')

    def test_release_batch_and_per_model_blocks_cover_every_changed_model(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'},
                 {'filename': 'runtimes/qwen3.8/qwen3.8-flash-next/v1/approval.json'}]
        doc = pr_doc(ref='release/v0.1.2')
        batch = block().replace('model: qwen3.8/qwen3.8-27b',
                                'models: qwen3.8/qwen3.8-27b, qwen3.8/qwen3.8-flash-next')
        state, _ = self.run_check(files, doc, reviews=[review('am423', body=batch)])
        self.assertEqual(state, 'success')
        second = block(model='qwen3.8/qwen3.8-flash-next')
        state, _ = self.run_check(files, doc, reviews=[review('am423', body=block() + '\n\n' + second)])
        self.assertEqual(state, 'success')
        state, _ = self.run_check(files, doc, reviews=[review('am423', body=block())])
        self.assertEqual(state, 'failure')

    def test_sealed_receipt_validation_can_cover_a_release_batch(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'},
                 {'filename': 'runtimes/qwen3.8/qwen3.8-flash-next/v1/approval.json'}]
        body = block().replace('model: qwen3.8/qwen3.8-27b',
                               'models: qwen3.8/qwen3.8-27b qwen3.8/qwen3.8-flash-next')
        body += '\nsealed_receipts: PASS'
        state, _ = self.run_check(files, pr_doc(ref='release/v0.1.2'), reviews=[review('am423', body=body)])
        self.assertEqual(state, 'success')

    def sealed_only_block(self, model='qwen3.8/qwen3.8-27b', sealed='PASS'):
        # The release-cut form: no local doctor/smoke/assets/check_model_branch PASS lines at all.
        fields = {'pr': str(PR), 'head': HEAD, 'model': model, 'host': 'gb10-1',
                  'sealed_receipts': sealed, 'gates': 'sealed qualification receipts re-read'}
        return 'LOCAL-VALIDATION v1\n' + '\n'.join(f'{k}: {v}' for k, v in fields.items())

    def test_sealed_receipts_waiver_applies_only_to_release_branches(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        reviews = [review('am423', body=self.sealed_only_block())]
        state, _ = self.run_check(files, pr_doc(ref='release/v0.1.2'), reviews=reviews)
        self.assertEqual(state, 'success')
        # A model/<model> PR never gets the waiver: it needs the four local PASS fields.
        state, _ = self.run_check(files, pr_doc(ref='model/qwen3.8-27b'), reviews=reviews)
        self.assertEqual(state, 'failure')

    def test_sealed_receipts_waiver_needs_exactly_pass(self):
        files = [{'filename': 'runtimes/qwen3.8/qwen3.8-27b/v1/approval.json'}]
        for value in ('FAIL', 'pass', 'PASS (partial)', ''):
            with self.subTest(value=value):
                reviews = [review('am423', body=self.sealed_only_block(sealed=value))]
                state, _ = self.run_check(files, pr_doc(ref='release/v0.1.2'), reviews=reviews)
                self.assertEqual(state, 'failure')

    def test_status_attaches_to_the_head_sha(self):
        posted = []

        class FakeOpener:
            def urlopen(self, request, timeout=60):
                posted.append((request.full_url, request.data.decode()))
                class R:
                    status = 201
                    def __enter__(self):
                        return self
                    def __exit__(self, *exc):
                        return False
                return R()

        with patch('urllib.request.urlopen', FakeOpener().urlopen):
            l.set_status(REPO, HEAD, 'token', 'success', 'ok')
        self.assertEqual(len(posted), 1)
        self.assertIn(f'/repos/{REPO}/statuses/{HEAD}', posted[0][0])
        payload = json.loads(posted[0][1])
        self.assertEqual(payload['context'], 'local-validation')
        self.assertEqual(payload['state'], 'success')

    def test_a_review_on_a_fork_reports_the_answer_and_writes_no_status(self):
        args = ['--repo', REPO, '--pr', str(PR), '--head-sha', HEAD, '--token', 't', '--codeowners', str(self.owners_file)]
        for ref, read_only, code, written in (('engine/fix', 'true', 0, 0), ('release/v0.1.7', 'true', 1, 0),
                                              ('engine/fix', 'false', 0, 1), ('release/v0.1.7', 'false', 0, 1)):
            files = [{'filename': 'crates/engine/src/lib.rs'}]
            doc = pr_doc(ref=ref)
            with self.subTest(ref=ref, read_only=read_only), patch.dict('os.environ', {'REXL3_READ_ONLY': read_only}), \
                    patch.object(l, 'changed_files', return_value=files), patch('builtins.print'), \
                    patch.object(l, 'api_json', side_effect=lambda path, token: [] if '/reviews' in path else doc), \
                    patch.object(l, 'set_status') as status:
                self.assertEqual((l.main(args), status.call_count), (code, written))


if __name__ == '__main__':
    unittest.main()
