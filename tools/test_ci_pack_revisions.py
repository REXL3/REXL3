"""Tests for tools/ci_pack_revisions.py: synthetic locks and an injected HTTP layer, no network."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_pack_revisions as tool  # noqa: E402

REPO = 'owner/pack-a'
REV = '1' * 40
NEW = '2' * 40
DRAFT = 'owner/draft-b'
DREV = '3' * 40
SHARD = {'bytes': 1000, 'sha256': 'a' * 64}
CONFIG = {'bytes': 10, 'sha256': 'b' * 64}


def listing(sha, files):
    """A Hub revision record: shards carry an LFS sha256, small files only a size."""
    siblings = []
    for name, item in files.items():
        entry = {'rfilename': name, 'size': item['bytes']}
        if name.endswith('.safetensors'):
            entry['lfs'] = {'sha256': item['sha256'], 'size': item['bytes']}
        siblings.append(entry)
    siblings.append({'rfilename': 'README.md', 'size': 5})
    return {'sha': sha, 'gated': False, 'private': False, 'siblings': siblings}


class FakeHub:
    def __init__(self, answers):
        self.answers = answers  # {(repo, revision): [(status, info), ...] or (status, info)}
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        path = url.split('/api/models/', 1)[1].split('?', 1)[0]
        repo, revision = path.rsplit('/revision/', 1)
        answer = self.answers.get((repo, revision), (404, None))
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        status, info = answer
        return status, info, '' if status == 200 else ('HTTP ' + str(status) if status else 'URLError')


class PackRevisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.files = {'model-00001-of-00001.safetensors': dict(SHARD), 'config.json': dict(CONFIG)}
        self.lock('runtimes/fam/model/v1', {'target': {'repo': REPO, 'revision': REV, 'files': self.files}})
        self.lock('runtimes/fam/model/v2', {'target': {'repo': REPO, 'revision': REV, 'files': self.files},
                                             'draft': {'repo': DRAFT, 'revision': DREV, 'files': {'config.json': dict(CONFIG)}}})
        self.sleeps = []

    def tearDown(self):
        self.tmp.cleanup()

    def lock(self, tree, packs):
        path = self.root / tree / 'model.lock.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        records = {role: dict(pack, fingerprint='sha256:' + 'f' * 64, license='x') for role, pack in packs.items()}
        path.write_text(json.dumps({'schema': 'rexl3.model-lock.v1', 'packs': records}))

    def successors(self, records):
        path = self.root / 'successors.json'
        path.write_text(json.dumps({'schema': 'rexl3.pack-revision-successors.v1', 'successors': records}))
        return str(path)

    def record(self, **changes):
        record = {'repo': REPO, 'revision': REV, 'successor': NEW, 'reason': 'history rewritten, same files',
                  'reference': 'REXL3/REXL3#128'}
        record.update(changes)
        return record

    def healthy(self):
        return {(REPO, REV): (200, listing(REV, self.files)), (DRAFT, DREV): (200, listing(DREV, {'config.json': CONFIG}))}

    def run_check(self, answers, successors=None):
        lines = []
        hub = FakeHub(answers)
        code = tool.check(self.root, successors, get=hub, sleep=self.sleeps.append, out=lines.append)
        return code, lines, hub

    def test_every_pin_resolving_with_its_files_passes_and_each_pin_is_fetched_once(self):
        code, lines, hub = self.run_check(self.healthy())
        self.assertEqual(code, 0)
        self.assertEqual(len(hub.urls), 2)  # two trees share one (repo, revision)
        self.assertTrue(all(url.endswith('?blobs=true') for url in hub.urls))
        self.assertIn('PASS repo=owner/pack-a revision=' + REV
                      + ' runtimes=runtimes/fam/model/v1:target, runtimes/fam/model/v2:target'
                      + ' (1 files by size and sha256, 1 by size)', lines)
        self.assertEqual(lines[-1], 'PASS pack-revisions: 2 pinned revisions in 2 runtime trees')

    def test_a_gone_revision_fails_naming_runtime_pack_and_revision(self):
        answers = self.healthy()
        answers[(REPO, REV)] = (404, None)
        code, lines, _ = self.run_check(answers)
        self.assertEqual(code, 1)
        self.assertIn('FAIL revision-gone repo=owner/pack-a revision=' + REV
                      + ' runtimes=runtimes/fam/model/v1:target, runtimes/fam/model/v2:target:'
                      + ' HTTP 404: the revision is not in the repository', lines)
        self.assertTrue(lines[-1].startswith('FAIL pack-revisions: 1 failed, 0 not checked'))
        self.assertEqual(self.sleeps, [])  # a 404 is an answer, not retried

    def test_a_repository_hidden_from_anonymous_clients_fails(self):
        answers = self.healthy()
        answers[(DRAFT, DREV)] = (401, None)
        code, lines, _ = self.run_check(answers)
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL repo-not-visible repo=owner/draft-b revision=' + DREV
                                            + ' runtimes=runtimes/fam/model/v2:draft: HTTP 401') for line in lines))

    def test_missing_resized_or_rehashed_files_fail_by_name(self):
        changed = {'model-00001-of-00001.safetensors': {'bytes': 1000, 'sha256': 'c' * 64}}
        for files, problem in ((changed, 'file-sha256 runtimes/fam/model/v1:target file=model-00001-of-00001.safetensors'),
                               ({'config.json': {'bytes': 11, 'sha256': 'b' * 64}},
                                'file-size runtimes/fam/model/v1:target file=config.json locked=10 hub=11'),
                               ({}, 'file-missing runtimes/fam/model/v1:target file=config.json')):
            answers = self.healthy()
            hub_files = dict(self.files)
            hub_files.pop('config.json') if not files else hub_files.update(files)
            answers[(REPO, REV)] = (200, listing(REV, hub_files))
            code, lines, _ = self.run_check(answers)
            self.assertEqual(code, 1)
            failure = [line for line in lines if line.startswith('FAIL locked-files')]
            self.assertEqual(len(failure), 1, lines)
            self.assertIn(problem, failure[0])

    def test_an_answer_for_another_commit_fails(self):
        answers = self.healthy()
        answers[(REPO, REV)] = (200, listing(NEW, self.files))
        code, lines, _ = self.run_check(answers)
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL pin repo=owner/pack-a') and 'answered for commit ' + NEW in line
                            for line in lines))

    def test_a_branch_name_pin_fails_without_a_request(self):
        self.lock('runtimes/fam/other', {'target': {'repo': 'owner/c', 'revision': 'main', 'files': {'config.json': CONFIG}}})
        code, lines, hub = self.run_check(self.healthy())
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL pin repo=owner/c revision=main') for line in lines))
        self.assertFalse(any('/owner/c/' in url for url in hub.urls))

    def test_network_trouble_is_unchecked_not_gone_and_is_retried(self):
        answers = self.healthy()
        answers[(REPO, REV)] = [(503, None), (0, None), (429, None)]
        code, lines, hub = self.run_check(answers)
        self.assertEqual(code, 1)
        self.assertEqual(len([url for url in hub.urls if '/owner/pack-a/' in url]), tool.ATTEMPTS)
        self.assertEqual(self.sleeps, [2, 4])
        self.assertTrue(any(line.startswith('UNCHECKED repo=owner/pack-a') for line in lines))
        self.assertFalse(any('revision-gone' in line for line in lines))
        self.assertTrue(lines[-1].startswith('FAIL pack-revisions: 0 failed, 1 not checked'))

    def test_a_retry_that_gets_an_answer_uses_it(self):
        answers = self.healthy()
        answers[(REPO, REV)] = [(502, None), (200, listing(REV, self.files))]
        code, _, _ = self.run_check(answers)
        self.assertEqual(code, 0)
        self.assertEqual(self.sleeps, [2])

    def test_a_gated_repository_is_checked_and_noted(self):
        answers = self.healthy()
        info = listing(DREV, {'config.json': CONFIG})
        info['gated'] = 'manual'
        answers[(DRAFT, DREV)] = (200, info)
        code, lines, _ = self.run_check(answers)
        self.assertEqual(code, 0)
        self.assertTrue(any(line.startswith('PASS repo=owner/draft-b') and 'gated: downloading needs' in line for line in lines))

    def test_a_reviewed_successor_with_the_same_files_supersedes_a_gone_pin(self):
        answers = self.healthy()
        answers[(REPO, REV)] = (404, None)
        answers[(REPO, NEW)] = (200, listing(NEW, self.files))
        code, lines, _ = self.run_check(answers, self.successors([self.record()]))
        self.assertEqual(code, 0, lines)
        self.assertIn('SUPERSEDED repo=owner/pack-a revision=' + REV
                      + ' runtimes=runtimes/fam/model/v1:target, runtimes/fam/model/v2:target successor=' + NEW
                      + ' (1 files by size and sha256, 1 by size; REXL3/REXL3#128)', lines)

    def test_a_successor_without_the_locked_files_or_gone_itself_fails(self):
        answers = self.healthy()
        answers[(REPO, REV)] = (404, None)
        answers[(REPO, NEW)] = (200, listing(NEW, {'config.json': CONFIG}))
        code, lines, _ = self.run_check(answers, self.successors([self.record()]))
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL successor-files') and 'model-00001-of-00001.safetensors' in line
                            for line in lines))
        answers[(REPO, NEW)] = (404, None)
        code, lines, _ = self.run_check(answers, self.successors([self.record()]))
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL successor-gone') for line in lines))

    def test_a_successor_record_goes_stale_when_the_pin_resolves_or_nothing_pins_it(self):
        code, lines, _ = self.run_check(self.healthy(), self.successors([self.record()]))
        self.assertEqual(code, 1)
        self.assertTrue(any(line.startswith('FAIL stale-successor repo=owner/pack-a revision=' + REV + ' runtimes=')
                            for line in lines))
        code, lines, _ = self.run_check(self.healthy(), self.successors([self.record(repo='owner/unused')]))
        self.assertEqual(code, 1)
        self.assertIn('FAIL stale-successor repo=owner/unused revision=' + REV + ': no model.lock.json pins it; remove its '
                      'record from ' + str(self.root / 'successors.json'), lines)

    def test_malformed_inputs_are_usage_errors(self):
        for record in (self.record(extra='x'), self.record(successor='main'), self.record(successor=REV),
                       self.record(reason=' ')):
            with self.assertRaises(tool.UsageError):
                tool.load_successors(self.successors([record]))
        with self.assertRaises(tool.UsageError):
            tool.load_successors(self.successors([self.record(), self.record()]))
        (self.root / 'runtimes/fam/bad').mkdir(parents=True)
        (self.root / 'runtimes/fam/bad/model.lock.json').write_text('{"schema": "other"}')
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(tool.main(['--root', str(self.root)]), 2)
        self.assertIn('USAGE pack-revisions: runtimes/fam/bad/model.lock.json: not a rexl3.model-lock.v1 lock', stderr.getvalue())

    def test_a_tree_without_locks_is_a_usage_error(self):
        with tempfile.TemporaryDirectory() as empty:
            (Path(empty) / 'runtimes').mkdir()
            with self.assertRaises(tool.UsageError):
                tool.collect_pins(empty)

    def test_the_url_quotes_the_repository_and_revision(self):
        hub = FakeHub({})
        tool.fetch_revision('owner/name.with-dots', REV, get=hub, sleep=lambda _: None)
        self.assertEqual(hub.urls[0], 'https://huggingface.co/api/models/owner/name.with-dots/revision/' + REV + '?blobs=true')


if __name__ == '__main__':
    unittest.main()
