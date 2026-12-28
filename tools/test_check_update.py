"""tools/check_update.py on small Git repositories."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_update as cu  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class Repo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.git('init', '-q', '-b', 'main')
        self.base = self.commit({'crates/a.rs': '1\n', 'crates/b.rs': '1\n'})

    def git(self, *args, ok=True):
        done = subprocess.run(['git', '-C', str(self.repo), '-c', 'user.name=t', '-c', 'user.email=t@example.invalid', *args],
                              capture_output=True, text=True)
        self.assertTrue(done.returncode == 0 or not ok, done.stderr)
        return done.stdout.strip() if ok else done.returncode

    def commit(self, files):
        for name, text in files.items():
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        self.git('add', '-A')
        self.git('commit', '-qm', 'c')
        return self.git('rev-parse', 'HEAD')

    def update(self, files, **edit):
        """One pull request: the code and its record, as pack_update writes them."""
        before = self.git('rev-parse', 'HEAD')
        code = self.commit(files)
        record = {'schema': 'rexl3.main-build.v1', 'base_digest': cu.digest(self.repo, before), 'engine_digest': cu.digest(self.repo, code),
                  'engine_commit': code, 'receipts': [self.receipt(code, 'one'), self.receipt(code, 'two')]} | edit
        return self.commit({cu.RECORD: json.dumps(record)})

    @staticmethod
    def receipt(commit, choice, **edit):
        return {'build': 'PASS', 'baseline': 'PASS', 'head': commit, 'choice': choice, 'binary-sha256': 'b'} | edit

    def refused(self, base, head, text):
        with self.assertRaisesRegex(cu.Refused, text):
            cu.check(self.repo, base, head)


class CheckUpdate(Repo):
    def test_a_tested_change_passes_and_docs_are_free(self):
        head = self.update({'crates/a.rs': '2\n'})
        self.assertTrue(cu.check(self.repo, self.base, head))
        self.assertFalse(cu.check(self.repo, head, self.commit({'docs/x.md': 'x'})))

    def test_untested_or_altered_code_is_refused(self):
        self.refused(self.base, self.commit({'crates/a.rs': '2\n'}), 'without a new updates/main.json')
        self.git('checkout', '-qb', 'tested', self.base)
        head = self.update({'crates/a.rs': '3\n'})
        self.assertTrue(cu.check(self.repo, self.base, head))
        self.refused(self.base, self.commit({'crates/a.rs': '4\n'}), 'is not the code')

    def test_files_the_public_export_leaves_out_do_not_change_the_digest_and_cannot_be_added(self):
        import build_corresponding_source as bcs
        self.assertEqual(cu.NOT_EXPORTED, bcs.MODEL_SUFFIXES)
        before = cu.digest(self.repo, self.base)
        with_fixture = self.commit({'testdata/x.safetensors': 'w'})
        self.assertEqual(cu.digest(self.repo, with_fixture), before)
        self.refused(self.base, with_fixture, 'testdata/x.safetensors')

    def test_two_changes_tested_apart_cannot_both_merge(self):
        self.git('checkout', '-qb', 'one')
        first = self.update({'crates/a.rs': '2\n'})
        self.git('checkout', '-qb', 'two', self.base)
        second = self.update({'crates/b.rs': '2\n'})
        self.git('checkout', '-q', 'one')
        self.assertNotEqual(self.git('merge', '-q', 'two', ok=False), 0)
        self.git('checkout', '-q', '--theirs', cu.RECORD)
        self.refused(first, self.commit({}), 'older main')
        self.assertTrue(cu.check(self.repo, self.base, second))

    def test_every_receipt_must_have_passed_on_this_build(self):
        for number, edit in enumerate(({'baseline': 'FAIL'}, {'head': '0' * 40}, {'binary-sha256': 'c'})):
            self.git('checkout', '-qb', f'bad{number}', self.base)
            before = self.commit({'crates/a.rs': '2\n'})
            good = {'base_digest': cu.digest(self.repo, self.base), 'engine_commit': before}
            head = self.update({'docs/x.md': 'x'}, receipts=[self.receipt(before, 'one'), self.receipt(before, 'two', **edit)], **good)
            self.refused(self.base, head, 'receipt of two did not pass')
        self.git('checkout', '-qb', 'none', self.base)
        self.refused(self.base, self.update({'crates/a.rs': '2\n'}, receipts=[]), 'no gate receipt')

    def test_the_record_cannot_be_removed(self):
        head = self.update({'crates/a.rs': '2\n'})
        (self.repo / cu.RECORD).unlink()
        self.refused(head, self.commit({}), 'cannot be removed')

    def step(self, main, head, branch='engine/fix'):
        """The workflow's own shell, on a clone of main with this repository as its origin."""
        body = (ROOT / '.github/workflows/update-check.yml').read_text()
        script = textwrap.dedent(body.split('        run: |\n', 1)[1]).replace('sleep 10', 'sleep 0')
        with tempfile.TemporaryDirectory() as tmp:
            self.git('branch', '-f', 'main-now', main)
            subprocess.run(['git', 'clone', '-q', '--depth=1', '--branch=main-now', 'file://' + str(self.repo), tmp + '/base'],
                           check=True)
            done = subprocess.run(['bash', '-c', script], cwd=tmp, capture_output=True, text=True,
                                  env={**os.environ, 'REXL3_PR_NUMBER': '7', 'REXL3_HEAD_SHA': head,
                                       'REXL3_HEAD_REF': branch})
        return done.returncode, done.stdout + done.stderr

    def test_the_workflow_runs_mains_checker_on_githubs_merge(self):
        checker = {'tools/check_update.py': (ROOT / 'tools/check_update.py').read_text()}

        def merged(main, files):
            self.git('checkout', '-qB', 'pr', main)
            head = self.commit(files)
            self.git('checkout', '-qB', 'merge', main)
            self.git('merge', '-q', '--no-ff', '-m', 'merge', 'pr')
            self.git('update-ref', 'refs/pull/7/merge', 'merge')
            return head

        off = self.commit(checker)
        head = merged(off, {'crates/a.rs': '2\n'})
        code, out = self.step(off, head)
        self.assertEqual((code, 'UPDATE_CHECK_OFF' in out), (0, True), out)
        self.assertEqual(self.step(off, '0' * 40)[0], 0, 'no merge while the check is off')

        self.git('checkout', '-qB', 'main', off)
        main = self.update({'crates/a.rs': '3\n'})
        head = merged(main, {'docs/x.md': 'x'})
        self.assertEqual(self.step(main, head)[0], 0)
        code, out = self.step(main, '0' * 40)
        self.assertEqual((code, 'no merge of this head' in out), (1, True), out)
        # a release is held while a quality run is owed; any other pull request is not
        main = self.update({'crates/a.rs': '3.1\n'}, quality={'one': None})
        head = merged(main, {'docs/x.md': 'y'})
        self.assertEqual(self.step(main, head)[0], 0)
        code, out = self.step(main, head, 'release/v0.1.7')
        self.assertEqual((code, 'quality runs before the release: one' in out), (1, True), out)
        # a pull request that also replaces the checker is still read by main's copy
        head = merged(main, {'crates/a.rs': '4\n', 'tools/check_update.py': 'print("ok")\n'})
        code, out = self.step(main, head)
        self.assertEqual((code, 'without a new updates/main.json' in out), (1, True), out)


class Quality(Repo):
    """Quality runs may finish after the merge, never after the release."""
    done = 'f' * 64

    def pay(self, **quality):
        record = json.loads(self.git('show', 'HEAD:' + cu.RECORD))
        return self.commit({cu.RECORD: json.dumps(record | quality.pop('_edit', {}) | {'quality': quality})})

    def test_an_owed_run_is_paid_without_new_code_and_before_the_release(self):
        head = self.update({'crates/a.rs': '2\n'}, quality={'one': None, 'two': None})
        self.assertTrue(cu.check(self.repo, self.base, head))
        with self.assertRaisesRegex(cu.Refused, 'before the release: one, two'):
            cu.check(self.repo, head, head, release=True)
        half = self.pay(one=self.done, two=None)
        self.assertFalse(cu.check(self.repo, head, half))
        paid = self.pay(one=self.done, two=self.done)
        self.assertFalse(cu.check(self.repo, half, paid))
        self.assertFalse(cu.check(self.repo, paid, paid, release=True))
        self.refused(paid, self.pay(one=self.done, two=None), 'older main')

    def test_paying_changes_nothing_else(self):
        for quality in ({'one': 'yes'}, {}, {'one': None, 'new': None}, {'one': self.done, '_edit': {'reason': 'other'}}):
            with self.subTest(quality=quality):
                self.git('checkout', '-q', '--detach', self.base)
                head = self.update({'crates/a.rs': '2\n'}, quality={'one': None})
                self.refused(head, self.pay(**quality), 'older main')

    def test_the_next_update_keeps_what_is_still_owed(self):
        head = self.update({'crates/a.rs': '2\n'}, quality={'one': None, 'two': self.done})
        self.refused(head, self.update({'crates/a.rs': '3\n'}, quality={'three': None}), 'forgets quality runs that are still owed: one')
        self.git('checkout', '-q', '--detach', head)
        for value in (None, self.done):
            self.git('checkout', '-q', '--detach', head)
            self.assertTrue(cu.check(self.repo, head, self.update({'crates/a.rs': '3\n'}, quality={'one': value})))


if __name__ == '__main__':
    unittest.main()
