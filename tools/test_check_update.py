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


class Leaving(Repo):
    """updates/leaving.json: a profile is announced, stays for the notice period, and only then is in no build."""
    def entry(self, **edit):
        return {'runtime_id': 'm', 'reason': 'Another one does the same', 'use': {'profile': 'new', 'runtime_id': 'n', 'why': 'same memory'}, 'issue': 7,
                'announced': '2027-01-01', 'announced_after': 'v0.1.8', 'until': '2027-02-01', 'last_release': None, 'left': None, 'urgent': None} | edit

    def listed(self, **profiles):
        return {cu.LEAVING: json.dumps({'schema': 'rexl3.leaving.v1', 'profiles': profiles})}

    def build(self, text, more=None, **profiles):
        """A tested build that holds these models: {runtime id: its profiles}."""
        return self.update({'crates/a.rs': text, **(more or {})}, models=[{'runtime_id': rid} for rid in profiles], profiles=profiles)

    def releases(self, *tags, models=('m', 'n')):
        return {f'releases/{tag}/manifest.json': json.dumps({'models': [{'runtime_id': rid} for rid in models]}) for tag in tags}

    def test_an_announcement_alone_is_checked(self):
        self.assertFalse(cu.check(self.repo, self.base, self.commit(self.listed(old=self.entry()))))
        self.assertFalse(cu.check(self.repo, self.base, self.commit(self.listed(old=self.entry(use=None)))))
        for edit, text in (({'until': '2027-01-30'}, 'at least 30 days'), ({'until': 'February'}, 'a day looks like'), ({'until': '2027-02-30'}, 'old: day .*range'),
                           ({'reason': 'a\x1b[2Jb'}, 'one printable line'), ({'issue': 0}, '`issue`'), ({'announced_after': '0.1.8'}, 'not a release'),
                           ({'runtime_id': '../x'}, 'not the name'), ({'extra': 1}, 'needs exactly'), ({'use': {'profile': 'old', 'runtime_id': 'm', 'why': 'x'}}, 'leaving too'),
                           ({'use': 'new'}, '`use` needs'), ({'left': '2027-01-31', 'last_release': 'v0.1.9'}, '`left` is before'), ({'left': '2027-02-01'}, 'newer than'),
                           ({'left': '2027-02-01', 'last_release': 'v0.1.8'}, 'newer than')):
            with self.subTest(edit=edit), self.assertRaisesRegex(cu.Refused, text):
                cu.check(self.repo, self.base, self.commit(self.listed(old=self.entry(**edit))))
        self.refused(self.base, self.commit({cu.LEAVING: '{"schema": "x"}'}), 'unknown form')
        self.refused(self.base, self.commit({cu.LEAVING: '{'}), cu.LEAVING + ' is not JSON')

    def test_no_profile_leaves_a_build_unannounced(self):
        first = self.build('2\n', m=['old', 'kept'], n=['new'])
        self.refused(first, self.build('3\n', m=['kept'], n=['new']), 'drops what .* does not show as left: old$')
        self.git('checkout', '-qb', 'whole', first)
        self.refused(first, self.build('3\n', n=['new']), 'does not show as left: kept, old$')
        self.git('checkout', '-qb', 'announced', first)
        told = self.commit(self.listed(old=self.entry()))
        self.refused(told, self.build('3\n', m=['kept'], n=['new']), 'does not show as left: old$')
        self.git('checkout', '-qb', 'left', told)
        left = self.listed(old=self.entry(left='2027-02-01', last_release='v0.1.9'))
        gone = self.build('3\n', {**left, **self.releases('v0.1.9')}, m=['kept'], n=['new'])
        self.assertTrue(cu.check(self.repo, told, gone))
        # It stays on the list, unless a build holds it again.
        self.refused(gone, self.commit(self.listed()), 'must keep the profiles that left: old')
        self.assertTrue(cu.check(self.repo, gone, self.build('4\n', m=['kept', 'old'], n=['new'])))

    def test_a_profile_that_left_is_in_no_build(self):
        first = self.build('2\n', m=['old', 'kept'])
        left = {**self.listed(old=self.entry(left='2027-02-01', last_release='v0.1.9')), **self.releases('v0.1.9')}
        self.refused(first, self.commit(left), 'the build still holds them: old')
        self.refused(first, self.build('3\n', left, m=['old', 'kept']), 'the build still holds them: old')

    def test_the_named_releases_are_the_real_ones(self):
        base = self.build('2\n', self.releases('v0.1.8', 'v0.1.10'), m=['old'], n=['new'])
        self.refused(base, self.commit(self.listed(old=self.entry())), 'is the latest release, v0.1.10')
        told = self.commit(self.listed(old=self.entry(announced_after='v0.1.10')))
        self.assertFalse(cu.check(self.repo, base, told))
        left = self.listed(old=self.entry(announced_after='v0.1.10', left='2027-02-01', last_release='v0.1.11'))
        self.refused(told, self.build('3\n', left, n=['new']), 'v0.1.11 does not hold it')
        self.git('checkout', '-qb', 'held', told)
        self.assertTrue(cu.check(self.repo, told, self.build('3\n', {**left, **self.releases('v0.1.11')}, n=['new'])))

    def test_an_urgent_one_skips_the_notice(self):
        first = self.build('2\n', m=['old'], n=['new'])
        now = self.entry(urgent='Its licence was withdrawn', until='2027-01-01', left='2027-01-01', use=None)
        self.assertTrue(cu.check(self.repo, first, self.build('3\n', self.listed(old=now), n=['new'])))

    def test_a_record_from_before_it_named_profiles_counts_by_model(self):
        first = self.update({'crates/a.rs': '2\n'}, models=[{'runtime_id': 'm'}, {'runtime_id': 'n'}])
        self.refused(first, self.build('3\n', n=['new']), 'does not show as left: m$')
        self.git('checkout', '-qb', 'left', first)
        left = {**self.listed(old=self.entry(left='2027-02-01', last_release='v0.1.9')), **self.releases('v0.1.9')}
        self.refused(first, self.commit(left), 'the build still holds them: old')
        self.assertTrue(cu.check(self.repo, first, self.build('3\n', n=['new'])))
        self.refused(self.git('rev-parse', 'HEAD'), self.update({'crates/a.rs': '4\n'}, models=[{'runtime_id': 'n'}]), 'no longer names its profiles')

    def test_a_record_names_the_profiles_of_each_model(self):
        self.refused(self.base, self.update({'crates/a.rs': '2\n'}, models=[{'runtime_id': 'm'}], profiles={}), 'profiles of each of its models')

    def test_it_owes_no_quality_run(self):
        first = self.update({'crates/a.rs': '2\n'}, models=[{'runtime_id': 'm'}], profiles={'m': ['old', 'kept']}, quality={'old': None, 'kept': None})
        told = self.commit(self.listed(old=self.entry()))
        with self.assertRaisesRegex(cu.Refused, 'before the release: kept$'):
            cu.check(self.repo, first, told, release=True)
        without = {'models': [{'runtime_id': 'm'}], 'profiles': {'m': ['old', 'kept']}}
        self.assertTrue(cu.check(self.repo, told, self.update({'crates/a.rs': '3\n'}, quality={'kept': None}, **without)))
        self.refused(self.git('rev-parse', 'HEAD'), self.update({'crates/a.rs': '4\n'}, quality={}, **without), 'forgets quality runs that are still owed: kept$')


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
