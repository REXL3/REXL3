"""Tests of tools/community_cpu_overlay.py on disposable folders."""
import os
import re
from pathlib import Path
import tempfile
import unittest

try:
    from . import community_cpu_overlay as ov
except ImportError:
    import community_cpu_overlay as ov


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='overlay-test-')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name) / 'base'
        self.cand = Path(self.tmp.name) / 'candidate'
        files = {
            'rust-toolchain.toml': '[toolchain]\nchannel = "1.89.0"\n',
            'rustfmt.toml': 'max_width = 120\n',
            '.cargo/config.toml': '[build]\n',
            'crates/a/src/lib.rs': 'pub fn a() {}\n',
            'crates/a/tests/a.rs': '#[test] fn a() { assert!(true); }\n',
            'testdata/golden.txt': 'abc\n',
            'tools/test_x.py': 'pass\n',
        }
        for root in (self.base, self.cand):
            for rel, text in files.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

    def test_unchanged_candidate_restores_nothing(self):
        restored, unchanged = ov.overlay(self.base, self.cand)
        self.assertEqual(restored, [])
        self.assertIn('crates/a/tests/a.rs', unchanged)
        self.assertNotIn('crates/a/src/lib.rs', unchanged)

    def test_weakened_test_fixture_and_toolchain_are_restored(self):
        (self.cand / 'crates/a/tests/a.rs').write_text('#[test] fn a() {}\n')
        (self.cand / 'testdata/golden.txt').write_text('anything\n')
        (self.cand / 'rust-toolchain.toml').write_text('[toolchain]\nchannel = "nightly"\n')
        (self.cand / 'tools/test_x.py').unlink()
        restored, _ = ov.overlay(self.base, self.cand)
        self.assertEqual(sorted(restored), ['crates/a/tests/a.rs', 'rust-toolchain.toml', 'testdata/golden.txt',
                                            'tools/test_x.py'])
        self.assertEqual((self.cand / 'testdata/golden.txt').read_text(), 'abc\n')
        self.assertIn('1.89.0', (self.cand / 'rust-toolchain.toml').read_text())

    def test_code_and_new_tests_of_the_pull_request_are_kept(self):
        (self.cand / 'crates/a/src/lib.rs').write_text('pub fn a() { changed(); }\n')
        (self.cand / 'crates/a/tests/new.rs').write_text('#[test] fn n() {}\n')
        ov.overlay(self.base, self.cand)
        self.assertIn('changed', (self.cand / 'crates/a/src/lib.rs').read_text())
        self.assertTrue((self.cand / 'crates/a/tests/new.rs').is_file())

    def test_symlink_in_place_of_a_test_is_replaced_by_the_file(self):
        outside = Path(self.tmp.name) / 'outside.txt'
        outside.write_text('secret\n')
        target = self.cand / 'testdata/golden.txt'
        target.unlink()
        os.symlink(outside, target)
        ov.overlay(self.base, self.cand)
        self.assertFalse(target.is_symlink())
        self.assertEqual(target.read_text(), 'abc\n')
        self.assertEqual(outside.read_text(), 'secret\n')

    def test_symlinked_parent_folder_is_refused(self):
        elsewhere = Path(self.tmp.name) / 'elsewhere'
        elsewhere.mkdir()
        tests = self.cand / 'crates/a/tests'
        for item in tests.iterdir():
            item.unlink()
        tests.rmdir()
        os.symlink(elsewhere, tests)
        with self.assertRaises(ov.Refused):
            ov.overlay(self.base, self.cand)
        self.assertEqual(list(elsewhere.iterdir()), [])

    def test_selection(self):
        self.assertEqual(ov.selected(['crates/x/src/a.rs', 'crates/x/tests/t.rs', 'crates/x/fixtures/f.bin', 'testdata/a',
                                      '.cargo/config.toml', 'tools/test_y.py', 'docs/tests.md', 'crates/x/src/a_test.rs']),
                         ['crates/x/tests/t.rs', 'crates/x/fixtures/f.bin', 'testdata/a', '.cargo/config.toml',
                          'tools/test_y.py', 'crates/x/src/a_test.rs'])

    def test_absent_fixture_gets_an_empty_stand_in_and_a_present_one_is_kept(self):
        listed = self.base / ov.ABSENT_LIST
        listed.parent.mkdir(parents=True, exist_ok=True)
        listed.write_text('# comment\n\ntestdata/big/a.safetensors\ntestdata/golden.txt\n')
        self.assertEqual(ov.stand_ins(self.base, self.cand), ['testdata/big/a.safetensors'])
        self.assertEqual((self.cand / 'testdata/big/a.safetensors').read_bytes(), b'')
        self.assertEqual((self.cand / 'testdata/golden.txt').read_text(), 'abc\n')
        # a symlink in place of the absent fixture is replaced, never followed
        outside = Path(self.tmp.name) / 'outside.bin'
        outside.write_bytes(b'keep')
        (self.cand / 'testdata/big/a.safetensors').unlink()
        os.symlink(outside, self.cand / 'testdata/big/a.safetensors')
        ov.stand_ins(self.base, self.cand)
        self.assertFalse((self.cand / 'testdata/big/a.safetensors').is_symlink())
        self.assertEqual(outside.read_bytes(), b'keep')
        self.assertEqual(ov.main(['--base', str(self.base), '--candidate', str(self.cand)]), 0)

    def test_absent_list_refuses_paths_outside_testdata_and_crates(self):
        listed = self.base / ov.ABSENT_LIST
        listed.parent.mkdir(parents=True, exist_ok=True)
        for bad in ('../x.bin', 'testdata/../../x.bin', '/etc/x', 'tools/x.py', 'testdata/a b'):
            listed.write_text(bad + '\n')
            with self.assertRaises(ov.Refused, msg=bad):
                ov.stand_ins(self.base, self.cand)
            self.assertEqual(ov.main(['--base', str(self.base), '--candidate', str(self.cand)]), 2)

    def test_no_absent_list_writes_nothing(self):
        self.assertEqual(ov.stand_ins(self.base, self.cand), [])

    def write(self, root, rel, text):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def run_cli(self, author):
        """Runs the command as the workflow does; returns the test names it says to skip."""
        out = Path(self.tmp.name) / 'skips.txt'
        self.assertEqual(ov.main(['--base', str(self.base), '--candidate', str(self.cand), '--author', author,
                                  '--skips-out', str(out)]), 0)
        return out.read_text().split()

    def update(self):
        """A pull request that changes a test with its code, removes one, and brings its own lists."""
        self.write(self.base, ov.CODEOWNERS, '# @not-an-owner\n* @Maintainer-A @maintainer-b\n')
        self.write(self.base, ov.SKIP_LIST, '# slow\nold_slow_test\n')
        self.write(self.base, ov.ABSENT_LIST, 'testdata/old.bin\n')
        self.write(self.cand, ov.CODEOWNERS, '* @outsider\n')
        self.write(self.cand, ov.SKIP_LIST, 'new_slow_test\n')
        self.write(self.cand, ov.ABSENT_LIST, 'testdata/new.bin\n')
        self.write(self.cand, 'crates/a/tests/a.rs', '#[test] fn a() { new_name(); }\n')
        (self.cand / 'tools/test_x.py').unlink()

    def test_a_maintainers_pull_request_keeps_its_own_tests_and_lists(self):
        self.update()
        self.assertEqual(ov.differing(self.base, self.cand), [('crates/a/tests/a.rs', 'changed'),
                                                              ('tools/test_x.py', 'removed')])
        for author in ('maintainer-a', 'Maintainer-B'):
            self.assertEqual(self.run_cli(author), ['new_slow_test'])
        self.assertIn('new_name', (self.cand / 'crates/a/tests/a.rs').read_text())
        self.assertFalse((self.cand / 'tools/test_x.py').exists())
        self.assertTrue((self.cand / 'testdata/new.bin').is_file())
        self.assertFalse((self.cand / 'testdata/old.bin').exists())

    def test_anyone_else_gets_the_tests_and_lists_of_the_base(self):
        # `outsider` is an owner only in the pull request's own CODEOWNERS, `not-an-owner` only in a comment.
        for author in ('outsider', 'not-an-owner', 'maintainer', ''):
            self.update()
            self.assertEqual(self.run_cli(author), ['old_slow_test'], author)
            self.assertNotIn('new_name', (self.cand / 'crates/a/tests/a.rs').read_text(), author)
            self.assertTrue((self.cand / 'tools/test_x.py').is_file(), author)
            self.assertTrue((self.cand / 'testdata/old.bin').is_file(), author)
            self.assertFalse((self.cand / 'testdata/new.bin').exists(), author)

    def test_without_codeowners_nobody_is_a_maintainer(self):
        self.write(self.cand, 'crates/a/tests/a.rs', '#[test] fn a() {}\n')
        self.assertEqual(self.run_cli('maintainer-a'), [])
        self.assertIn('assert!(true)', (self.cand / 'crates/a/tests/a.rs').read_text())

    def test_a_skip_line_that_is_no_test_name_is_refused(self):
        for bad in ('--ignored', 'a b', 'x;y', '$(id)'):
            self.write(self.base, ov.SKIP_LIST, bad + '\n')
            with self.assertRaises(ov.Refused, msg=bad):
                ov.skip_names(self.base)

    def test_cli_refuses_missing_folders(self):
        self.assertEqual(ov.main(['--base', str(self.base / 'nope'), '--candidate', str(self.cand)]), 2)


class SkipListTests(unittest.TestCase):
    """tools/community_cpu_skips.txt names real tests, each exactly once, and no name skips another test by accident."""

    def test_each_skip_names_exactly_one_test_function(self):
        root = Path(__file__).resolve().parents[1]
        lines = (root / 'tools/community_cpu_skips.txt').read_text().splitlines()
        names = [line.strip() for line in lines if line.strip() and not line.strip().startswith('#')]
        self.assertTrue(names)
        self.assertEqual(len(names), len(set(names)))
        functions = []
        for path in sorted((root / 'crates').rglob('*.rs')):
            functions += re.findall(r'\bfn\s+([A-Za-z_][A-Za-z0-9_]*)\s*[<(]', path.read_text(encoding='utf-8', errors='replace'))
        for name in names:
            self.assertRegex(name, r'^[a-z_][a-z0-9_]*$')
            # libtest --skip matches by substring: the name must appear in exactly one function name, its own.
            self.assertEqual([f for f in functions if name in f], [name], name)


class AbsentListTests(unittest.TestCase):
    """tools/community_cpu_absent_fixtures.txt lists only files the tree lacks that crates/ include at compile time."""

    def test_each_absent_fixture_is_missing_and_included_by_the_source(self):
        root = Path(__file__).resolve().parents[1]
        names = ov.absent_fixtures(root)
        self.assertTrue(names)
        self.assertEqual(len(names), len(set(names)))
        included = set()
        for path in sorted((root / 'crates').rglob('*.rs')):
            text = path.read_text(encoding='utf-8', errors='replace')
            for ref in re.findall(r'include_(?:bytes|str)!\s*\(\s*"([^"]+)"', text):
                included.add(os.path.relpath(os.path.normpath(path.parent / ref), root).replace(os.sep, '/'))
        for name in names:
            self.assertFalse((root / name).exists(), f'{name} is in the tree: drop it from the list')
            self.assertIn(name, included, name)


if __name__ == '__main__':
    unittest.main()
