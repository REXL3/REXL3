"""The verifier's explicit skip rule for the top-level experimental/ folder, and proof that sealed-tree violations are
still caught beside it. Synthetic fixtures only (the same ones as tools/test_verify_runtime_tree.py)."""
import contextlib
import io
import os
import shutil
import unittest
from pathlib import Path

from tools import verify_runtime_tree as v
from tools.test_release_evidence import write
from tools import test_verify_runtime_tree as fixtures

FAMILY, MODEL = fixtures.FAMILY, fixtures.MODEL


class ExperimentalSkipTest(unittest.TestCase):
    # Borrow the sealed-tree fixture and the diff-scoped runner without re-running VerifyTest's own tests.
    setUp = fixtures.VerifyTest.setUp
    diff_fixture = fixtures.VerifyTest.diff_fixture
    run_diff = fixtures.VerifyTest.run_diff

    def add_experimental(self, root):
        """A recipe shaped like a sealed tree, with an approval that no registry anchors: anything the verifier read
        here would fail."""
        recipe = root / 'experimental' / 'newfam' / 'newfam-7b'
        write(recipe, 'MODEL.json', b'{"not": "a sealed model"}')
        write(recipe, 'LATEST', b'v1\n')
        write(recipe / 'v1', 'approval.json', b'{"schema": "forged"}')
        write(recipe / 'v1', 'launch.sh', b'#!/bin/sh\necho experimental\n')
        return recipe

    def quiet(self, *args, **kwargs):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = self.run_diff(*args, **kwargs)
        return code, out.getvalue(), err.getvalue()

    def test_experimental_recipes_are_skipped(self):
        candidate, base = self.diff_fixture('skip')
        self.add_experimental(candidate)
        code, out, _ = self.quiet(candidate, base)
        self.assertEqual(code, 0, out)
        self.assertIn('experimental/: unsealed recipes, skipped by rule', out)
        self.assertTrue(out.rstrip().endswith('1 tree(s), 0 problem(s); 1 unchanged/skipped'), out)
        self.assertEqual([t[:2] for t in v.discover(candidate)], [(FAMILY, MODEL)])

    def test_sealed_tree_violations_are_still_caught_beside_it(self):
        mutations = {
            'edited-sealed-file': lambda c: write(c / f'runtimes/{FAMILY}/{MODEL}/v1', 'launch.sh', b'#!/bin/sh\nexit 0\n'),
            'extra-sealed-file': lambda c: write(c / f'runtimes/{FAMILY}/{MODEL}/v1', 'extra.txt', b'x'),
            'alter-LATEST': lambda c: write(c / f'runtimes/{FAMILY}/{MODEL}', 'LATEST', b'v999\n'),
            'sealed-file-linked-into-experimental': self.link_sealed_file,
        }
        for name, mutate in mutations.items():
            with self.subTest(mutation=name):
                candidate, base = self.diff_fixture(name)
                self.add_experimental(candidate)
                mutate(candidate)
                code, out, err = self.quiet(candidate, base)
                self.assertNotEqual(code, 0, out + err)

    def link_sealed_file(self, candidate):
        target = candidate / f'runtimes/{FAMILY}/{MODEL}/v1/launch.sh'
        copy = candidate / 'experimental/newfam/newfam-7b/v1/launch-copy.sh'
        shutil.copy2(target, copy)
        target.unlink()
        os.symlink(copy, target)

    def test_a_family_named_experimental_under_runtimes_is_refused(self):
        candidate, base = self.diff_fixture('reserved')
        shutil.copytree(candidate / f'runtimes/{FAMILY}', candidate / 'runtimes/experimental')
        code, _, err = self.quiet(candidate, base)
        self.assertEqual(code, 2)
        self.assertIn('runtimes/experimental is reserved', err)

    def test_experimental_as_a_link_is_refused(self):
        candidate, base = self.diff_fixture('linked')
        os.symlink(candidate / 'runtimes', candidate / 'experimental')
        code, _, err = self.quiet(candidate, base)
        self.assertEqual(code, 2)
        self.assertIn('symlink refused', err)

    def test_experimental_as_a_file_is_refused(self):
        candidate, base = self.diff_fixture('file')
        write(candidate, 'experimental', b'not a folder')
        self.assertEqual(self.quiet(candidate, base)[0], 2)

    def test_no_experimental_folder_changes_nothing(self):
        candidate, base = self.diff_fixture('absent')
        code, out, _ = self.quiet(candidate, base)
        self.assertEqual(code, 0)
        self.assertNotIn('experimental/', out)
        self.assertFalse(v.experimental_skipped(candidate))


if __name__ == '__main__':
    unittest.main()
