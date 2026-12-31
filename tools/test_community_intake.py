"""Tests of tools/community_intake.py: the pure evaluate() on synthetic pull requests. No network."""
import unittest
from unittest import mock

try:
    from . import community_intake as ci
except ImportError:
    import community_intake as ci

HEAD = 'a' * 40
BODY = """## Purpose

Fixed a thing.

## What and why

Because.

## Contributor attestations

- [x] No ported code: nothing in this PR is copied

## How it was checked

ran it
"""
MAINTAINERS = {'am423', 'vcruz305'}


def pr(**overrides):
    value = {'title': 'FIX: Fixed the rope offset', 'head_ref': 'engine/rope-offset', 'head_sha': HEAD,
             'author': 'outside-dev', 'body': BODY}
    value.update(overrides)
    return value


def file(name, status='added', additions=3, deletions=0, patch='+fn a() {}\n', previous=None):
    item = {'filename': name, 'status': status, 'additions': additions, 'deletions': deletions, 'patch': patch}
    if previous:
        item['previous_filename'] = previous
    return item


def run(p=None, files=None):
    results, labels = ci.evaluate(p or pr(), files if files is not None else [file('crates/model/src/x.rs')],
                                  MAINTAINERS)
    by_name = {}
    for status, layer, name, reason in results:
        by_name.setdefault(name, []).append((status, reason))
    return by_name, labels


def status(by_name, name):
    return by_name[name][0][0]


def approval(login='am423', commit=HEAD, state='APPROVED'):
    return {'user': {'login': login}, 'state': state, 'commit_id': commit}


class TestedUpdateTests(unittest.TestCase):
    FILES = [file('crates/model/src/x.rs'), file(ci.RECORD)]

    def both(self, **overrides):
        p = pr(updates_on=True, **overrides)
        by_name, _ = run(p, self.FILES)
        return ci.import_only(p, self.FILES, MAINTAINERS)[0], status(by_name, 'closed-paths'), status(by_name, 'split')

    def test_a_record_with_a_maintainers_approval_of_this_head_passes(self):
        self.assertEqual(self.both(reviews=[approval()]), ('PASS', 'PASS', 'PASS'))
        self.assertEqual(self.both(reviews=[approval('VCruz305'), approval(state='COMMENTED')]), ('PASS',) * 3)

    def test_a_forged_record_fails(self):
        refused = ('FAIL', 'FAIL', 'FAIL')
        self.assertEqual(self.both(), refused)
        self.assertEqual(self.both(reviews=[approval('outside-dev'), approval('someone')]), refused)
        self.assertEqual(self.both(reviews=[approval(commit='b' * 40)]), refused, 'an approval of an earlier head')
        self.assertEqual(self.both(reviews=[approval(), approval(state='DISMISSED')]), refused)
        self.assertEqual(self.both(reviews=[approval(), approval('vcruz305', state='CHANGES_REQUESTED')]), refused)

    def test_an_approval_without_a_record_is_still_import_only(self):
        p = pr(updates_on=True, reviews=[approval()])
        self.assertEqual(ci.import_only(p, [file('crates/model/src/x.rs')], MAINTAINERS)[0], 'FAIL')

    def test_nothing_changes_before_the_first_record_is_on_main(self):
        p = pr(updates_on=False, reviews=[approval()])
        self.assertEqual(ci.import_only(p, self.FILES, MAINTAINERS)[0], 'FAIL')
        self.assertEqual(status(run(p, self.FILES)[0], 'closed-paths'), 'FAIL')

    def test_a_vouched_record_opens_no_other_closed_path(self):
        p = pr(updates_on=True, reviews=[approval()])
        for name in ('.github/workflows/x.yml', 'updates/other.json', 'SOURCE_IDENTITY.json'):
            self.assertEqual(status(run(p, self.FILES + [file(name)])[0], 'closed-paths'), 'FAIL', name)

    def test_fetch_reads_reviews_only_for_a_record(self):
        meta = {'title': 't', 'head': {'ref': 'engine/x', 'sha': HEAD}, 'user': {'login': 'outside-dev'}}
        for on, files, want in ((True, self.FILES, True), (True, self.FILES[:1], False), (False, self.FILES, False)):
            asked = []

            def fake(path, token):
                asked.append(path)
                return [approval()] if '/reviews' in path else ({'total_count': 1} if '/search/' in path else meta)
            with mock.patch.object(ci, 'api_json', side_effect=fake), \
                    mock.patch.object(ci.rules, 'changed_files', return_value=files), \
                    mock.patch.object(ci.Path, 'is_file', return_value=on):
                got, _ = ci.fetch('o/r', 1, 'tok')
            self.assertEqual((got['updates_on'], any('/reviews' in p for p in asked)), (on, want))


class IntakeTests(unittest.TestCase):
    def test_clean_outside_engine_pr_passes(self):
        by_name, labels = run()
        fails = {k: v for k, v in by_name.items() if any(s == 'FAIL' for s, _ in v)}
        self.assertEqual(fails, {})
        self.assertIn('scope/engine', labels)
        self.assertIn('size/xs', labels)
        self.assertEqual(status(by_name, 'receipt'), 'NOTE')

    def test_maintainer_pr_is_labelled_and_passes(self):
        by_name, labels = run(pr(author='VCruz305', body='', head_ref='whatever', title='bad'))
        self.assertEqual(list(by_name), ['outside'])
        self.assertIn('scope/engine', labels)

    def test_intake_ignores_cla_status(self):
        # The CLA is reported by its own license/cla status context, not by intake: intake never reads commit
        # statuses, so a pull request passes intake whatever the CLA state on its head.
        meta = {'title': 'FIX: Fixed the rope offset', 'head': {'ref': 'engine/rope-offset', 'sha': HEAD},
                'user': {'login': 'outside-dev'}, 'body': BODY, 'changed_files': 1, 'author_association': 'NONE'}

        def api_json(path, token):
            if '/commits/' in path or '/status' in path:
                raise AssertionError('intake read commit statuses: ' + path)
            if path.startswith('/search/issues'):
                return {'total_count': 1}
            return meta

        with mock.patch.object(ci, 'api_json', api_json), \
                mock.patch.object(ci.rules, 'changed_files', lambda *a: [file('crates/model/src/x.rs')]):
            p, files = ci.fetch('o/r', 1, 't')
        by_name, _ = run(p, files)
        self.assertEqual({k: v for k, v in by_name.items() if any(s == 'FAIL' for s, _ in v)}, {})
        self.assertNotIn('cla', by_name)

    def test_title_branch_and_template(self):
        by_name, _ = run(pr(title='fixed stuff.', head_ref='patch-1', body='hello'))
        for name in ('title', 'branch', 'template', 'attestation'):
            self.assertEqual(status(by_name, name), 'FAIL', name)

    def test_large_diff_needs_a_linked_issue(self):
        big = [file(f'crates/a/f{i}.rs', additions=30) for i in range(21)]
        self.assertEqual(status(run(files=big)[0], 'linked-issue'), 'FAIL')
        for line in ('Issue: #12', 'This closes #12.', 'Fixes #12'):
            with self.subTest(line=line):
                self.assertEqual(status(run(pr(body=BODY + '\n' + line + '\n'), big)[0], 'linked-issue'), 'PASS')

    def test_closed_paths_fail(self):
        for path in ('.github/workflows/x.yml', 'runtimes/templates/APPROVED.json', 'runtimes/qwen3.8/qwen3.8-27b/v4/profile.json',
                     'runtimes/qwen3.8/qwen3.8-27b/MODEL.json', 'releases/v0.1.4/manifest.json', 'SOURCE_IDENTITY.json',
                     '.rexl3_commit', 'LICENSE'):
            with self.subTest(path=path):
                self.assertEqual(status(run(files=[file(path)])[0], 'closed-paths'), 'FAIL')

    def test_rename_out_of_a_closed_path_fails(self):
        moved = file('docs/x.yml', status='renamed', previous='.github/workflows/x.yml')
        self.assertEqual(status(run(files=[moved])[0], 'closed-paths'), 'FAIL')

    def test_experimental_and_docs_are_open(self):
        by_name, labels = run(files=[file('experimental/fam/model/profile.json')])
        self.assertEqual(status(by_name, 'closed-paths'), 'PASS')
        self.assertIn('scope/experimental', labels)

    def test_engine_and_other_paths_must_be_split(self):
        self.assertEqual(status(run(files=[file('crates/a.rs'), file('docs/a.md')])[0], 'split'), 'FAIL')
        self.assertEqual(status(run(files=[file('docs/a.md'), file('tools/x.py')])[0], 'split'), 'PASS')

    def test_build_inputs_and_proc_macros_are_flagged_not_failed(self):
        cases = [file('crates/a/build.rs'), file('Cargo.lock', status='modified'),
                 file('crates/new/Cargo.toml', patch='+[lib]\n+proc-macro = true\n'), file('.cargo/config.toml', status='modified')]
        for item in cases:
            with self.subTest(path=item['filename']):
                by_name, labels = run(files=[item])
                self.assertEqual(status(by_name, 'build-inputs'), 'FLAG')
                self.assertIn('build-inputs-changed', labels)
        by_name, labels = run()
        self.assertNotIn('build-inputs', by_name)
        self.assertNotIn('build-inputs-changed', labels)

    def test_editing_existing_tests_or_fixtures_fails_adding_them_passes(self):
        for path in ('crates/model/tests/a.rs', 'testdata/x.json', 'crates/a/fixtures/y.bin', 'tools/test_x.py'):
            for kind in ('modified', 'removed'):
                with self.subTest(path=path, kind=kind):
                    self.assertEqual(status(run(files=[file(path, status=kind)])[0], 'existing-tests'), 'FAIL')
            self.assertEqual(status(run(files=[file(path)])[0], 'existing-tests'), 'PASS')
        moved = file('crates/model/src/a.rs', status='renamed', previous='crates/model/tests/a.rs')
        self.assertEqual(status(run(files=[moved])[0], 'existing-tests'), 'FAIL')

    def test_a_pure_test_pull_request_is_flagged_for_review_not_failed(self):
        edits = [file('crates/model/tests/a.rs', status='modified'), file('testdata/x.json', status='modified'),
                 file('changes/unreleased/t.md')]
        by_name, _ = run(pr(title='TEST: Tightened the rope test'), edits)
        self.assertEqual(status(by_name, 'existing-tests'), 'FLAG')
        # a TEST title with code beside the test edit is not exempt, nor an edit under another title
        self.assertEqual(status(run(pr(title='TEST: Tightened the rope test'),
                                    edits + [file('crates/model/src/a.rs', status='modified')])[0], 'existing-tests'), 'FAIL')
        self.assertEqual(status(run(pr(), edits)[0], 'existing-tests'), 'FAIL')

    def test_truncated_file_list_fails_closed(self):
        by_name, _ = run(pr(changed_files=3001), [file('docs/a.md')])
        self.assertEqual(status(by_name, 'file-list'), 'FAIL')
        self.assertNotIn('file-list', run(pr(changed_files=1), [file('docs/a.md')])[0])

    def test_openmdw_is_accepted_with_a_notice(self):
        notices = file('THIRD_PARTY_NOTICES.md', status='modified')
        for line in ('// SPDX-License-Identifier: OpenMDW-1.1', 'OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)'):
            mdw = file('crates/a/x.rs', patch=f'+{line}\n')
            self.assertEqual(status(run(files=[mdw])[0], 'licence-headers'), 'PASS', line)
            self.assertEqual(status(run(files=[mdw])[0], 'third-party-notices'), 'FAIL', line)
            self.assertEqual(status(run(files=[mdw, notices])[0], 'third-party-notices'), 'PASS', line)
        for other in ('OpenMDW-1.0', 'OpenMDW-1.10', 'CC-BY-NC-4.0'):
            refused = file('crates/a/y.rs', patch=f'+// SPDX-License-Identifier: {other}\n')
            self.assertEqual(status(run(files=[refused, notices])[0], 'licence-headers'), 'FAIL', other)

    def test_foreign_licence_needs_notice_and_gpl_is_refused(self):
        mit = file('crates/a/x.rs', patch='+// SPDX-License-Identifier: MIT\n+fn x() {}\n')
        self.assertEqual(status(run(files=[mit])[0], 'third-party-notices'), 'FAIL')
        self.assertEqual(status(run(files=[mit])[0], 'licence-headers'), 'PASS')
        notices = file('THIRD_PARTY_NOTICES.md', status='modified')
        self.assertEqual(status(run(files=[mit, notices])[0], 'third-party-notices'), 'PASS')
        gpl = file('crates/a/y.rs', patch='+// This program is under the GNU General Public License\n')
        self.assertEqual(status(run(files=[gpl, notices])[0], 'licence-headers'), 'FAIL')
        agpl = file('crates/a/z.rs', patch='+// SPDX-License-Identifier: AGPL-3.0-only\n')
        self.assertEqual(status(run(files=[agpl])[0], 'licence-headers'), 'PASS')
        self.assertEqual(status(run(files=[agpl])[0], 'third-party-notices'), 'PASS')
        vendored = file('third_party/lib/a.c', patch='+int a;\n')
        self.assertEqual(status(run(files=[vendored])[0], 'third-party-notices'), 'FAIL')

    def test_too_large_patch_is_flagged_for_a_maintainer_not_failed(self):
        # The files API omits `patch` for a diff too large to return; additions still count its lines.
        big = file('crates/a/big.rs', additions=2935, patch=None)
        by_name, _ = run(pr(body=BODY + '\nIssue: #1\n'), [big])
        self.assertEqual([s for s, _ in by_name['licence-headers']], ['FLAG'])
        self.assertIn('crates/a/big.rs', by_name['licence-headers'][0][1])
        self.assertFalse(any(s == 'FAIL' for v in by_name.values() for s, _ in v), by_name)
        binary = file('crates/a/blob.bin', additions=0, patch=None)
        self.assertEqual(status(run(files=[binary])[0], 'licence-headers'), 'PASS')

    def test_a_readable_foreign_header_still_fails_beside_a_too_large_file(self):
        big = file('crates/a/big.rs', additions=2935, patch=None)
        gpl = file('crates/a/y.rs', patch='+// SPDX-License-Identifier: GPL-3.0-only\n')
        notices = file('THIRD_PARTY_NOTICES.md', status='modified')
        by_name, _ = run(files=[big, gpl, notices])
        self.assertEqual([s for s, _ in by_name['licence-headers']], ['FAIL', 'FLAG'])
        self.assertIn('crates/a/y.rs', by_name['licence-headers'][0][1])
        self.assertNotIn('crates/a/big.rs', by_name['licence-headers'][0][1])
        missing = file('crates/a/x.rs', patch='+// SPDX-License-Identifier: MIT\n+fn x() {}\n')
        self.assertEqual(status(run(files=[big, missing])[0], 'third-party-notices'), 'FAIL')

    def test_unexpected_patch_or_line_count_fails_closed(self):
        for bad in (file('crates/a/x.rs', patch=['+fn a() {}']), file('crates/a/x.rs', additions='3'),
                    file('crates/a/x.rs', additions=-1)):
            by_name, _ = run(files=[bad])
            self.assertEqual(status(by_name, 'licence-headers'), 'FAIL', bad)
            self.assertIn('unexpected patch or line count', by_name['licence-headers'][0][1])

    def test_attestation_lines(self):
        unticked = BODY.replace('- [x] No ported code', '- [ ] No ported code')
        self.assertEqual(status(run(pr(body=unticked))[0], 'attestation'), 'FAIL')

    def test_no_ai_tool_disclosure_is_needed(self):
        # AI tools may be used without saying so (the CLA covers review); only the ported-code line is read.
        self.assertNotIn('Agent', BODY)
        self.assertEqual(status(run(pr(body=BODY))[0], 'attestation'), 'PASS')
        legacy = BODY.replace('copied\n', 'copied\nAgent-written: maybe\n')
        self.assertEqual(status(run(pr(body=legacy))[0], 'attestation'), 'PASS')

    def receipt(self, **fields):
        values = {'head': HEAD, 'submitter': 'outside-dev', 'runtime': 'r1', 'class': 'sm86-24g-discrete', 'arch': 'sm_86',
                  'choice': 'c1', 'build': 'PASS', 'baseline': 'PASS', 'gate-version': '1.2.3', 'wall-clock': '12m03s',
                  'result-sha256': 'b' * 64}
        values.update(fields)
        lines = ['REXL3-GATE v2'] + [f'{k}: {v}' for k, v in values.items() if v is not None]
        return BODY + '\n```text\n' + '\n'.join(lines) + '\n```\n'

    def test_receipt_stub(self):
        self.assertEqual(status(run(pr(body=self.receipt()))[0], 'receipt'), 'PASS')
        for bad in ({'head': 'c' * 40}, {'submitter': 'someone-else'}, {'arch': 'gb10'}, {'choice': None}):
            with self.subTest(bad=bad):
                self.assertEqual(status(run(pr(body=self.receipt(**bad)))[0], 'receipt'), 'FAIL')
        extra = self.receipt().replace('result-sha256', 'operator: am423\nresult-sha256')
        self.assertEqual(status(run(pr(body=extra))[0], 'receipt'), 'FAIL')

    def test_size_labels(self):
        self.assertEqual(ci.size_label(0), 'size/xs')
        self.assertEqual(ci.size_label(99), 'size/s')
        self.assertEqual(ci.size_label(400), 'size/l')
        self.assertEqual(ci.size_label(5000), 'size/xl')

    def test_codeowners_parsing(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'CODEOWNERS'
            path.write_text('# @not-an-owner in a comment\n* @Am423 @vcruz305\n/docs/ @am423\n')
            self.assertEqual(ci.owners(path), {'am423', 'vcruz305'})


class ImportOnlyTests(unittest.TestCase):
    def test_outside_engine_pr_fails_by_design(self):
        status, reason = ci.import_only(pr(), [file('crates/model/src/x.rs')], MAINTAINERS)
        self.assertEqual(status, 'FAIL')
        self.assertIn('never merged here', reason)
        self.assertIn('crates/model/src/x.rs', reason)

    def test_each_engine_root_and_file_is_caught(self):
        for name in ('testdata/a.json', 'third_party/x/y.h', '.cargo/config.toml', 'Cargo.toml', 'Cargo.lock',
                     'rust-toolchain.toml', 'rustfmt.toml', 'crates/a/Cargo.toml'):
            self.assertEqual(ci.import_only(pr(), [file(name)], MAINTAINERS)[0], 'FAIL', name)

    def test_a_rename_out_of_the_engine_tree_is_caught(self):
        moved = file('docs/x.rs', status='renamed', previous='crates/model/src/x.rs')
        self.assertEqual(ci.import_only(pr(), [moved], MAINTAINERS)[0], 'FAIL')

    def test_outside_docs_and_tools_pass(self):
        files = [file('docs/A.md'), file('tools/x.py'), file('experimental/r/recipe.json')]
        self.assertEqual(ci.import_only(pr(), files, MAINTAINERS), ('PASS', 'no engine source'))

    def test_maintainer_engine_source_update_passes(self):
        status, _ = ci.import_only(pr(author='AM423'), [file('crates/model/src/x.rs'), file('SOURCE_IDENTITY.json')],
                                   MAINTAINERS)
        self.assertEqual(status, 'PASS')

    def test_an_incomplete_file_list_fails(self):
        status, reason = ci.import_only(pr(changed_files=3001), [file('docs/A.md')], MAINTAINERS)
        self.assertEqual(status, 'FAIL')
        self.assertIn('3001', reason)

    def test_many_engine_paths_are_summarised(self):
        files = [file(f'crates/a/src/f{i}.rs') for i in range(14)]
        self.assertIn('and 4 more', ci.import_only(pr(), files, MAINTAINERS)[1])


class ContributorRoleTests(unittest.TestCase):
    """The contributor role (a repository collaborator, GitHub author_association COLLABORATOR) exempts an author from
    the two submission limits only; every other repository rule still applies."""

    BIG = [file(f'docs/G{i}.md', additions=30) for i in range(21)]  # 630 lines in 21 files: needs a linked issue

    def run_as(self, association, p=None, files=None):
        p = dict(p or pr(open_prs=9))
        p['association'] = association
        results, _ = ci.evaluate(p, files if files is not None else self.BIG, MAINTAINERS)
        by_name = {}
        for st, layer, name, reason in results:
            by_name.setdefault(name, []).append((st, reason))
        return by_name

    def test_collaborator_is_exempt_from_both_limits(self):
        for association in ('COLLABORATOR', 'MEMBER', 'OWNER'):
            by_name = self.run_as(association)
            self.assertEqual(status(by_name, 'open-pr-limit'), 'PASS', association)
            self.assertEqual(status(by_name, 'linked-issue'), 'PASS', association)
            self.assertEqual(status(by_name, 'role'), 'NOTE', association)
            self.assertEqual([k for k, v in by_name.items() if any(x == 'FAIL' for x, _ in v)], [], association)

    def test_other_associations_are_held_to_both_limits(self):
        for association in ('NONE', 'CONTRIBUTOR', 'FIRST_TIME_CONTRIBUTOR', 'FIRST_TIMER', 'MANNEQUIN', None, ''):
            by_name = self.run_as(association)
            self.assertEqual(status(by_name, 'open-pr-limit'), 'FAIL', association)
            self.assertEqual(status(by_name, 'linked-issue'), 'FAIL', association)
            self.assertNotIn('role', by_name)

    def test_open_pr_limit_counts_this_one(self):
        small = [file('docs/A.md')]
        self.assertEqual(status(self.run_as('NONE', p=pr(open_prs=5), files=small), 'open-pr-limit'), 'PASS')
        self.assertEqual(status(self.run_as('NONE', p=pr(open_prs=6), files=small), 'open-pr-limit'), 'FAIL')
        self.assertEqual(status(self.run_as('NONE', p=pr(), files=small), 'open-pr-limit'), 'NOTE')

    def test_collaborator_still_fails_every_other_rule(self):
        # Within the repository rules: title, branch, template, maintainer-only paths, the engine/other split and
        # edits to existing tests still apply to a collaborator.
        bad = pr(title='added a thing', head_ref='feature/x', body='no template', open_prs=9)
        files = [file('crates/model/src/x.rs'), file('docs/A.md'), file('.github/workflows/x.yml'),
                 file('crates/model/tests/old.rs', status='modified')]
        by_name = self.run_as('COLLABORATOR', p=bad, files=files)
        for name in ('title', 'branch', 'template', 'closed-paths', 'split', 'existing-tests'):
            self.assertEqual(status(by_name, name), 'FAIL', name)
        self.assertEqual(status(by_name, 'open-pr-limit'), 'PASS')

    def test_collaborator_engine_change_still_fails_import_only(self):
        p = dict(pr(), association='COLLABORATOR')
        self.assertEqual(ci.import_only(p, [file('crates/model/src/x.rs')], MAINTAINERS)[0], 'FAIL')


if __name__ == '__main__':
    unittest.main()
