"""Workflow contract tests (section 5): thin YAML, base-checkout execution, every check reports on every PR.

Structural regex tests only; YAML is kept thin so behavior stays in the tested stdlib Python.
"""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / '.github/workflows'


def text(name):
    return (WORKFLOWS / name).read_text()


class WorkflowStructureTest(unittest.TestCase):
    def test_workflows_exist(self):
        for name in ('verify.yml', 'pr-rules.yml', 'model-completeness.yml', 'local-validation.yml', 'governance-audit.yml',
                     'attest-release.yml', 'pack-revisions.yml'):
            self.assertTrue((WORKFLOWS / name).is_file(), name)

    def test_no_workflow_level_filters(self):
        # Required checks must report on every PR to main: no paths/branch filters on triggers or jobs.
        for name in ('verify.yml', 'pr-rules.yml', 'model-completeness.yml', 'local-validation.yml'):
            body = text(name)
            self.assertNotRegex(body, r'(?m)^\s+paths:', name)
            self.assertNotRegex(body, r'(?m)^\s+paths-ignore:', name)
            self.assertRegex(body, r'(?m)^\s+branches:\s*\[main\]$', name)
            self.assertNotIn('if:', body, name)

    def test_every_action_pinned_by_full_commit_sha(self):
        for path in WORKFLOWS.glob('*.y*ml'):
            uses = re.findall(r'(?m)^\s*-?\s*uses:\s*(\S+)', path.read_text())
            self.assertTrue(uses, path.name)
            for ref in uses:
                self.assertRegex(ref, r'^[\w.-]+/[\w.-]+@[0-9a-f]{40}$', path.name + ': ' + ref)

    def test_checkouts_persist_credentials_false(self):
        for path in WORKFLOWS.glob('*.y*ml'):
            body = path.read_text()
            self.assertEqual(body.count('persist-credentials: false'), body.count('actions/checkout@'), path.name)

    def test_fork_checkout_opt_in_only_on_the_data_only_candidate_step(self):
        # actions/checkout refuses a fork head under pull_request_target unless allow-unsafe-pr-checkout is set. It is
        # set only on the candidate step of the two jobs that read the candidate as data, never anywhere else.
        for path in WORKFLOWS.glob('*.y*ml'):
            body = path.read_text()
            steps = re.split(r'(?m)^      - name: ', body)[1:]
            holders = [step.splitlines()[0] for step in steps if 'allow-unsafe-pr-checkout' in step]
            if path.name in ('verify.yml', 'model-completeness.yml'):
                self.assertEqual(holders, ['Check out the candidate (data only)'], path.name)
                step = next(step for step in steps if step.startswith('Check out the candidate'))
                self.assertIn('allow-unsafe-pr-checkout: true', step)
                self.assertIn('path: candidate', step)
                self.assertIn('persist-credentials: false', step)
            else:
                self.assertEqual(holders, [], path.name)

    def test_status_capture_survives_the_errexit_step_shell(self):
        # The default step shell is bash -e: a bare `status=$?` after a failing command is never reached.
        for path in WORKFLOWS.glob('*.y*ml'):
            for line in path.read_text().splitlines():
                self.assertNotRegex(line.strip(), r'^status=\$\?$', path.name)
        self.assertIn('community_intake.py --labels-out "$labels" || status=$?', text('community-intake.yml'))
        self.assertIn('--head-ref="$REXL3_HEAD_REF" || status=$?', text('verify.yml'))

    def test_candidate_code_is_never_executed(self):
        for name in ('verify.yml', 'pr-rules.yml', 'model-completeness.yml', 'local-validation.yml'):
            body = text(name)
            for line in body.splitlines():
                stripped = line.strip()
                if re.match(r'(python3?|bash|sh|\./|source|\.\s)', stripped) or ' python' in stripped:
                    self.assertNotRegex(stripped, r'candidate/(tools|\.github|scripts)', name + ': ' + stripped)
            self.assertNotRegex(body, r'(?m)^\s*(cd|working-directory:)\s+\.?/?candidate', name)

    def test_base_tools_only(self):
        for name in ('verify.yml', 'pr-rules.yml', 'model-completeness.yml', 'local-validation.yml', 'governance-audit.yml',
                     'attest-release.yml', 'pack-revisions.yml'):
            body = text(name)
            for call in re.findall(r'python3 -B -E -s ([\w./-]+)', body):
                self.assertTrue(call.startswith(('base/', 'repo/')), name + ': ' + call)

    def test_local_validation_triggers_and_status(self):
        body = text('local-validation.yml')
        self.assertRegex(body, r'(?m)^\s+pull_request_target:')
        self.assertRegex(body, r'(?m)^\s+pull_request_review:')
        self.assertRegex(body, r'(?m)^\s+statuses: write$')
        self.assertRegex(body, r'(?m)^\s+types: \[submitted, dismissed\]$')
        self.assertRegex(body, r'(?m)^\s+types: \[opened, synchronize, reopened\]$')
        self.assertIn('base/tools/check_local_validation.py', body)
        self.assertNotIn('pull_request:', body)
        self.assertIn("REXL3_READ_ONLY: ${{ github.event_name == 'pull_request_review' && "
                      'github.event.pull_request.head.repo.full_name != github.repository }}', body)

    def test_governance_audit_is_daily_read_only(self):
        body = text('governance-audit.yml')
        self.assertRegex(body, r'(?m)^\s+schedule:')
        self.assertRegex(body, r'(?m)^\s+- cron:')
        self.assertRegex(body, r'(?m)^\s+workflow_dispatch:')
        self.assertRegex(body, r'(?m)^permissions:\s*\n\s+contents: read')
        self.assertNotIn('statuses: write', body)
        self.assertNotIn('pull_request_target', body)

    def test_pack_revisions_is_daily_read_only_anonymous_on_main(self):
        body = text('pack-revisions.yml')
        self.assertRegex(body, r'(?m)^\s+schedule:')
        self.assertRegex(body, r'(?m)^\s+- cron:')
        self.assertRegex(body, r'(?m)^\s+workflow_dispatch:')
        # contents: read is the only permission (no other key under permissions:)
        self.assertRegex(body, r'(?m)^permissions:\n  contents: read\n(?! )')
        self.assertRegex(body, r'(?m)^\s+ref: main$')
        self.assertIn('repo/tools/ci_pack_revisions.py', body)
        self.assertIn('--successors repo/.github/pack-revision-successors.json', body)
        for unwanted in ('pull_request', 'push:', ': write', 'secrets.', 'github.token', 'HF_TOKEN'):
            self.assertNotIn(unwanted, body)

    def test_verify_is_unpinned_diff_scoped_and_full_on_push(self):
        body = text('verify.yml')
        self.assertNotIn('TRUSTED_APPROVALS_SHA256', body)
        self.assertEqual(body.count('--base base'), 2)
        self.assertEqual(body.count('FULL=(--full)'), 2)
        completeness = text('model-completeness.yml')
        self.assertNotIn('TRUSTED_APPROVALS_SHA256', completeness)
        self.assertIn('--base base', completeness)

    def test_model_completeness_downloads_then_runs_base_checker(self):
        body = text('model-completeness.yml')
        self.assertIn('base/tools/fetch_dev_assets.py', body)
        self.assertIn('base/tools/check_model_branch.py', body)
        self.assertIn('--base-tree-dir base', body)
        self.assertIn('--assets-dir "$ASSETS_DIR"', body)
        self.assertNotIn('--local', body)

    def test_pr_rules_reads_title_and_branch_from_env(self):
        body = text('pr-rules.yml')
        self.assertIn('REXL3_TITLE:', body)
        self.assertIn('REXL3_HEAD_REF:', body)
        self.assertIn('base/tools/check_pr_rules.py', body)
        self.assertNotIn('pull-requests: write', body)

    def test_model_completeness_passes_untrusted_values_via_env(self):
        body = text('model-completeness.yml')
        for var in ('REXL3_BASE_SHA', 'REXL3_HEAD_SHA', 'REXL3_HEAD_REF'):
            self.assertIn(var + ':', body)
        self.assertIn('--branch "$REXL3_HEAD_REF"', body)
        self.assertIn('--base "$REXL3_BASE_SHA"', body)
        self.assertIn('--head "$REXL3_HEAD_SHA"', body)

    def test_no_run_step_interpolates_pr_event_fields_inline(self):
        # Untrusted PR values (title, head ref, head sha) must arrive via env, never inline in a
        # shell script: ${{ ... }} inside run: is expanded before the shell sees it and a crafted
        # branch name (spaces, ;, $, backticks are all legal in git refs) becomes command injection.
        # env: assignments in the same step are the sanctioned channel, so only the run body is
        # examined here.
        for name in ('verify.yml', 'pr-rules.yml', 'model-completeness.yml', 'local-validation.yml'):
            lines = text(name).splitlines()
            i = 0
            while i < len(lines):
                match = re.match(r'^(\s+)run: \|', lines[i])
                if match is None:
                    i += 1
                    continue
                indent = len(match.group(1))
                body = []
                j = i + 1
                while j < len(lines):
                    line = lines[j]
                    if line.strip() and len(line) - len(line.lstrip()) <= indent:
                        break
                    body.append(line)
                    j += 1
                self.assertNotIn('${{ github.event.pull_request', '\n'.join(body),
                                 name + ' run body interpolates PR event fields inline')
                i = j

    def test_attest_release_runs_from_main_with_split_permissions(self):
        body = text('attest-release.yml')
        # Manual dispatch from main only: one signer identity (refs/heads/main), no pull-request or tag trigger.
        on = body.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
        self.assertRegex(on, r'^  workflow_dispatch:\n')
        self.assertNotRegex(on, r'(?m)^  (pull_request|pull_request_target|pull_request_review|push|release|schedule)')
        self.assertRegex(body, r'(?m)^permissions: \{\}$')
        self.assertEqual(body.count("if: github.ref == 'refs/heads/main'"), 1)
        jobs = body.split('\njobs:\n', 1)[1]
        subjects, attest = jobs.split('\n  attest:\n', 1)
        self.assertIn("if: github.ref == 'refs/heads/main'", subjects)
        self.assertIn('needs: subjects', attest)
        # The read job: read-only token, base tool, release tag checked out as data.
        self.assertRegex(subjects, r'permissions:\n\s+contents: read\n\s+outputs:')
        self.assertNotIn('id-token', subjects)
        self.assertNotIn('attestations', subjects)
        self.assertIn('python3 -B -E -s base/tools/attest_release.py', subjects)
        self.assertIn('--repo-root release', subjects)
        self.assertIn('--main-commit "$GITHUB_SHA"', subjects)
        self.assertNotRegex(subjects, r'(python3?|bash|sh|source)\s+\.?/?release/')
        self.assertNotRegex(subjects, r'(?m)^\s*(cd|working-directory:)\s+\.?/?release')
        # The signing job: exactly the two write permissions, no checkout, no repository code.
        perms = attest.split('permissions:\n', 1)[1].split('\n    steps:', 1)[0]
        self.assertEqual(sorted(line.strip() for line in perms.splitlines()), ['attestations: write', 'id-token: write'])
        self.assertNotIn('actions/checkout', attest)
        self.assertNotIn('python', attest)
        self.assertRegex(attest, r'uses: actions/attest-build-provenance@[0-9a-f]{40} ')
        self.assertIn('subject-checksums:', attest)
        self.assertIn("grep -Evq '^[0-9a-f]{64}  [A-Za-z0-9][A-Za-z0-9._+-]*$'", attest)
        # The dispatch input reaches a shell only through env.
        for line in body.splitlines():
            if 'inputs.tag' in line:
                self.assertRegex(line.strip(), r'^(TAG: |ref: refs/tags/|group: attest-release-)', line)

    def test_update_check_reads_the_pull_request_as_git_objects_only(self):
        body = text('update-check.yml')
        on = body.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
        self.assertRegex(on, r'^  pull_request_target:\n    branches: \[main\]\n')
        self.assertNotRegex(on, r'(?m)^  (pull_request|push|pull_request_review|issue_comment|workflow_run):|paths')
        self.assertRegex(body, r'(?m)^permissions:\n  contents: read\n')
        self.assertNotRegex(body, r': write|secrets\.|(?m:^ +if: )')
        # One checkout, of the protected base; the pull request is fetched into it and never checked out.
        self.assertEqual(body.count('actions/checkout@'), 1)
        self.assertIn('ref: ${{ github.sha }}', body)
        self.assertNotRegex(body, r'git [^\n]*\b(checkout|switch|reset|restore|worktree|merge|pull)\b ')
        self.assertEqual(re.findall(r'python3 .*', body), [
            'python3 -B -E -s base/tools/check_update.py --repo base --base "$main" --head "$merge" "${release[@]}"'])
        # The merge must be of this head: GitHub's merge ref lags a push by a few seconds.
        self.assertIn('"$(git -C base rev-parse \'FETCH_HEAD^2\')" = "$REXL3_HEAD_SHA"', body)
        for line in body.splitlines():
            if '${{ github.event.pull_request' in line:
                self.assertRegex(line.strip(), r'^(REXL3_PR_NUMBER: |REXL3_HEAD_SHA: |REXL3_HEAD_REF: |group: )', line)
        # The branch name is the author's text: only compared, never expanded into a command.
        self.assertEqual(re.findall(r'.*\$\{?REXL3_HEAD_REF.*', body), [
            '          if [[ "$REXL3_HEAD_REF" == release/* ]]; then release=(--release); fi'])

    def test_community_intake_reads_the_head_as_data_only(self):
        body = text('community-intake.yml')
        on = body.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
        self.assertRegex(on, r'^  pull_request_target:\n')
        self.assertIn('types: [opened, synchronize, reopened, edited]', on)
        self.assertNotRegex(on, r'(?m)^  (pull_request|push|pull_request_review|issue_comment|workflow_run):')
        self.assertRegex(body, r'(?m)^permissions:\n  contents: read\n')
        # Checkouts are of the protected base only (the check job and the import-only job); the head is never checked out.
        self.assertEqual(body.count('actions/checkout@'), 2)
        self.assertEqual(body.count('ref: ${{ github.sha }}'), 2)
        self.assertIn('ref: ${{ github.sha }}', body)
        self.assertNotIn('head.sha', body)
        self.assertNotIn('head.ref', body)
        self.assertIn('python3 -B -E -s base/tools/community_intake.py', body)
        check, labels = body.split('\n  labels:\n', 1)
        labels, import_only = labels.split('\n  import-only:\n', 1)
        # The import-only job: its own context, read-only, runs only the base tool in --import-only mode.
        self.assertIn('name: community-import-only\n', import_only)
        self.assertNotIn(': write', import_only)
        self.assertIn('run: python3 -B -E -s base/tools/community_intake.py --import-only', import_only)
        self.assertNotIn('needs:', import_only)
        self.assertNotIn(': write', check.split('\njobs:\n', 1)[1])
        # The label job: one narrow write, no checkout, no repository code, a fixed label allow-list.
        perms = labels.split('permissions:\n', 1)[1].split('\n    steps:', 1)[0]
        self.assertEqual([line.strip() for line in perms.splitlines()], ['pull-requests: write'])
        self.assertNotIn('actions/checkout', labels)
        self.assertNotIn('python', labels)
        self.assertIn('=~ ^(size/(xs|s|m|l|xl)|scope/(engine|docs|tools|experimental|other)|build-inputs-changed)$', labels)
        for line in body.splitlines():
            if '${{ github.event.pull_request' in line:
                self.assertRegex(line.strip(), r'^(REXL3_PR_NUMBER: |group: )', line)

    def test_ruleset_copies_match_section_8(self):
        import json
        main = json.loads((ROOT / '.github/rulesets/main-guard.json').read_text())
        pr = next(rule for rule in main['rules'] if rule['type'] == 'pull_request')['parameters']
        self.assertEqual(pr['required_approving_review_count'], 1)
        self.assertTrue(pr['require_code_owner_review'])
        self.assertTrue(pr['require_last_push_approval'])
        self.assertTrue(pr['dismiss_stale_reviews_on_push'])
        self.assertTrue(pr['required_review_thread_resolution'])
        self.assertEqual(pr['allowed_merge_methods'], ['squash', 'rebase'])
        checks = next(rule for rule in main['rules'] if rule['type'] == 'required_status_checks')['parameters']['required_status_checks']
        self.assertEqual([c['context'] for c in checks], ['verify', 'pr-rules', 'model-completeness', 'local-validation',
                                                         'community-import-only', 'license/cla'])
        self.assertEqual(main['bypass_actors'], [])
        tags = json.loads((ROOT / '.github/rulesets/protected-tags.json').read_text())
        self.assertEqual(tags['conditions']['ref_name']['include'], ['~ALL'])
        self.assertEqual({r['type'] for r in tags['rules']}, {'creation', 'update', 'deletion'})
        self.assertEqual(tags['bypass_actors'], [])
        model = json.loads((ROOT / '.github/rulesets/model-branches.json').read_text())
        self.assertEqual(model['conditions']['ref_name']['include'], ['refs/heads/model/*'])
        self.assertEqual({r['type'] for r in model['rules']}, {'deletion', 'non_fast_forward'})
        self.assertEqual(model['bypass_actors'], [])


    def test_community_cpu_runs_head_code_without_secrets_and_with_the_base_harness(self):
        body = text('community-cpu.yml')
        on = body.split('\non:\n', 1)[1].split('\npermissions:', 1)[0]
        # pull_request, never pull_request_target: head code must not run with a write token or secrets.
        self.assertRegex(on, r'^  pull_request:\n')
        self.assertNotIn('pull_request_target', body)
        self.assertIn('types: [opened, synchronize, reopened]', on)
        self.assertRegex(body, r'(?m)^permissions:\n  contents: read\n(?! )')
        self.assertNotRegex(body, r'(?m)^\s+permissions:')
        for unwanted in ('secrets.', 'github.token', ': write', 'actions/cache', 'id-token'):
            self.assertNotIn(unwanted, body)
        self.assertIn('ref: ${{ github.sha }}\n          path: candidate', body)
        self.assertIn('ref: ${{ steps.parent.outputs.sha }}\n          path: base', body)
        steps = body.split('\n    steps:\n', 1)[1]
        self.assertLess(steps.index('path: candidate'), steps.index('id: parent'))
        self.assertLess(steps.index('id: parent'), steps.index('path: base'))
        overlay = steps.index('python3 -B -E -s base/tools/community_cpu_overlay.py --base base --candidate candidate')
        self.assertLess(overlay, steps.index('cargo '))
        self.assertLess(overlay, steps.index('rustup '))
        for name in ('cargo fmt --all --check', 'cargo clippy --locked --workspace --all-targets -- --cap-lints warn',
                     'cargo test --locked --workspace --no-fail-fast'):
            self.assertIn(name, steps)
        # Lint and tests report even after an earlier failure, but only with the base harness and toolchain in place.
        self.assertEqual(steps.count("if: ${{ !cancelled() && steps.overlay.outcome == 'success' && steps.toolchain.outcome == 'success' }}"), 2)
        # Wall-clock-bound and absent-fixture tests are skipped from the list the base's overlay tool wrote: the base's own,
        # or a maintainer's (tools/test_community_cpu_overlay.py). The author comes from the event, through the environment.
        self.assertIn('--author "$PR_AUTHOR" --skips-out skips.txt', steps)
        self.assertIn('done < ../skips.txt', steps)
        self.assertIn('cargo test --locked --workspace --no-fail-fast -- "${skips[@]}"', steps)
        self.assertNotIn('candidate/tools/community_cpu_skips', body)
        # Only base tools run as Python; the candidate is only built and tested by cargo.
        for call in re.findall(r'python3[^\n]*', body):
            self.assertIn('base/tools/', call)
        for line in body.splitlines():
            if '${{ github.event.pull_request' in line:
                self.assertRegex(line.strip(), r'^(REXL3_COMMIT: |group: |PR_AUTHOR: \$\{\{ github\.event\.pull_request\.user\.login \}\}$)', line)

if __name__ == '__main__':
    unittest.main()
