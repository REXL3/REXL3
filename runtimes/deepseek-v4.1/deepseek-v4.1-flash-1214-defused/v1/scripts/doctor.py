#!/usr/bin/env python3
"""Read-only bundle/dependency/native/GPU checks; DOCTOR_PASS is not READY.

Every check that can run does run, so one pass shows every problem: a table on a
terminal (--summary), and for programs the passing report as JSON on stdout with each
warning and failure on stderr in the order found (--json, the default when stdout is
not a terminal). The exit code is the first failure's, as when the doctor stopped there.

No model load, inference, downloads, installs, sudo, state creation, GPU locking,
port binding or server start. setup/start own missing model bytes, available disk,
site paths/ports and workload ownership, which cannot be proven by static checks.
Native --version is intentionally strict for *all* source-defined fields,
including the runtime CUDA driver/cuBLAS versions: newer is not automatically
qualified. Never edit the lock or change drivers to suppress that failure. The NVIDIA
driver packages are judged by the lock's tested floor: a later build of the same branch
passes with DRIVER_NOT_YET_QUALIFIED and `driver_qualification: newer-than-tested`.
A lock with `host_policy: known-working` extends that rule to the other native packages
and to the host-reported CUDA runtime, driver CUDA version and cuBLAS: at or above the
tested floor passes, and anything not among the qualified versions is reported
(`dependency_qualification: not-yet-qualified`). `host_versions` records what was found.

The architecture registry (`architectures.json`, release inventory) decides what runs
where. The host machine, the card and the compute capability are looked up in it: a
supported one passes, an unverified one passes with `UNVERIFIED_HOST`, `UNVERIFIED_GPU`
and `UNVERIFIED_ARCHITECTURE` lines on stderr and in the report's `unverified` list, and
an unsupported one is refused with the registry's reason. A device of another compute
capability than the bundle's kernels is `GPU_ARCH_MISMATCH`: the binary runs on the
architecture it was built for, never on another one.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import platform
import shutil
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from contract import (ContractError, architecture_status, host_status, load_json, safe_file,
                      validate_architectures)
import install_dependencies as dependencies

DoctorFailure = dependencies.DependencyFailure
# Must match crates/cluster/src/schema.rs and existing node flock tooling.
# An operator's TMPDIR must never create a separate physical-GPU namespace.
GPU_LOCK_PATH = Path('/tmp/rexl3-gpu.lock')


def gpu_idle():
    """Read-only startup probe; an unavailable/failed probe is never idle."""
    try:
        result = dependencies.run(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
            check=False, timeout=30,
        )
        return result.returncode == 0 and not result.stdout.strip()
    except dependencies.DependencyFailure:
        return False


def gpu_busy_reason():
    """Why gpu_idle() is false, for the refusal text: who uses the GPU, or that it could not be asked."""
    try:
        result = dependencies.run(
            ['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
            check=False, timeout=30,
        )
    except dependencies.DependencyFailure:
        return 'nvidia-smi could not be run, so the GPU could not be confirmed idle; check the driver with nvidia-smi'
    if result.returncode != 0:
        return ('nvidia-smi exited with code ' + str(result.returncode) + ', so the GPU could not be confirmed idle; '
                'check the driver with nvidia-smi')
    # Process names come from other programs: printable characters only, bounded.
    rows = [''.join(char if char.isprintable() else ' ' for char in line).strip()[:120]
            for line in result.stdout.splitlines()]
    rows = [row for row in rows if row]
    if not rows:
        return 'the GPU was in use when checked and is idle now; start again'
    return ('the GPU is in use by ' + str(len(rows)) + ' process' + ('es' if len(rows) != 1 else '')
            + ' (pid, name, memory): ' + '; '.join(rows[:4]) + ('; ...' if len(rows) > 4 else '')
            + '. One server runs per machine: stop that workload with its own tool, then start again')


# Read-only functional probes for the adapter's base-tool mappings. scp has no
# portable version switch: its package mate ssh reports the OpenSSH version.
COMMAND_PROBES = {name: (name, '--version') for name in dependencies.COMMAND_PACKAGES}
COMMAND_PROBES.update({'ssh': ('ssh', '-V'), 'scp': ('ssh', '-V'),
                       'unzip': ('unzip', '-v'), 'ip': ('ip', '-Version')})

# ELF64 e_machine of every host machine this adapter knows, by the bundle's platform.machine:
# 0xB7 is AArch64, 0x3E is x86-64. A bundle that names another machine has no ELF identity here.
ELF_MACHINES = {'aarch64': (b'\xb7\0', 'AArch64'), 'x86_64': (b'>\0', 'x86-64')}


def native_identity(root, release, policy=None):
    binary = safe_file(root, 'bin/rexl3-serve')
    dependencies.demand(os.access(binary, os.X_OK), 23,
                        'NATIVE_BINARY_NOT_EXECUTABLE: run chmod 0755 bin/rexl3-serve in the bundle directory')
    with binary.open('rb') as stream:
        header = stream.read(64)
    # The bundle's own machine decides which binary is expected, never this host's.
    machine = release['platform']['machine']
    elf_machine, elf_name = ELF_MACHINES.get(machine, (None, str(machine) + ', which has no ELF identity in this adapter'))
    dependencies.demand(len(header) == 64 and header[:6] == b'\x7fELF\x02\x01'
                        and elf_machine is not None and header[18:20] == elf_machine, 23,
                        'NATIVE_BINARY_ARCH_MISMATCH: expected little-endian ELF64 ' + elf_name)
    output = dependencies.run([str(binary), '--version'], timeout=30).stdout
    version = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        fields = line.split(None, 1)
        dependencies.demand(len(fields) == 2 and fields[0] in dependencies.NATIVE_FIELDS
                            and fields[0] not in version, 23, 'NATIVE_VERSION_OUTPUT_INVALID')
        version[fields[0]] = fields[1]
    dependencies.demand(set(version) == dependencies.NATIVE_FIELDS, 23, 'NATIVE_VERSION_OUTPUT_INCOMPLETE')
    dependencies.demand(version['nvcc'].lower() not in ('none', 'unknown', 'unavailable'),
                        21, 'CPU_STUB_BINARY_REFUSED')
    dependencies.demand('-dirty' not in version['commit'], 23, 'DIRTY_NATIVE_BINARY_REFUSED')
    expected = release['native_version_fields']
    if not dependencies.known_working(policy):
        for name, value in expected.items():
            dependencies.demand(version.get(name) == value, 23,
                                'NATIVE_VERSION_MISMATCH: ' + name + '; exact qualified native versions required')
        return version, []
    try:
        newer = dependencies.native_status(expected, version, True)
    except ValueError as error:
        name = str(error)
        raise DoctorFailure(23, 'NATIVE_VERSION_MISMATCH: ' + name + (
            '; this host reports ' + version[name] + ' and this runtime needs ' + expected[name]
            + ' or a later version of the same major. Run ./launch.sh install-deps to install the qualified CUDA '
            'runtime and cuBLAS, and check that no other CUDA library directory precedes them in the loader cache; '
            'see docs/SETUP.md' if name in dependencies.HOST_NATIVE_FIELDS and name in version else
            '; the fingerprint differs from the sealed one in more than its cuBLAS part. Run the sealed binary '
            'without serving variables in the environment; see docs/SETUP.md' if name == 'system_fingerprint' else
            '; the binary is not the one this release sealed. Download the release again; see docs/SETUP.md')) from None
    dependencies.warn_unqualified_native(expected, version, newer)
    return version, newer


# Human names of the checks, in the order they run. A check whose prerequisite failed is not run.
CHECKS = ('bundle', 'inherited environment', 'platform', 'pending restart', 'system packages', 'driver module',
          'tools', 'libraries', 'python environment', 'engine binary', 'gpu')


class Report:
    """Every check's outcome. `failures` keeps the order the checks ran in, so the first is what a
    stop-at-the-first-failure doctor reported; `stderr` is what the checks wrote, in order."""

    def __init__(self):
        self.rows, self.failures, self.stderr, self.notes = [], [], [], []
        self.unavailable = set()
        self.result = None
        self.runtime_id = None
        self.advise = None  # set on a pass; only the human summary asks for it (it probes the GPU and the disk)

    def run(self, name, function, done, needs=()):
        """Run one check. Returns its value, or None when it failed or a prerequisite did."""
        blocked = [need for need in needs if need in self.unavailable]
        if blocked:
            self.unavailable.add(name)
            self.rows.append((name, 'skip', 'not checked: the ' + blocked[0] + ' check must pass first'))
            return None
        said = io.StringIO()
        try:
            with contextlib.redirect_stderr(said):
                value = function()
        except DoctorFailure as error:
            self._collect(name, said)
            self.fail(name, error)
            return None
        except (KeyError, TypeError, ValueError, OSError):
            self._collect(name, said)
            if not self.failures:
                raise  # as before: a probe that breaks before any refusal is the doctor's own failure
            # After a refusal the later checks are best effort: the first failure stays the verdict.
            self.unavailable.add(name)
            self.rows.append((name, 'skip', 'could not be checked after the failure above'))
            return None
        except BaseException:
            self._collect(name, said)
            raise
        # A check that passed with a warning is shown by its warning; `done` None means the caller writes the row.
        if not self._collect(name, said) and done is not None:
            self.rows.append((name, 'ok', done(value) if callable(done) else done))
        return value

    def _collect(self, name, said):
        lines = [line for line in said.getvalue().splitlines() if line.strip()]
        self.stderr.extend(lines)
        for line in lines:
            self.rows.append((name, 'warn', line))
        return len(lines)

    def fail(self, name, error):
        self.unavailable.add(name)
        self.failures.append(error)
        self.stderr.append(str(error))
        self.rows.append((name, 'FAIL', str(error)))


def examine(root=None):
    """Run every check that can run and return the whole Report; nothing is changed on the host."""
    root = Path(root) if root is not None else ROOT
    report = Report()
    # Nothing can be judged without a valid bundle: a ContractError here propagates as before.
    bundle = report.run('bundle', lambda: dependencies.validated_bundle(root), 'files and locks match the release')
    if bundle is None:
        return report
    profile, models, release, policy, req, pins = bundle
    report.runtime_id = profile.get('runtime_id')
    requirements = release['platform']
    # The registry every bundle ships decides what is supported, unverified or refused. It is
    # release inventory (verified above), like every other byte of the bundle.
    registry = validate_architectures(load_json(safe_file(root, 'architectures.json')))
    unverified = []

    def warn_unverified(line):
        unverified.append(line)
        print(line, file=sys.stderr, flush=True)

    report.run('inherited environment', dependencies.check_inherited_environment, 'no unsafe variables inherited')

    def probe_platform():
        dependencies.check_platform(requirements)
        # The host machine passed check_platform; the registry says whether it is supported, unverified or refused.
        machine = platform.machine()
        status, reason = host_status(registry, machine)
        if status == 'unsupported':
            raise DoctorFailure(21, 'UNSUPPORTED_HOST: ' + machine + ' is an unsupported host machine: '
                                + str(reason) + '; see docs/SETUP.md')
        if status == 'unverified':
            warn_unverified('UNVERIFIED_HOST: ' + machine + ' is an unverified host machine; it runs without a '
                            'qualification receipt')

    report.run('platform', probe_platform, 'Ubuntu 24.04, ' + str(requirements.get('machine')))
    # Nothing below runs a command or reads host state on a platform this bundle was not made for.
    report.run('pending restart', lambda: dependencies.ensure_no_reboot(policy), 'none pending', needs=('platform',))
    installed = report.run('system packages', lambda: dependencies.package_status(policy), None, needs=('platform',))
    if installed is not None:
        report.run('system packages', lambda: dependencies.require_packages(policy, installed),
                   str(len(installed)) + ' locked packages installed at accepted versions')
        report.run('driver module', lambda: dependencies.require_loaded_driver(policy, installed),
                   'the loaded NVIDIA module matches the installed driver', needs=('system packages',))
    else:
        report.unavailable.add('system packages')
        report.run('driver module', lambda: None, '', needs=('system packages',))

    def probe_commands():
        missing = []
        for name in requirements['commands']:
            if name == 'hf':
                continue  # Resolved below, never a globally installed client.
            if shutil.which(name, path=dependencies.SAFE_PATH) is None:
                message = 'DEPENDENCY_MISSING: ' + name + '; run ./launch.sh install-deps; see docs/SETUP.md'
                if name == 'nvidia-smi':
                    # A host without it may carry another vendor's GPU: the registry says why that one cannot run this bundle.
                    message += ''.join('; ' + vendor + ' GPUs are unsupported: ' + row['reason']
                                       for vendor, row in registry['others'].items())
                missing.append(DoctorFailure(20, message))
            elif name in COMMAND_PROBES:
                dependencies.run(list(COMMAND_PROBES[name]), timeout=30)
        return missing

    def probe_libraries():
        missing = []
        for name in requirements['libraries']:
            try:
                ctypes.CDLL(name)
            except OSError:
                missing.append(DoctorFailure(20, 'LIBRARY_MISSING: ' + name
                                             + '; run ./launch.sh install-deps; see docs/SETUP.md'))
        return missing

    for check, probe in (('tools', probe_commands), ('libraries', probe_libraries)):
        missing = report.run(check, probe, None, needs=('platform',))
        if missing is not None:
            for error in missing:
                report.fail(check, error)
            if not missing:
                report.rows.append((check, 'ok', 'all present'))
    report.run('python environment',
               lambda: dependencies.check_python_environment(dependencies.state_root(profile), req, pins),
               'the private environment matches the locked requirements', needs=('platform',))
    # The sealed binary is only executed on a host the earlier checks accepted.
    identity = report.run('engine binary', lambda: native_identity(root, release, policy),
                          lambda value: 'rexl3-serve ' + str((value[0] if isinstance(value, tuple) else {}).get('version', ''))
                          + ' is the sealed build',
                          needs=('inherited environment', 'platform', 'system packages', 'libraries'))
    version, newer_native = identity if isinstance(identity, tuple) else ({}, [])

    def probe_gpu():
        gpu = dependencies.run(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], timeout=30).stdout
        rows = gpu.strip().splitlines()
        dependencies.demand(len(rows) == 1 and rows[0].count(',') == 1, 21,
                            'EXPECTED_ONE_LOCAL_GPU: nvidia-smi listed ' + str(len(rows)) + ' GPUs; this runtime runs on a '
                            'machine with exactly one (an NVIDIA GB10); see docs/SETUP.md')
        name, capability = [part.strip() for part in rows[0].split(',')]
        # The kernels are compiled for one compute capability: another one is not this bundle's binary.
        dependencies.demand(capability == requirements['gpu_compute_capability'], 21,
                            'GPU_ARCH_MISMATCH: this bundle\'s kernels are compiled for compute capability '
                            + str(requirements['gpu_compute_capability']) + ' and this device is ' + capability
                            + '; use the bundle built for it, or build REXL3 for this device (REXL3_CUDA_ARCH)')
        status, reason = architecture_status(registry, capability)
        if status == 'unsupported':
            raise DoctorFailure(21, 'UNSUPPORTED_ARCHITECTURE: compute capability ' + capability
                                + ' is unsupported: ' + str(reason) + '; see docs/SETUP.md')
        # The registry, not the card's name, decides what is supported: another card of the same
        # capability runs, unverified, and every receipt carries that.
        if requirements['gpu_name_contains'] not in name:
            warn_unverified('UNVERIFIED_GPU: ' + name + ' is not the card this release was qualified on ('
                            + str(requirements['gpu_name_contains']) + '); the compute capability matches, the card is unverified')
        if status == 'unverified':
            warn_unverified('UNVERIFIED_ARCHITECTURE: compute capability ' + capability
                            + ' is an unverified architecture; it runs without a qualification receipt')
        return name, capability

    report.run('gpu', probe_gpu, lambda value: value[0] + ', compute capability ' + value[1],
               needs=('platform', 'engine binary'))
    if report.failures:
        return report
    report.run('system packages', lambda: (dependencies.warn_untested_driver(policy, installed),
                                           dependencies.warn_unqualified_packages(policy, installed)), None)
    relaxed = dependencies.known_working(policy)
    unqualified = sorted([dependencies.package_name(entry['package'])
                          for entry in dependencies.unqualified_packages(policy, installed)] + list(newer_native))
    report.result = {
            'status': 'DOCTOR_PASS', 'runtime_id': profile['runtime_id'],
            'architecture': requirements['machine'],
            'unverified': unverified,
            'native_version_policy': 'tested-floor' if relaxed else 'exact',
            'driver_package_policy': 'tested-floor',
            'driver_qualification': dependencies.driver_qualification(policy, installed),
            'host_policy': dependencies.HOST_POLICY if relaxed else 'exact',
            # 'not-yet-qualified' names an accepted native package or CUDA library version the
            # release was not qualified on; release qualification never seals from it.
            'dependency_qualification': 'not-yet-qualified' if unqualified else 'tested',
            # What this check ran on: every locked package as installed, and the versions the
            # binary read from the host's CUDA libraries.
            'host_versions': {'packages': dict(sorted(installed.items())),
                              'native': {name: version[name] for name in dependencies.HOST_NATIVE_FIELDS
                                         if name in version},
                              'not_yet_qualified': unqualified,
                              'reboot_pending': dependencies.reboot_required()},
            'note': 'Read-only static checks passed. No inference performed. setup/start must still verify '
                    'model bytes, disk space, permissions, site ports, locks and owned readiness.'}
    report.advise = lambda: advisories(profile, models)
    return report


def advisories(profile, models):
    """Read-only facts a first start depends on that no static check can pass or fail: never part of the verdict."""
    notes = []
    try:
        total = sum(item['bytes'] for pack in models['packs'].values() for item in pack['files'].values())
        base = Path(os.environ.get('XDG_DATA_HOME', str(Path.home() / '.local/share')))
        state = base / 'rexl3' / profile['runtime_id']
        if (state / 'models.verified.json').is_file():
            notes.append(('model', 'a verified copy is recorded in the managed cache'))
        else:
            probe = state
            while not probe.exists() and probe.parent != probe:
                probe = probe.parent
            free = shutil.disk_usage(probe).free
            notes.append(('model', 'not downloaded here yet: the locked files total ' + format(total / 1024**3, '.2f')
                          + ' GiB and ' + format(free / 1024**3, '.2f') + ' GiB is free under ' + str(probe)
                          + (' (not enough for the managed download, which also keeps a 1 GiB reserve)'
                             if free < total + 1024**3 else '')))
    except (OSError, KeyError, TypeError, ValueError):
        pass
    if not gpu_idle():
        notes.append(('gpu use', gpu_busy_reason()))
    return notes


def inspect(root=None):
    """The passing report, or the first failure raised: what the stop-at-first doctor did."""
    report = examine(root)
    if report.failures:
        for line in report.stderr[:report.stderr.index(str(report.failures[0]))]:
            print(line, file=sys.stderr)
        raise report.failures[0]
    for line in report.stderr:
        print(line, file=sys.stderr)
    return report.result


def summary(report):
    """The human table: one line per check, the verdict, and what to do next."""
    if report.advise is not None:
        report.notes = report.advise()
    width = max(len(name) for name in CHECKS + tuple(name for name, _ in report.notes)) + 2
    lines = ['REXL3 doctor' + (': ' + report.runtime_id if report.runtime_id else '') + ' (read-only; nothing was changed)']
    for name, state, detail in report.rows:
        lines.append('  ' + state.ljust(5) + ' ' + name.ljust(width) + detail)
    for name, detail in report.notes:
        lines.append('  ' + 'note'.ljust(5) + ' ' + name.ljust(width) + detail)
    ran = len({name for name, state, _ in report.rows if state != 'skip'})
    warned = sum(1 for _, state, _ in report.rows if state == 'warn')
    if report.failures:
        lines.append('Result: FAIL. ' + str(len(report.failures)) + ' problem' + ('s' if len(report.failures) != 1 else '')
                     + ' found by ' + str(ran) + ' checks. Fix the FAIL lines from the top, then run ./launch.sh doctor again.')
    else:
        lines.append('Result: DOCTOR_PASS. ' + str(ran) + ' checks passed' + (', ' + str(warned) + ' with a warning' if warned else '')
                     + '. This is a static check: setup and start still verify the model files, disk space, ports and '
                     'readiness. Machine-readable report: ./launch.sh doctor --json')
    return '\n'.join(lines)


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(prog='./launch.sh doctor', description=__doc__)
    form = parser.add_mutually_exclusive_group()
    form.add_argument('--json', action='store_true',
                      help='the machine-readable report on stdout (the default when stdout is not a terminal)')
    form.add_argument('--summary', action='store_true',
                      help='one line per check and a verdict (the default on a terminal)')
    # Called by runtime.main: never accidentally parse the parent's command args.
    options = parser.parse_args([] if argv is None else argv)
    try:
        report = examine(root)
        human = options.summary or (not options.json and sys.stdout.isatty())
        if human:
            print(summary(report))
        else:
            # Unchanged for programs: warnings and every failure on stderr in the order found, the
            # passing report as JSON on stdout.
            for line in report.stderr:
                print(line, file=sys.stderr)
            if not report.failures:
                print(json.dumps(report.result, indent=2))
        return report.failures[0].code if report.failures else 0
    except DoctorFailure as error:
        print(str(error), file=sys.stderr)
        return error.code
    except ContractError as error:
        print(dependencies.report_contract_error(error), file=sys.stderr)
        return 2 if 'PROFILE_NOT_READY' in str(error) else 23
    except (KeyError, TypeError, ValueError, OSError):
        print('DOCTOR_CONTRACT_OR_PROBE_FAILED: see docs/SETUP.md; no changes made', file=sys.stderr)
        return 20
    except KeyboardInterrupt:
        print('DOCTOR_INTERRUPTED: no changes made', file=sys.stderr)
        return 130


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
