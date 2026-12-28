#!/usr/bin/env python3
"""Shared runtime lifecycle; start is FOREGROUND, not a daemon.

Retains MiniCPM with_server.py's owned Popen/finally cleanup design. A lifetime
advisory lock and a process-start identity protect separate status/stop calls.
Ctrl-C/SIGTERM/SIGHUP (a dropped terminal or SSH session) drain only this launch;
stop requests the verified foreground owner to drain. Only when that owner is
gone (it was SIGKILLed or the host rebooted its session) does stop/reset-state
terminate the recorded server, and only a process whose pid AND start identity
still match the record. A pid whose identity differs is never signalled. Linux
uses pidfds when available to pin/recheck identity before any signal.

Cluster operations delegate to shipped rexl3-cluster (which owns node GPU locks).
V1 accepts immutable, already site-resolved local-node JSON configurations. Remote
ranks are refused until the launcher attests their locked payload/sidecars and
scrubs remote credentials: today's check only compares cross-rank metadata. Site
rewrites beyond single-node HTTP placeholders are refused, never silently ignored.
Logs are private, no-follow by default; diagnostics never includes raw logs,
environment, requests/responses, hostnames or filesystem paths.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
from collections import deque
from contextlib import ExitStack
import http.client
import ipaddress
import json
import os
from pathlib import Path
import queue
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from contract import (SLUG, ContractError, argv_wants_draft, canonical_digest, load_json, local_identity_ok, missing_binary_help,
                      render_argv, safe_file, validate_local, validate_site, verify_release)
import remote_identity
from fetch_models import (RuntimeFailure, advisory_lock, atomic_json, clean_environment, demand, lock_held,
                          model_paths, prepare_models, private_open, run_owned, secure_directory, state_root,
                          OWNED_TERM_SECONDS, OWNED_KILL_SECONDS)

ROOT = Path(__file__).resolve().parents[1]
# The engine defaults to an 8 s graceful stop and keeps a watchdog for another
# 3 s.  Give that watchdog time to run before the launcher escalates, plus 1 s
# of scheduling slack.  This remains a finite bound for a genuinely stuck child.
STOP_GRACE_SECONDS = 12
STOP_WAIT_SECONDS = 35
ACTIVE_PHASES = {'preparing', 'starting', 'ready', 'stopping'}
PHASES = ACTIVE_PHASES | {'stopped', 'failed', 'degraded', 'unverified'}


class StopToken(threading.Event):
    """Durable run-specific request: duplicate stop calls send no TERM signals.

    Restoring a supervisor's signal handlers cannot race a second TERM into
    killing it halfway through its terminal state write.
    """
    def __init__(self, path, run_id):
        super().__init__()
        self.path, self.run_id = path, run_id

    def is_set(self):
        if not super().is_set() and (self.path.exists() or self.path.is_symlink()):
            demand(not self.path.is_symlink(), 22, 'UNSAFE_STOP_REQUEST')
            request = load_json(self.path)
            if isinstance(request, dict) and request.get('run_id') == self.run_id:
                self.set()
        return super().is_set()

    def wait(self, timeout=None):
        if self.is_set():
            return True
        super().wait(timeout)
        return self.is_set()


def process_identity(pid):
    """Return a boot/start identity, not a command-line substring or kill(pid, 0)."""
    if type(pid) is not int or pid <= 1:
        return None
    try:
        if sys.platform.startswith('linux'):
            directory = Path('/proc') / str(pid)
            fields = (directory / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z':
                return None
            return {'pid': pid, 'start': Path('/proc/sys/kernel/random/boot_id').read_text().strip() + ':' + fields[19],
                    'group': int(fields[2]), 'uid': directory.stat().st_uid}
        # CPU fixture portability. The release's Linux path above has boot + ticks
        # and pidfd protection; non-Linux does not advertise a GPU release.
        result = subprocess.run(['/bin/ps', '-p', str(pid), '-o', 'uid=', '-o', 'pgid=', '-o', 'stat=', '-o', 'lstart='],
                                capture_output=True, text=True, timeout=2, env=clean_environment())
        fields = result.stdout.split()
        if result.returncode or len(fields) < 8 or fields[2].startswith('Z'):
            return None
        return {'pid': pid, 'uid': int(fields[0]), 'group': int(fields[1]), 'start': ' '.join(fields[3:])}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def same_process(identity):
    return isinstance(identity, dict) and identity.get('uid') == os.getuid() and process_identity(identity.get('pid')) == identity


def signal_identity(identity, sig):
    """Acquire pidfd BEFORE revalidating: PID reuse cannot redirect the signal."""
    demand(isinstance(identity, dict), 22, 'STALE_OR_REUSED_PID_REFUSED')
    pid = identity.get('pid')
    demand(type(pid) is int and pid > 1, 22, 'STALE_OR_REUSED_PID_REFUSED')
    fd = None
    try:
        if hasattr(os, 'pidfd_open') and hasattr(signal, 'pidfd_send_signal'):
            try:
                fd = os.pidfd_open(pid, 0)
            except ProcessLookupError:
                return False
            except OSError as error:
                # Old kernels may lack pidfd despite a new Python. Permissions or
                # resource exhaustion are not grounds for a less safe fallback.
                import errno
                if error.errno not in (errno.ENOSYS, errno.EINVAL):
                    raise RuntimeFailure(22, 'PROCESS_SIGNAL_REFUSED') from error
        demand(same_process(identity), 22, 'STALE_OR_REUSED_PID_REFUSED')
        if fd is not None:
            signal.pidfd_send_signal(fd, sig, None, 0)
        else:
            os.kill(pid, sig)
        return True
    except ProcessLookupError:
        return False
    finally:
        if fd is not None:
            os.close(fd)


def listener_owned(pid, port):
    """Require the listening socket to belong to the launched server, not HTTP 200."""
    try:
        if sys.platform.startswith('linux'):
            inodes = set()
            for name in ('tcp', 'tcp6'):
                source = Path('/proc') / str(pid) / 'net' / name
                if not source.exists():
                    continue
                for line in source.read_text().splitlines()[1:]:
                    fields = line.split()
                    if len(fields) > 9 and fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                        inodes.add(fields[9])
            owned = set()
            for fd in (Path('/proc') / str(pid) / 'fd').iterdir():
                try:
                    target = os.readlink(fd)
                    if target.startswith('socket:['):
                        owned.add(target[8:-1])
                except OSError:
                    continue
            return bool(inodes) and inodes <= owned
        result = subprocess.run(['/usr/sbin/lsof', '-nP', '-iTCP:' + str(port), '-sTCP:LISTEN', '-Fp'],
                                capture_output=True, text=True, timeout=2, env=clean_environment())
        owners = {int(line[1:]) for line in result.stdout.splitlines() if line.startswith('p')}
        return result.returncode == 0 and owners == {pid}
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def check_free_port(host, port):
    try:
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        for family, kind, protocol, _, address in addresses:
            with socket.socket(family, kind, protocol) as sock:
                # REUSEADDR permits a legitimate restart through TIME_WAIT, not a
                # competing listening socket. Never set SO_REUSEPORT.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(address)
    except OSError as error:
        raise RuntimeFailure(22, 'PORT_OCCUPIED_OR_UNAVAILABLE: ' + str(host) + ' port ' + str(port) + ' cannot be bound ('
                             + (error.strerror or 'unavailable') + '). Another server may hold it (two recipes can pin '
                             'the same port): `ss -ltnp` shows the listener; stop it with its own launcher, then start '
                             'again') from error


def flag_value(words, flag):
    values = []
    for index, word in enumerate(words):
        if word == flag:
            demand(index + 1 < len(words), 2, 'MISSING_PROFILE_FLAG_VALUE')
            values.append(words[index + 1])
        elif word.startswith(flag + '='):
            values.append(word.split('=', 1)[1])
    demand(len(values) <= 1, 2, 'DUPLICATE_PROFILE_FLAG')
    return values[0] if values else None


def remote_replace(value, substitutions):
    def replace(match):
        demand(match[0] in substitutions, 2, 'UNRESOLVED_CLUSTER_TOKEN')
        return substitutions[match[0]]
    return re.sub(r'@[A-Z][A-Z0-9_]*@', replace, value)


def api_key_text(path):
    """The API key in `path` (the site's `api_key_file`): a regular file, not a link, that belongs to this account and that
    no other account can read or write, holding one line of 16 to 512 visible ASCII characters. The server applies the
    same rule to its own file. Returns the key; nothing here prints or stores it."""
    path = Path(path)
    try:
        info = path.lstat()
    except OSError:
        raise RuntimeFailure(22, 'API_KEY_FILE_MISSING: ' + str(path) + ' does not exist; create it (see docs/SETUP.md) or '
                             'remove api_key_file from the site file') from None
    demand(stat.S_ISREG(info.st_mode), 22, 'UNSAFE_API_KEY_FILE: ' + str(path) + ' must be a regular file, not a link')
    demand(info.st_uid == os.getuid() and not info.st_mode & 0o077, 22,
           'UNSAFE_API_KEY_FILE: ' + str(path) + ' has mode ' + format(stat.S_IMODE(info.st_mode), '04o')
           + ' or another owner, so other accounts could read the key. Make it yours alone: chmod 600 ' + str(path))
    demand(info.st_size <= 514, 22, 'INVALID_API_KEY_FILE: ' + str(path) + ' is too large to be a key')
    key = path.read_text(encoding='ascii', errors='replace').rstrip('\r\n')
    demand(re.fullmatch(r'[\x21-\x7e]{16,512}', key), 22,
           'INVALID_API_KEY_FILE: ' + str(path) + ' must hold one line of 16 to 512 visible ASCII characters; '
           'see docs/SETUP.md for a command that makes one')
    return key


class Configuration:
    def __init__(self, root, name=None, site=None):
        self.root = Path(root)
        # The site's `api_key_file` on this machine, when the operator configured a key; `leader_api_key_file` is where
        # the same key sits on a two-node leader. Only these paths are ever passed on, attested or shown.
        self.api_key_file = None
        self.leader_api_key_file = None
        self.profile, self.models, self.release = verify_release(self.root)
        self.name = name or self.profile['default_profile']
        demand(self.name in self.profile['profiles'], 2,
               'UNKNOWN_PROFILE: this bundle has ' + ', '.join(sorted(self.profile['profiles'])) + ' (default '
               + self.profile['default_profile'] + '); pass one of them with --profile')
        self.choice = self.profile['profiles'][self.name]
        # The lock role this choice serves (default: target) and the roles the
        # installer must fetch: the chosen pack, plus the draft pack only when this
        # choice drafts with it (`--draft` / `@DRAFT_DIR@` in its argv). A lock may
        # carry a draft that only some of its profiles use.
        self.pack = self.choice.get('pack', 'target')
        demand(self.pack in self.models['packs'] and self.pack != 'draft', 2, 'UNKNOWN_MODEL_ROLE')
        self.drafts = argv_wants_draft(self.choice['argv']) and 'draft' in self.models['packs']
        self.roles = {self.pack} | ({'draft'} if self.drafts else set())
        self.state = state_root(self.profile)
        self.kind = self.choice['kind']
        self.attested = self.choice.get('cluster_adapter') == 'attested-v1'
        self.cancel = None
        self.site = {}
        if site:
            self.site = load_json(site)
            demand(isinstance(self.site, dict), 2, 'INVALID_SITE_OVERLAY')
            # The optional site `pack` field selects the lock role to prepare; it
            # is not a placement field and is consumed here before the field checks.
            site_pack = self.site.pop('pack', None)
            if site_pack is not None:
                demand(isinstance(site_pack, str) and site_pack != 'draft' and site_pack in self.models['packs'],
                       2, 'UNKNOWN_MODEL_ROLE')
                self.pack = site_pack
                self.roles = {self.pack} | ({'draft'} if self.drafts else set())
            # `api_key_file` is access control, not placement of the sealed serving contract: every choice takes it, so it
            # is not one of a profile's `site_fields` (validate_site checks its form).
            placement = set(self.site) - {'api_key_file'}
            demand(placement <= set(self.choice['site_fields']), 2, 'UNAPPROVED_SITE_FIELD')
            supported = set(self.choice['site_fields']) if self.attested else ({'http_host', 'http_port', 'model_dir', 'binary_dir'} if self.kind == 'single' else set())
            demand(placement <= supported, 2, 'UNSUPPORTED_SITE_OVERRIDE: use a reviewed, fully resolved cluster config; external model directories are not supported')
        validate_site(self.site, self.kind)
        if 'api_key_file' in self.site:
            demand(self.kind == 'single' or self.attested, 2, 'UNSUPPORTED_SITE_OVERRIDE: api_key_file')
            self.api_key_file = Path(self.site['api_key_file'])
            api_key_text(self.api_key_file)  # refused here, by name, before anything starts
        if self.attested:
            self.configure_attested_cluster()
            self.identity = {'profile': self.name, 'profile_digest': canonical_digest(self.profile),
                             'model_lock_digest': canonical_digest(self.models), 'release_digest': canonical_digest(self.release),
                             'site_digest': canonical_digest(self.site)}
            return
        self.host = self.site.get('http_host', self.choice.get('http_host', '127.0.0.1'))
        self.port = self.site.get('http_port', self.choice['http_port'])
        demand(type(self.port) is int and 1 <= self.port <= 65535, 2, 'INVALID_HTTP_PORT')
        # No DNS rebinding, URL credentials, redirects or inherited proxy settings.
        try:
            address = ipaddress.ip_address(self.host)
        except ValueError as error:
            raise RuntimeFailure(2, 'HTTP_HOST_MUST_BE_LITERAL_ADDRESS') from error
        demand(not address.is_unspecified and not address.is_multicast, 2, 'UNSAFE_HTTP_BINDING')
        if self.kind == 'single':
            demand(address.is_loopback, 2, 'UNSUPPORTED_NONLOOPBACK_SINGLE_BINDING')
        paths = model_paths(self.state, self.models, self.roles)
        self.existing_paths = None
        from remote_identity import absolute_path, verify_file
        if 'model_dir' in self.site:
            paths = {self.pack: Path(absolute_path(self.site['model_dir']))}
            self.existing_paths = paths
        substitutions = {'@MODEL_DIR@': str(paths[self.pack]), '@BUNDLE_DIR@': str(self.root), '@STATE_DIR@': str(self.state)}
        if 'draft' in paths:
            substitutions['@DRAFT_DIR@'] = str(paths['draft'])
        for key, value in (('http_host', self.host), ('http_port', self.port)):
            if key in self.choice['site_fields']:
                substitutions['@' + key.upper() + '@'] = str(value)
        words = render_argv(self.profile, self.name, substitutions)
        if self.api_key_file is not None and self.kind == 'single':
            # after the profile's own argv, which stays as sealed
            words = [*words, '--api-key-file', str(self.api_key_file)]
        self.args = words
        self.env = {}
        for key, value in self.choice['env'].items():
            for token, replacement in substitutions.items():
                value = value.replace(token, replacement)
            demand(not re.search(r'@[A-Z][A-Z0-9_]*@', value), 2, 'UNRESOLVED_ENV_TOKEN')
            self.env[key] = value
        self.child_env = clean_environment(self.env)
        self.argv = [str(safe_file(self.root, 'bin/rexl3-serve')), *words]
        if 'binary_dir' in self.site:
            selected = Path(absolute_path(self.site['binary_dir'])) / 'rexl3-serve'
            verify_file(selected, self.release['files']['bin/rexl3-serve'])
            self.argv[0] = str(selected)
        if self.kind == 'single':
            demand(flag_value(words, '--model') == str(paths[self.pack]), 2, 'MODEL_PATH_MUST_BE_MANAGED')
            draft = flag_value(words, '--draft')
            demand(draft == (str(paths['draft']) if 'draft' in paths else None), 2, 'DRAFT_PATH_MISMATCH')
            demand(flag_value(words, '--port') == str(self.port), 2, 'HTTP_PORT_ARGV_MISMATCH')
            bound_host = flag_value(words, '--host')
            demand(bound_host == self.host, 2, 'HTTP_HOST_ARGV_MISMATCH: bind explicitly')
            for key in self.site:
                if key in ('model_dir', 'binary_dir', 'api_key_file'):
                    continue
                token = '@' + key.upper() + '@'
                demand(any(token in word for word in self.choice['argv']), 2, 'UNUSED_SITE_OVERRIDE')
        else:
            self.cluster_file = safe_file(self.root, self.choice['cluster_file'])
            self.group = self.choice['group']
            cluster = load_json(self.cluster_file)
            groups = [g for g in cluster.get('groups', []) if g.get('name') == self.group]
            demand(len(groups) == 1, 2, 'CLUSTER_GROUP_MISSING_OR_AMBIGUOUS')
            group = groups[0]
            demand(group.get('http_port') == self.port and group.get('http_host', '127.0.0.1') == self.host,
                   2, 'CLUSTER_HTTP_BINDING_MISMATCH')
            # No fallback to a historical example or an unpinned external env file.
            self.check_cluster_data(cluster, group, paths)
            self.cluster = cluster
            self.argv = self.cluster_argv('up')
        self.identity = {'profile': self.name, 'profile_digest': canonical_digest(self.profile),
                         'model_lock_digest': canonical_digest(self.models), 'release_digest': canonical_digest(self.release),
                         'site_digest': canonical_digest(self.site)}

    def check_cluster_data(self, cluster, group, paths):
        demand(cluster.get('binary') == str(self.root / 'bin/rexl3-serve') and cluster.get('pack') == str(paths[self.pack]),
               2, 'CLUSTER_MUST_USE_PINNED_LOCAL_BINARY_AND_MANAGED_PACK')
        ranks = group.get('ranks')
        demand(isinstance(ranks, list) and ranks and all(isinstance(name, str) for name in ranks),
               2, 'UNSUPPORTED_CLUSTER_RANK_MAP: use ordered node names')
        nodes = {node['name']: node for node in cluster.get('nodes', [])}
        demand(all(name in nodes for name in ranks), 2, 'CLUSTER_NODE_MISSING')
        demand(all(nodes[name].get('local') is True for name in ranks), 2,
               'CLUSTER_REMOTE_IDENTITY_UNSUPPORTED: remote payload attestation and credential scrubbing require a qualified launcher adapter')
        serve = cluster.get('serve', {})
        tp = cluster.get('tp', {})
        leader = nodes[ranks[0]]
        # Compare, do not choose serving values or infer the launcher's defaults.
        # This is schema.rs::rank_args(rank=0), not a second launch implementation.
        args = ['--model', cluster['pack'], *serve.get('flags', []), *leader.get('flags', []),
                *group.get('leader_flags', []), '--host', self.host, '--port', str(self.port)]
        env = {}
        if len(ranks) > 1:
            for key in ('connect_timeout_s', 'ready_timeout_s', 'peer_timeout_s'):
                demand(type(tp.get(key)) is int, 2, 'CLUSTER_TIMEOUT_MUST_BE_EXPLICIT')
            args += ['--tp-ranks', str(len(ranks)), '--tp-rank', '0', '--tp-peer',
                     leader.get('fabric_address', leader['address']) + ':' + str(group['tp_port']),
                     '--tp-connect-timeout', str(tp['connect_timeout_s']), '--tp-ready-timeout', str(tp['ready_timeout_s']),
                     '--tp-peer-timeout', str(tp['peer_timeout_s'])]
            nccl = cluster.get('nccl', {})
            demand(type(nccl.get('max_nchannels')) is int, 2, 'CLUSTER_NCCL_MUST_BE_EXPLICIT')
            env['NCCL_MAX_NCHANNELS'] = str(nccl['max_nchannels'])
            if nccl.get('socket_ifname'):
                env['NCCL_SOCKET_IFNAME'] = nccl['socket_ifname']
            if nccl.get('hca'):
                env['NCCL_IB_HCA'] = '=' + ','.join(nccl['hca'])
            env.update(nccl.get('env', {}))
            if nccl.get('lib'):
                env['REXL3_NCCL_LIB'] = nccl['lib']
        demand(type(tp.get('shutdown_grace_s')) is int, 2, 'CLUSTER_TIMEOUT_MUST_BE_EXPLICIT')
        args += ['--shutdown-grace', str(tp['shutdown_grace_s'])]
        env.update(serve.get('env', {})); env.update(leader.get('env', {}))
        demand(args == self.args and env == self.env, 2, 'CLUSTER_PROFILE_ARGV_OR_ENV_MISMATCH')
        def inspect(value):
            if isinstance(value, list):
                for item in value:
                    inspect(item)
            elif isinstance(value, dict):
                for key, item in value.items():
                    if key in ('env_file',) and item:
                        raise RuntimeFailure(2, 'UNSUPPORTED_CLUSTER_ENV_FILE: capture explicit environment instead')
                    if key in ('env', 'extra'):
                        demand(isinstance(item, dict), 2, 'INVALID_CLUSTER_ENV')
                        for name in item:
                            demand(not re.search(r'TOKEN|SECRET|PASSWORD|PRIVATE_KEY|API_KEY|CREDENTIAL|AUTHORIZATION', name)
                                   and name not in ('EXTRA_ARGS', 'LD_PRELOAD', 'PYTHONPATH', 'PYTHONHOME', 'REXL3_NO_CUDA', 'GB_NO_CUDA'),
                                   2, 'UNSAFE_CLUSTER_ENV')
                            if name.endswith('_KNOBS_FILE'):
                                demand(item[name].startswith(str(self.root) + '/') and
                                       Path(item[name]).relative_to(self.root).as_posix() in self.choice['files'],
                                       2, 'CLUSTER_KNOBS_NOT_PINNED')
                    inspect(item)
            elif isinstance(value, str):
                demand('--allow-unvalidated-pack' not in value and '--skip-check' not in value
                       and not re.search(r'@[A-Z][A-Z0-9_]*@', value), 2, 'UNSAFE_OR_UNRESOLVED_CLUSTER_CONFIG')
        inspect(cluster)

    def cluster_argv(self, command, extra=()):
        return [str(safe_file(self.root, 'bin/rexl3-cluster')), command, '--cluster', str(self.cluster_file), '--group', self.group, *extra]

    def teardown_budget(self):
        """(up rollback, one down, public stop), in finite wall-clock seconds.

        Mirrors crates/cluster/src/ops.rs, not just --shutdown-grace. Each status
        round is parallel (one 60s transport allowance), each signal is serial.
        Allow 1s per transport for spawn/poll overhead; the outer deadline still
        fails closed if a transport/pipe/OS stall exceeds these finite budgets.
        """
        if self.kind != 'cluster':
            return OWNED_TERM_SECONDS, 0, STOP_WAIT_SECONDS
        group = next(g for g in self.cluster['groups'] if g['name'] == self.group)
        ranks = len(group['ranks'])
        grace = self.cluster['tp']['shutdown_grace_s']
        demand(type(grace) is int and 0 <= grace <= 2**64-1 and ranks > 0, 2, 'INVALID_CLUSTER_CLEANUP_BUDGET')
        transport = 61  # native SSH_TIMEOUT=60, including local bash transport
        # up may be inside the 180s preflight, launch/status/log-tail, or its
        # serial barrier-release loop when cancelled. Then stop_all waits
        # grace+10, sends TERM/KILL and settles 2s (leader delay .5s).
        rollback = (8 + 3*ranks)*transport + grace + 13
        # down: initial status+leader TERM; drain grace+20 (up to two status
        # overruns and one follower TERM pass); stop_all status+TERM+5s+last
        # status+KILL+2s; final status; verification initial + 10 half-second polls.
        down = (18 + 3*ranks)*transport + grace + 34
        # A forced kill makes native down return 1 even after ranks were removed.
        # One idempotent second down must independently report clean (rc=0).
        # Include cancellation of in-flight up, both CLI escalations, and state IO.
        public = rollback + OWNED_KILL_SECONDS + 2*(down + OWNED_TERM_SECONDS + OWNED_KILL_SECONDS) + 5
        return rollback, down, public

    def configure_attested_cluster(self):
        demand(self.kind == 'cluster' and self.pack in self.models['packs'] and self.pack != 'draft',
               2, 'INVALID_ATTESTED_CLUSTER')
        demand('nodes' in self.site, 2,
               'EXPLICIT_TWO_NODE_SITE_REQUIRED: profile ' + self.name + ' runs on two nodes and needs --site FILE '
               'naming nodes.leader and nodes.follower; copy site.example.json, replace its example values and see '
               'docs/SETUP.md')
        self.cluster_template = load_json(safe_file(self.root, self.choice['cluster_file']))
        c = copy.deepcopy(self.cluster_template)
        demand(c.get('schema_version') == 1 and len(c.get('groups', [])) == 1 and
               [n.get('name') for n in c.get('nodes', [])] == ['leader', 'follower'] and
               c['groups'][0].get('ranks') == ['leader', 'follower'], 2, 'INVALID_ATTESTED_TOPOLOGY')
        demand(c['ssh']['options'] == remote_identity.SSH_OPTIONS, 2, 'STRICT_SSH_TRUST_REQUIRED')
        demand(not c['nccl'].get('env_file') and not c['nccl'].get('lib'), 2, 'UNPINNED_REMOTE_LIBRARY')
        self.group = self.choice['group']
        g = c['groups'][0]
        demand(g['name'] == self.group and g.get('leader_flags', []) == [], 2, 'CLUSTER_PROFILE_DRIFT')
        self.host = self.site['nodes']['leader']['address']
        self.port = self.site.get('http_port', self.choice['http_port'])
        g.update(http_host=self.host, http_port=self.port, tp_port=self.site['tp_port'])
        demand(g['tp_port'] != self.port, 2, 'PORT_COLLISION')
        c['runtime_paths'] = {}
        for n in c['nodes']:
            demand(n.get('env', {}) == {} and n.get('flags', []) == [] and n.get('local') is False,
                   2, 'CLUSTER_PROFILE_DRIFT')
            site = self.site['nodes'][n['name']]
            n.update({k: site[k] for k in ('address', 'fabric_address', 'user')})
            if 'api_key_file' in site: self.leader_api_key_file = site['api_key_file']
            c['runtime_paths'][n['name']] = {'binary': str(Path(site['binary_dir'])/'rexl3-serve'), 'pack': site['model_dir']}
        c['binary'] = c['runtime_paths']['leader']['binary']
        c['pack'] = c['runtime_paths']['leader']['pack']
        # validate_site requires all three network fields; never fall back to the sealed example values.
        c['nccl']['socket_ifname'] = self.site['fabric_interface']
        c['nccl']['hca'] = self.site['hca']
        substitutions = {'@MODEL_DIR@': c['pack'], '@HTTP_HOST@': self.host, '@HTTP_PORT@': str(self.port),
                         '@NODES@': c['nodes'][0]['fabric_address'], '@TP_PORT@': str(g['tp_port']),
                         '@FABRIC_INTERFACE@': c['nccl']['socket_ifname'], '@HCA@': ','.join(c['nccl']['hca'])}
        self.args = render_argv(self.profile, self.name, substitutions)
        self.env = {k: remote_replace(v, substitutions) for k,v in self.choice['env'].items()}
        expected_env = {'NCCL_MAX_NCHANNELS': str(c['nccl']['max_nchannels']),
                        'NCCL_SOCKET_IFNAME': c['nccl']['socket_ifname'], 'NCCL_IB_HCA': '=' + ','.join(c['nccl']['hca']),
                        **c['nccl'].get('env', {}), **c['serve']['env']}
        self.cluster = c
        demand(self.rank_args(0) == self.args and self.env == expected_env, 2, 'CLUSTER_PROFILE_ARGV_OR_ENV_MISMATCH')
        # The profile's argv is the serving contract and has just been checked as sealed. The key file is the operator's
        # addition to rank 0, passed as the group's `leader_flags`, which rexl3-cluster places before `--host`.
        if self.leader_api_key_file is not None:
            g['leader_flags'] = ['--api-key-file', self.leader_api_key_file]
        self.child_env = clean_environment()  # no rank env or authentication material to SSH
        self.cluster_run_id = None
        self.cluster_file = self.state/'cluster-not-started.json'
        self.argv = self.cluster_argv('up')
        self.existing_paths = None

    def rank_args(self, rank):
        c = self.cluster; g = c['groups'][0]; t = c['tp']
        name = g['ranks'][rank]
        args = ['--model', c['runtime_paths'][name]['pack'], *c['serve']['flags']]
        if rank == 0: args += ['--host', self.host, '--port', str(self.port)]
        return args + ['--tp-ranks', '2', '--tp-rank', str(rank), '--tp-peer',
                       c['nodes'][0]['fabric_address'] + ':' + str(g['tp_port']),
                       '--tp-connect-timeout', str(t['connect_timeout_s']), '--tp-ready-timeout', str(t['ready_timeout_s']),
                       '--tp-peer-timeout', str(t['peer_timeout_s']), '--shutdown-grace', str(t['shutdown_grace_s'])]

    def launch_args(self, rank):
        """What rank `rank` is started with and attested against: the profile's argv (`rank_args`) and, on rank 0 of a
        group with a key, the leader's key file where rexl3-cluster puts `leader_flags` (after the serve flags, before
        `--host`). The path only; the key itself is never part of an argv."""
        args = self.rank_args(rank)
        if rank == 0 and self.leader_api_key_file is not None:
            at = args.index('--host')
            args[at:at] = ['--api-key-file', self.leader_api_key_file]
        return args

    def activate_cluster(self, run_id, write=False):
        demand(isinstance(run_id, str) and re.fullmatch('[0-9a-f]{32}', run_id), 22, 'INVALID_CLUSTER_RUN_ID')
        self.cluster_run_id = run_id
        self.state_relative = '.local/share/rexl3/' + self.profile['runtime_id'] + '/cluster-runs/' + run_id
        self.cluster['state_dir'] = '$HOME/' + self.state_relative
        self.cluster_file = self.state / ('cluster-' + run_id + '.json')
        if write:
            secure_directory(self.state)
            atomic_json(self.cluster_file, self.cluster)
        demand(load_json(safe_file(self.state, self.cluster_file.name)) == self.cluster, 23, 'MATERIALIZED_CLUSTER_CHANGED')
        self.argv = self.cluster_argv('up')

    def attest_ranks(self, operation='verify', cancel=None):
        helper = safe_file(self.root, 'scripts/remote_identity.py')
        helper_hash = self.release['files']['scripts/remote_identity.py']['sha256']
        data = helper.read_bytes()
        from contract import sha256_bytes
        demand(sha256_bytes(data) == helper_hash, 23, 'REMOTE_HELPER_CHANGED')
        responses = []
        for rank, node in enumerate(self.cluster['nodes']):
            site = self.site['nodes'][node['name']]
            request = {'operation': operation, 'rank': rank, 'node': node['name'], 'nonce': uuid.uuid4().hex,
                       'model_dir': site['model_dir'], 'binary_dir': site['binary_dir'],
                       'binaries': {name: self.release['files']['bin/'+name] for name in ('rexl3-serve', 'rexl3-cluster')},
                       'native_version_fields': self.release['native_version_fields'],
                       'dependencies': load_json(safe_file(self.root, 'dependencies.lock.json')),
                       'pack': self.models['packs'][self.pack], 'env': self.env, 'argv': self.launch_args(rank),
                       'http_port': self.port, 'group': self.group,
                       'state_relative': getattr(self, 'state_relative', ''), 'release_digest': canonical_digest(self.release)}
            command = ['/usr/bin/ssh', *remote_identity.SSH_OPTIONS, site['user']+'@'+site['address'],
                       remote_identity.bootstrap(data, helper_hash, request)]
            result = run_owned(command, env=clean_environment(), timeout=24*60*60 if operation != 'ownership' else 30, cancel=cancel)
            if result.returncode != 0:
                # The helper prints only a bare refusal code; accept nothing else from a remote.
                reasons = [m[1] for m in (re.fullmatch(r'REMOTE_IDENTITY_REFUSED: ([A-Z][A-Z0-9_]{0,63})', line.strip())
                                          for line in str(result.stdout).splitlines()) if m]
                raise RuntimeFailure(23, 'RANK_IDENTITY_FAILED: ' + str(rank) + (' (' + reasons[-1] + ')' if reasons else ''))
            try:
                # Duplicate-key-safe JSON parsing without writing remote output.
                from contract import _pairs, _finite_json
                response = json.loads(result.stdout, object_pairs_hook=_pairs)
                _finite_json(response)
                remote_identity.accept_response(request, response)
                responses.append(response)
            except (ValueError, TypeError):
                raise RuntimeFailure(23, 'RANK_IDENTITY_RESPONSE_INVALID') from None
        if operation == 'ownership':
            return
        # Every rank runs one upstream driver build; its Ubuntu and CUDA-repository packages are the same driver.
        builds = set().union(*(remote_identity.driver_builds(response['driver_versions']) for response in responses))
        if len(builds) > 1:
            raise RuntimeFailure(23, 'DRIVER_VERSION_MISMATCH_ACROSS_RANKS')
        entries = [item for item in request['dependencies']['apt'] if 'min_driver' in item]
        if entries and builds and remote_identity.driver_status(entries[0], next(iter(builds))) == 'newer-than-tested':
            print('DRIVER_NOT_YET_QUALIFIED: every rank runs NVIDIA driver ' + next(iter(builds))
                  + ', newer than the highest build this runtime was qualified on (' + entries[0]['max_driver']
                  + '); results on it are not covered by this release\'s qualification evidence. See docs/SETUP.md.',
                  file=sys.stderr, flush=True)
        if not remote_identity.known_working(request['dependencies']):
            return
        # The ranks are compared with each other, on what each has installed, not each with a pin.
        # NCCL joins the ranks into one communicator and the group's own pre-flight refuses ranks that
        # resolve different libnccl bytes; the CUDA runtime and cuBLAS compute one model on both ranks.
        first = responses[0]['host_versions']
        for kind, code in (('packages', 'DEPENDENCY_VERSION_MISMATCH_ACROSS_RANKS'),
                           ('native', 'NATIVE_VERSION_MISMATCH_ACROSS_RANKS')):
            for name in sorted(first[kind]):
                if any(response['host_versions'][kind][name] != first[kind][name] for response in responses):
                    raise RuntimeFailure(23, code + ': ' + name + '; every rank must have the same version of it. '
                                         'Install the same version on every node, then start again; see docs/SETUP.md')
        for item in request['dependencies']['apt']:
            if 'min_version' in item and remote_identity.qualified_status(
                    item, first['packages'][item['package']]) == 'not-yet-qualified':
                print('DEPENDENCY_NOT_YET_QUALIFIED: every rank runs ' + re.sub(r':(?:arm64|amd64)\Z', '', item['package']) + ' '
                      + first['packages'][item['package']] + '; this runtime was qualified on '
                      + ', '.join(item['qualified_versions']) + '. Results on it are not covered by this '
                      'release\'s qualification evidence. See docs/SETUP.md.', file=sys.stderr, flush=True)
        expected = request['native_version_fields']
        for name in remote_identity.HOST_NATIVE_FIELDS:
            if first['native'][name] != expected[name]:
                print('NATIVE_NOT_YET_QUALIFIED: every rank reports ' + name + ' ' + first['native'][name]
                      + '; this runtime was qualified on ' + expected[name] + '. Results on it are not covered by '
                      'this release\'s qualification evidence. See docs/SETUP.md.', file=sys.stderr, flush=True)

    def ownership(self):
        if self.attested: self.attest_ranks('ownership', cancel=self.cancel)

    def prepare(self, **kwargs):
        if self.attested:
            say = kwargs.get('progress') or (lambda message: None)
            say('verifying both nodes over ssh: binaries, dependencies and every model file on each (this step prints '
                'nothing more until it ends)')
            return self.attest_ranks('prepare' if self.cluster_run_id else 'verify', cancel=kwargs.get('cancel'))
        return prepare_models(self.root, existing_paths=self.existing_paths, roles=self.roles,
                              binary=self.argv[0] if self.kind == 'single' else None, **kwargs)

    def cluster_call(self, command, extra=(), timeout=30, log=None, cancel=None):
        if self.attested:
            if self.cluster_run_id is None:
                record = self.read_state()
                demand(record is not None, 22, 'NO_OWNED_CLUSTER')
                self.matching_state(record)
                self.activate_cluster(record['run_id'])
            demand(load_json(safe_file(self.state, self.cluster_file.name)) == self.cluster, 23, 'MATERIALIZED_CLUSTER_CHANGED')
        try:
            result = run_owned(self.cluster_argv(command, extra), env=self.child_env,
                               stdout=log if log is not None else subprocess.PIPE, timeout=timeout, cancel=cancel,
                               terminate_timeout=self.teardown_budget()[0] if command == 'up' else OWNED_TERM_SECONDS)
        except (OSError, subprocess.SubprocessError) as error:
            raise RuntimeFailure(24, 'CLUSTER_OPERATION_FAILED: ' + command) from error
        return result

    def read_state(self):
        path = self.state / 'instance.json'
        if not path.exists() and not path.is_symlink():
            return None
        demand(not path.is_symlink(), 22, 'UNSAFE_INSTANCE_STATE')
        record = load_json(path)
        demand(isinstance(record, dict) and record.get('schema') == 'rexl3.instance.v1'
               and record.get('phase') in PHASES, 22, 'INVALID_INSTANCE_STATE')
        return record

    def matching_state(self, record):
        demand(all(record.get(k) == v for k, v in self.identity.items()), 22, 'INSTANCE_PROFILE_OR_RELEASE_MISMATCH')

    local = False

    def selector(self):
        """The launcher option that names this choice again (in hints for logs, status and stop)."""
        return '--profile ' + self.name

    def verdict_ok(self, validated, warning):
        """A final profile's server must report a release-validated pack: never no, unknown, unvalidated or local."""
        return (isinstance(validated, str) and bool(validated)
                and not validated.lower().startswith(('no', 'unknown', 'unvalidated', 'local')) and warning is None)

    def output(self):
        return {'argv': self.argv, 'env': self.env, 'profile': self.name, 'kind': self.kind,
                'http_host': self.host, 'http_port': self.port, 'foreground': True, 'api_key': self.api_key_state(),
                **self.identity}

    def api_key_state(self):
        """Whether the operator configured an API key: never the key, never more than this word."""
        return 'configured' if self.api_key_file is not None else 'none'




LOCAL_SITE_KEYS = {'http_port', 'api_key_file'}


def local_packs_root(create=False):
    """$XDG_DATA_HOME/rexl3/packs: the records `./launch.sh local add` writes (one folder per pack name). Held to the same
    rule as runtime state: no ancestor another account could write, since a record names the folder that gets served."""
    import local_profile
    root = local_profile.default_root()
    demand(root.is_absolute(), 2, 'XDG_DATA_HOME_MUST_BE_ABSOLUTE')
    return secure_directory(root, create=create)


def local_state_root(name, create=False):
    """The lifecycle state of a local pack: beside, never inside, the runtime state of a release bundle."""
    return secure_directory(local_packs_root().parent / 'local' / name, create=create)


class LocalConfiguration(Configuration):
    """A `state: local` profile: a pack made and validated on this device, served with THIS bundle's verified engine.

    The bundle is verified exactly as for its own profiles (every byte, the binary against release.lock.json). The pack
    is the user's: its record and profile are checked by `contract.validate_local`, the receipt beside the pack must be
    the one the record names, and the engine itself refuses a pack its receipt does not cover. The server must then
    report `local (receipt <the record's receipt hash>)`, never a release-validated name and never unvalidated.
    """

    def __init__(self, root, name, site=None):
        import local_profile
        self.root = Path(root)
        self.api_key_file = None
        self.leader_api_key_file = None
        self.local = True
        _, self.models, self.release = verify_release(self.root)
        demand(isinstance(name, str) and SLUG.fullmatch(name) is not None, 2,
               'LOCAL_PACK_NAME_INVALID: a local pack name is lower-case letters, digits, dots and dashes; '
               './launch.sh local list shows the names')
        folder = local_packs_root() / name
        record_path = folder / 'pack.json'
        demand(record_path.is_file() and not record_path.is_symlink(), 2,
               'LOCAL_PACK_UNKNOWN: there is no local pack named ' + name + '; ./launch.sh local list shows them, and '
               './launch.sh local add PACK_DIR --plan PLAN.json records one')
        self.record = load_json(record_path)
        demand(isinstance(self.record, dict), 2, 'LOCAL_PACK_RECORD_INVALID: run ./launch.sh local add again')
        demand(self.record.get('profile'), 2, 'LOCAL_PACK_NOT_SERVABLE: ' + name + ': '
               + str(self.record.get('reason') or 'no profile') + '. Once that is resolved, run ./launch.sh local add again')
        self.profile = load_json(safe_file(folder, 'profile.json'))
        try:
            validate_local(self.profile, self.record)
        except ContractError as error:
            raise RuntimeFailure(2, 'LOCAL_PROFILE_INVALID: ' + str(error) + '; run ./launch.sh local add again') from error
        self.name = self.profile['default_profile']
        self.choice = self.profile['profiles'][self.name]
        self.kind = 'single'
        self.attested = False
        self.cancel = None
        self.pack = 'target'
        self.drafts = bool(self.record.get('draft_dir'))
        self.state = local_state_root(name)
        self.site = {}
        if site:
            self.site = load_json(site)
            demand(isinstance(self.site, dict), 2, 'INVALID_SITE_OVERLAY')
            demand(set(self.site) <= LOCAL_SITE_KEYS, 2, 'UNSUPPORTED_SITE_OVERRIDE: a local pack takes only '
                   + ' and '.join(sorted(LOCAL_SITE_KEYS)) + ' from a site file')
        validate_site(self.site, 'single')
        if 'api_key_file' in self.site:
            self.api_key_file = Path(self.site['api_key_file'])
            api_key_text(self.api_key_file)
        self.host = self.choice.get('http_host', '127.0.0.1')
        self.port = self.site.get('http_port', self.choice['http_port'])
        demand(type(self.port) is int and 1 <= self.port <= 65535, 2, 'INVALID_HTTP_PORT')
        demand(ipaddress.ip_address(self.host).is_loopback, 2, 'UNSUPPORTED_NONLOOPBACK_SINGLE_BINDING')
        self.existing_paths = {'target': Path(self.record['model_dir'])}
        substitutions = {'@MODEL_DIR@': self.record['model_dir'], '@HTTP_HOST@': self.host, '@HTTP_PORT@': str(self.port)}
        if self.drafts:
            substitutions['@DRAFT_DIR@'] = self.record['draft_dir']
            self.existing_paths['draft'] = Path(self.record['draft_dir'])
        words = render_argv(self.profile, self.name, substitutions)
        if self.api_key_file is not None:
            words = [*words, '--api-key-file', str(self.api_key_file)]
        self.args = words
        self.env = {}
        self.child_env = clean_environment()
        self.argv = [str(safe_file(self.root, 'bin/rexl3-serve')), *words]
        demand(flag_value(words, '--model') == self.record['model_dir'], 2, 'MODEL_PATH_MUST_BE_MANAGED')
        demand(flag_value(words, '--draft') == self.record.get('draft_dir'), 2, 'DRAFT_PATH_MISMATCH')
        demand(flag_value(words, '--port') == str(self.port), 2, 'HTTP_PORT_ARGV_MISMATCH')
        demand(flag_value(words, '--host') == self.host, 2, 'HTTP_HOST_ARGV_MISMATCH: bind explicitly')
        self.identity = {'profile': self.name, 'local_pack': name, 'profile_digest': canonical_digest(self.profile),
                         'pack_record_digest': canonical_digest(self.record), 'release_digest': canonical_digest(self.release),
                         'site_digest': canonical_digest(self.site)}

    def selector(self):
        return '--local ' + self.name

    def expected_verdict(self):
        return 'local (receipt ' + self.record['receipt']['sha256'] + ')'

    def verdict_ok(self, validated, warning):
        return local_identity_ok(self.profile, validated, warning) and validated == self.expected_verdict()

    def prepare(self, verify_only=False, accept_download=False, cancel=None, progress=None):
        """No download and no copy: the pack stays where the user made it. Checks this bundle's engine binary, the pack
        folder and that the receipt beside it is still the one the record was made from (the engine checks the rest)."""
        say = progress or (lambda message: None)
        verified_engine(self.argv[0], self.release)
        for role, path in self.existing_paths.items():
            demand(path.is_dir() and (path / 'config.json').is_file(), 23,
                   'LOCAL_PACK_MISSING: the ' + role + ' folder recorded for ' + self.name + ' (' + str(path)
                   + ') has no config.json; restore it, or record the pack again with ./launch.sh local add')
        receipt = Path(self.record['receipt']['path'])
        try:
            digest = 'sha256:' + hashlib.sha256(receipt.read_bytes()).hexdigest()
        except OSError:
            digest = None
        demand(digest == self.record['receipt']['sha256'], 23,
               'LOCAL_RECEIPT_CHANGED: the validation receipt beside the pack is not the one ' + self.name
               + ' was recorded with (the pack was validated again, or the receipt was removed); run ./launch.sh local add '
               + str(self.record['model_dir']) + ' --plan <its plan> again')
        say('local pack ' + self.name + ': engine binary verified, receipt ' + self.record['receipt']['sha256'][:19]
            + '... matches its record; the engine checks the pack against it at boot')
        return self.existing_paths

    def output(self):
        return {**super().output(), 'local_pack': self.record['name'], 'model_dir': self.record['model_dir'],
                'expected_pack_validated': self.expected_verdict()}


def local_list(as_json=False):
    import local_profile
    root = local_packs_root()
    rows = []
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        path = folder / 'pack.json'
        if not path.is_file() or path.is_symlink():
            continue
        try:
            record = load_json(path)
            name, family, plan = record['name'], record['family'], record.get('plan') or {}
            if record.get('profile'):
                state = 'ready: ./launch.sh start --local ' + name
            else:
                state = 'not servable: ' + str(record.get('reason') or 'no profile')
        except (ContractError, KeyError, TypeError) as error:
            name, family, plan, state = folder.name, None, {}, 'record unreadable (' + str(error) + '): run ./launch.sh local add again'
        rows.append({'name': name, 'family': family, 'window': plan.get('window'), 'slots': plan.get('slots'), 'state': state})
    if as_json:
        print(json.dumps({'schema': 'rexl3.local-packs.v1', 'packs': rows}, indent=2))
        return 0
    if not rows:
        print('No local packs yet. Record a pack you validated on this device with: '
              './launch.sh local add PACK_DIR --plan PLAN.json (see docs/LOCAL_PACKS.md)')
        return 0
    for row in rows:
        fit = (str(row['slots']) + ' slots at ' + str(row['window']) + ' tokens') if row['window'] else 'no plan'
        print(row['name'] + '  (' + str(row['family']) + ', ' + fit + ')\n    ' + row['state'])
    return 0


def verified_engine(path, release):
    """The bundle's engine binary, checked against release.lock.json; a refusal names the failed check, never a path."""
    from remote_identity import reason_code, verify_file
    try:
        verify_file(Path(path), release['files']['bin/rexl3-serve'])
    except (ValueError, OSError) as error:
        code = reason_code(str(error)) if isinstance(error, ValueError) else None
        raise RuntimeFailure(23, 'ENGINE_BINARY_IDENTITY_FAILED' + (': ' + code if code else '')
                             + '; the bundle engine is not the sealed one: run ./launch.sh doctor') from error
    return Path(path)


def engine_capabilities(root, release, pack, timeout=300):
    """`rexl3-serve --capabilities --model PACK` from this bundle's verified binary: what this engine says about the pack."""
    binary = verified_engine(safe_file(root, 'bin/rexl3-serve'), release)
    try:
        result = subprocess.run([str(binary), '--capabilities', '--model', str(pack)], env=clean_environment(),
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise RuntimeFailure(24, 'LOCAL_CAPABILITIES_TIMEOUT: the engine did not describe the pack within '
                             + str(timeout) + ' s') from error
    if result.returncode != 0:
        said = [line for line in (result.stderr or '').splitlines() if line.strip()]
        raise RuntimeFailure(24, 'LOCAL_CAPABILITIES_FAILED: the engine could not read the pack'
                             + (': ' + re.sub(r'[^\x20-\x7e]', '?', said[-1])[:400] if said else ''))
    try:
        caps = json.loads(result.stdout)
    except ValueError as error:
        raise RuntimeFailure(24, 'LOCAL_CAPABILITIES_INVALID: the engine printed no capability JSON') from error
    return caps


def local_add(root, pack, plan, name=None, draft=None):
    import local_profile
    _, _, release = verify_release(root)
    records = local_packs_root(create=True)
    pack = Path(pack).resolve()
    demand((pack / 'config.json').is_file(), 2, 'LOCAL_PACK_MISSING: ' + str(pack) + ' has no config.json; pass the pack folder '
           '(the one with rexl3-local-validation.json beside its config.json)')
    caps = engine_capabilities(root, release, pack)
    try:
        record, profile, message = local_profile.generate(pack, caps, Path(plan), records, name, draft)
    except (local_profile.LocalProfileError, ContractError) as error:
        raise RuntimeFailure(2, 'LOCAL_PACK_REFUSED: ' + str(error)) from error
    print(message)
    if profile is not None:
        print('Serve it: ./launch.sh start --local ' + record['name'])
        return 0
    return 3


def local_remove(name):
    """Forget a local pack: its record, profile and lifecycle state. The pack folder itself is never touched."""
    demand(isinstance(name, str) and SLUG.fullmatch(name) is not None, 2, 'LOCAL_PACK_NAME_INVALID')
    folder = local_packs_root() / name
    demand((folder / 'pack.json').is_file(), 2, 'LOCAL_PACK_UNKNOWN: there is no local pack named ' + name)
    state = local_packs_root().parent / 'local' / name
    if (state / 'instance.lock').exists():
        with advisory_lock(state / 'instance.lock', 'LOCAL_PACK_IN_USE: ' + name + ' is being served; stop it first '
                           'with ./launch.sh stop --local ' + name):
            ensure_no_live_record(load_json(state / 'instance.json') if (state / 'instance.json').is_file() else None)
    for file_name in ('profile.json', 'pack.json'):
        path = folder / file_name
        if path.exists():
            demand(not path.is_symlink(), 22, 'UNSAFE_LOCAL_RECORD')
            path.unlink()
    with contextlib.suppress(OSError):
        folder.rmdir()
    print('LOCAL_PACK_REMOVED: ' + name + ' (its record and profile; the pack folder was not touched)')
    return 0


def local_main(argv, root):
    parser = argparse.ArgumentParser(prog='launch.sh local', description='Packs made and validated on this device.')
    sub = parser.add_subparsers(dest='action', required=True)
    listing = sub.add_parser('list', help='every recorded local pack and whether it can be served')
    listing.add_argument('--json', action='store_true')
    add = sub.add_parser('add', help='record a validated pack and generate its local profile')
    add.add_argument('pack', help='the pack folder (with rexl3-local-validation.json beside config.json)')
    add.add_argument('--plan', required=True, help='the local-plan.json the validate stage wrote')
    add.add_argument('--name', help='the name to serve it as (default: from the folder name)')
    add.add_argument('--draft', help='the draft folder the receipt validated with the pack, if any')
    remove = sub.add_parser('remove', help='forget a local pack (the pack folder is never touched)')
    remove.add_argument('name')
    options = parser.parse_args(argv)
    if options.action == 'list':
        return local_list(options.json)
    if options.action == 'add':
        return local_add(root, options.pack, options.plan, options.name, options.draft)
    return local_remove(options.name)


HEALTH_IDLE_S = 2
# A cold first completion (long-context profiles, first CUDA graph/kernel use) can be silent for longer than a health
# probe may be; the wall-clock `deadline` still bounds the whole request.
GENERATION_IDLE_S = 120


def request(config, path, deadline, payload=None, idle=HEALTH_IDLE_S):
    """A wall-clock bound, including a peer that trickles headers forever."""
    remaining = deadline - time.monotonic()
    demand(remaining > 0, 24, 'READINESS_TIMEOUT')
    result = queue.Queue(maxsize=1)

    def worker():
        connection = http.client.HTTPConnection(config.host, config.port, timeout=min(remaining, idle))
        try:
            body = None if payload is None else json.dumps(payload).encode()
            headers = {'Content-Type': 'application/json', 'Connection': 'close'}
            if getattr(config, 'api_key_file', None) is not None:
                headers['Authorization'] = 'Bearer ' + api_key_text(config.api_key_file)
            connection.request('GET' if body is None else 'POST', path, body=body, headers=headers)
            response = connection.getresponse()
            data = bytearray()
            while True:
                chunk = response.read1(16384)
                if not chunk:
                    break
                data.extend(chunk)
                demand(len(data) <= 1024 * 1024 and time.monotonic() < deadline, 24, 'INVALID_OR_UNBOUNDED_RESPONSE')
            demand(response.status == 200, 24, 'API_HTTP_FAILURE')
            result.put((True, bytes(data)))
        except Exception:
            result.put((False, None))
        finally:
            connection.close()

    threading.Thread(target=worker, daemon=True).start()
    while True:
        demand(config.cancel is None or not config.cancel.is_set(), 24, 'OPERATION_INTERRUPTED')
        remaining = deadline - time.monotonic()
        demand(remaining > 0, 24, 'READINESS_TIMEOUT')
        try:
            ok, body = result.get(timeout=min(.2, remaining))
            break
        except queue.Empty:
            continue
    demand(ok, 24, 'API_REQUEST_FAILED')
    return body


def window_fit_reported(fit, configured, effective):
    """Whether the server's own boot-to-fit report (`fit`: requested, granted, minimum) explains a window of `effective` tokens
    under the `configured` one: it asked for the configured window, granted exactly the one /v1/models states, and that window is
    smaller than the one asked for and at or above the minimum the server declared."""
    if not isinstance(fit, dict) or not all(type(fit.get(key)) is int for key in ('requested', 'granted', 'minimum')):
        return False
    return fit['requested'] == configured and fit['granted'] == effective and 0 < fit['minimum'] <= effective < configured


def api_identity(config, deadline, fit=None):
    """The server's identity and window. A window below the profile's is accepted only when `fit`, the server's own boot-to-fit
    report for this boot, explains it (`window_fit_reported`); any other window is MODEL_LIMIT_MISMATCH. Returns the fit when the
    boot runs at a reduced window, else None."""
    request(config, '/health/ready', deadline)
    try:
        data = json.loads(request(config, '/v1/models', deadline))
        entries = data['data']
        demand(isinstance(entries, list) and len(entries) == 1, 24, 'MODEL_IDENTITY_MISMATCH')
        model = entries[0]
        demand(model['id'] == config.choice['smoke_request']['model'], 24, 'MODEL_IDENTITY_MISMATCH')
        demand(config.verdict_ok(model.get('pack_validated'), model.get('pack_warning')), 24, 'MODEL_NOT_VALIDATED'
               + (': the server reports ' + json.dumps(model.get('pack_validated'))[:200] + ', not '
                  + config.expected_verdict() if config.local else ''))
        configured = model.get('configured_max_model_len')
        effective = model.get('max_model_len')
        demand(type(configured) is int and type(effective) is int and 0 < effective <= configured, 24, 'MODEL_LIMIT_INVALID')
        expected = flag_value(config.args, '--max-model-len')
        if expected is not None:
            demand(configured == int(expected), 24, 'MODEL_LIMIT_MISMATCH')
            if effective != configured:
                demand(window_fit_reported(fit, configured, effective), 24, 'MODEL_LIMIT_MISMATCH')
                return {key: fit[key] for key in ('requested', 'granted', 'minimum')}
        return None
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise RuntimeFailure(24, 'MODEL_IDENTITY_RESPONSE_INVALID') from error


def window_reduced_warning(fit):
    """The warning a ready boot at a reduced window prints, from the numbers of the server's own report only."""
    return ('BOOT_WINDOW_REDUCED: the server booted at a ' + str(fit['granted']) + '-token window, not the profile\'s '
            + str(fit['requested']) + ' tokens, because the memory free at start-up did not hold the full window (the engine '
            'boots at a smaller window down to ' + str(fit['minimum']) + ' tokens instead of refusing). Requests are limited to '
            + str(fit['granted']) + ' tokens (/v1/models max_model_len). For the full window, free host memory, then stop and '
            'start again.')


def validate_usage(usage):
    demand(isinstance(usage, dict), 24, 'SMOKE_USAGE_MISSING')
    fields = [usage.get(key) for key in ('prompt_tokens', 'completion_tokens', 'total_tokens')]
    demand(all(type(n) is int and n > 0 for n in fields) and fields[0] + fields[1] == fields[2], 24, 'SMOKE_USAGE_INVALID')


def smoke(config, deadline):
    payload = config.choice['smoke_request']
    try:
        response = json.loads(request(config, '/v1/chat/completions', deadline, payload, idle=GENERATION_IDLE_S))
        demand(response.get('object') == 'chat.completion' and response.get('model') == payload['model'], 24, 'SMOKE_IDENTITY_INVALID')
        choices = response['choices']
        demand(isinstance(choices, list) and len(choices) == 1, 24, 'SMOKE_CHOICES_INVALID')
        choice = choices[0]
        demand(choice.get('finish_reason') == 'stop' and choice['message'].get('role') == 'assistant', 24, 'SMOKE_NOT_COMPLETE')
        content = choice['message']['content']
        demand(isinstance(content, str) and bool(content.strip()), 24, 'SMOKE_EMPTY_RESPONSE')
        if 'smoke_expect' in config.choice:
            demand(content.strip() == config.choice['smoke_expect'], 24, 'SMOKE_CONTENT_MISMATCH')
        validate_usage(response.get('usage'))
        if config.choice['capabilities']['sse']:
            streamed = {**payload, 'stream': True, 'stream_options': {'include_usage': True}}
            raw = request(config, '/v1/chat/completions', deadline, streamed, idle=GENERATION_IDLE_S).decode('utf-8')
            done = finished = False
            text = ''
            usage = None
            for frame in raw.replace('\r\n', '\n').split('\n\n'):
                rows = [line[5:].strip() for line in frame.splitlines() if line.startswith('data:')]
                if not rows:
                    continue
                demand(not done, 24, 'SMOKE_SSE_AFTER_DONE')
                value = '\n'.join(rows)
                if value == '[DONE]':
                    done = True
                    continue
                event = json.loads(value)
                demand(event.get('model') == payload['model'] and event.get('object') == 'chat.completion.chunk', 24, 'SMOKE_SSE_IDENTITY_INVALID')
                if event.get('usage') is not None:
                    usage = event['usage']
                for item in event['choices']:
                    demand(item.get('index') == 0, 24, 'SMOKE_SSE_CHOICE_INVALID')
                    text += item.get('delta', {}).get('content') or ''
                    if item.get('finish_reason') is not None:
                        demand(item['finish_reason'] == 'stop', 24, 'SMOKE_SSE_NOT_COMPLETE')
                        finished = True
            demand(done and finished and bool(text.strip()), 24, 'SMOKE_SSE_INCOMPLETE')
            validate_usage(usage)
            if 'smoke_expect' in config.choice:
                demand(text.strip() == config.choice['smoke_expect'], 24, 'SMOKE_CONTENT_MISMATCH')
    except (KeyError, TypeError, ValueError, UnicodeError) as error:
        raise RuntimeFailure(24, 'SMOKE_RESPONSE_INVALID') from error


# What a failed boot shows of the server's own output: a bounded tail of this launch's log, to the
# operator's terminal only. `diagnostics` stays an allow-list report and never carries these lines.
EXIT_REASON_BYTES = 16384
EXIT_REASON_LINES = 8
EXIT_REASON_WIDTH = 400


def server_exit_lines(path):
    """The server's `error:` lines from the end of its log, else its last lines; [] when unreadable."""
    try:
        with open(path, 'rb') as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - EXIT_REASON_BYTES))
            text = stream.read(EXIT_REASON_BYTES).decode('utf-8', errors='replace')
    except OSError:
        return []
    # Log bytes are not trusted terminal input: no control or escape characters reach the screen.
    lines = [''.join(char if char.isprintable() else ' ' for char in line).strip()[:EXIT_REASON_WIDTH]
             for line in text.splitlines()]
    lines = [line for line in lines if line]
    errors = [line for line in lines if line.startswith('error:')]
    return (errors or lines)[-EXIT_REASON_LINES:]


def child_exited_before_ready(config, proc, log_path):
    """CHILD_EXITED_BEFORE_READY with how the server ended and what it said, not the bare name."""
    try:
        code = proc.wait(timeout=1)
    except subprocess.TimeoutExpired:
        code = None
    if code is None:
        how = 'the server process could not be confirmed as this launch\'s own before it was ready'
    elif code < 0:
        try:
            name = signal.Signals(-code).name
        except ValueError:
            name = 'signal ' + str(-code)
        how = 'the server was ended by ' + name + ' before it was ready'
        if -code == signal.SIGKILL:
            how += ' (the kernel ends a process this way when memory runs out; `journalctl -k` shows it)'
    else:
        how = 'the server exited with code ' + str(code) + ' before it was ready'
    lines = server_exit_lines(log_path)
    said = ('. Its last output (from the private log; read it before sharing):\n'
            + '\n'.join('  ' + line for line in lines) + '\n' if lines else '. It wrote nothing to its log. ')
    return RuntimeFailure(24, 'CHILD_EXITED_BEFORE_READY: ' + how + said + 'Full log: ./launch.sh logs '
                          + config.selector() + (' --site <the site file you started with>' if config.site else ''))


def require_idle_gpu(doctor):
    """GPU_BUSY_OR_IDLE_PROBE_FAILED with who holds the GPU, when the doctor can say."""
    if doctor.gpu_idle():
        return
    reason = getattr(doctor, 'gpu_busy_reason', None)
    raise RuntimeFailure(22, 'GPU_BUSY_OR_IDLE_PROBE_FAILED' + (': ' + reason() if reason is not None else ''))


def readiness_timeout(config, log_path):
    """READINESS_TIMEOUT with the deadline that passed and how far the server got."""
    lines = server_exit_lines(log_path) if log_path is not None else []
    return RuntimeFailure(24, 'READINESS_TIMEOUT: the server was not ready within ' + str(config.choice['readiness_timeout_s'])
                          + ' s, the deadline of profile ' + config.name + ', and has been stopped'
                          + ('. Its last output (from the private log; read it before sharing):\n'
                             + '\n'.join('  ' + line for line in lines) + '\n' if lines else '. ')
                          + 'Full log: ./launch.sh logs ' + config.selector()
                          + (' --site <the site file you started with>' if config.site else ''))


# The engine's own boot lines: `rexl3 event=boot phase=NAME t=SECONDS [gib=SIZE]`. Only these fixed fields are
# ever shown, never other log text.
BOOT_PHASE = re.compile(r'rexl3 event=boot phase=([a-z][a-z0-9_]{0,40}) t=(\d{1,7}(?:\.\d{1,3})?)(?: gib=(\d{1,5}(?:\.\d{1,2})?))?\s*')
# The engine's report of a boot-to-fit boot, a smaller window than it was asked for because the memory free at start-up does not
# hold the full one: `rexl3 level=warn event=boot_window_fit requested_tokens=R granted_tokens=G minimum_tokens=M ...`. Only
# these three numbers are read; the line's other text is never shown.
BOOT_WINDOW_FIT = re.compile(r'rexl3 level=warn event=boot_window_fit requested_tokens=(\d{1,9}) granted_tokens=(\d{1,9}) '
                             r'minimum_tokens=(\d{1,9})(?: .*)?')


class Progress:
    """What `start` and `setup` are doing, one line a step, stamped with the seconds since the command began.

    It prints and it reads this launch's own log; it never runs a probe, so it adds no work to a boot.
    """

    def __init__(self):
        self.began = time.monotonic()
        self.stages = []  # (name, seconds), in order
        self.stage = None

    def say(self, message):
        print('[' + format(time.monotonic() - self.began, '7.1f') + ' s] ' + message, flush=True)

    def enter(self, name, message):
        self.leave()
        self.stage = (name, time.monotonic())
        self.say(message)

    def leave(self):
        if self.stage is not None:
            self.stages.append((self.stage[0], time.monotonic() - self.stage[1]))
            self.stage = None

    def total(self):
        self.leave()
        return ('ready in ' + format(time.monotonic() - self.began, '.1f') + ' s: '
                + ', '.join(name + ' ' + format(seconds, '.1f') + ' s' for name, seconds in self.stages))


class BootTail:
    """New boot-phase lines of the server's log since the last call (a read of this launch's own file). It also keeps the
    numbers of the server's boot-to-fit report (`fit`), when the server wrote one."""

    def __init__(self, path):
        self.path, self.stream, self.partial = path, None, b''
        self.fit = None

    def phases(self):
        try:
            if self.stream is None:
                self.stream = open(self.path, 'rb')
            data = self.stream.read(65536)
        except OSError:
            return []
        if not data:
            return []
        lines = (self.partial + data).split(b'\n')
        self.partial = lines.pop()[-4096:]
        found = []
        for line in lines:
            text = line.decode('ascii', errors='replace')
            fit = BOOT_WINDOW_FIT.fullmatch(text)
            if fit:
                self.fit = dict(zip(('requested', 'granted', 'minimum'), map(int, fit.groups())))
            match = BOOT_PHASE.fullmatch(text)
            if match:
                found.append('server: ' + match[1].replace('_', ' ') + ' (' + match[2] + ' s into its boot'
                             + (', ' + match[3] + ' GiB' if match[3] else '') + ')')
        return found

    def close(self):
        if self.stream is not None:
            self.stream.close()


def preflight(config, doctor, progress):
    """The static host check before any model work: its failures and warnings print as always (stderr), and a
    pass is one progress line instead of the whole report."""
    progress.enter('host check', 'checking this host (the same checks as ./launch.sh doctor)')
    if not config.attested:
        with contextlib.redirect_stdout(io.StringIO()):
            code = doctor.main(['--json'], root=config.root)
        demand(code == 0, code or 20, 'PREFLIGHT_FAILED')
    progress.say('host check passed')


def ensure_no_live_record(record):
    if record:
        for key in ('owner', 'child'):
            identity = record.get(key)
            if isinstance(identity, dict):
                # Even a reused PID is refused, never signalled or automatically erased.
                demand(process_identity(identity.get('pid')) is None, 22, 'STALE_OR_REUSED_PID_REFUSED')
        demand(not record.get('cluster_active'), 22, 'ORPHANED_CLUSTER_REFUSED: inspect with the recorded cluster launcher')


def terminate_owned(proc):
    """Stop the owned process group and report whether KILL was necessary."""
    if proc is None or proc.poll() is not None:
        return False
    # This unreaped Popen child owns its session/group; no PID-file lookup.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=STOP_GRACE_SECONDS)
        return False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)
        return True


def start(config, accept_download=False):
    import doctor
    secure_directory(config.state)
    with ExitStack() as stack:
        lifetime = stack.enter_context(advisory_lock(config.state / 'instance.lock'))
        ensure_no_live_record(config.read_state())
        if config.kind == 'single':
            # Same conventional node lock as the existing MiniCPM/cluster tooling.
            gpu_lock = stack.enter_context(advisory_lock(
                doctor.GPU_LOCK_PATH, 'GPU_LOCK_BUSY: another REXL3 server or gate on this machine holds the GPU lock ('
                + str(doctor.GPU_LOCK_PATH) + '); stop it with the launcher or tool that started it, then start again',
                node_lock=True))
        else:
            gpu_lock = None  # rexl3-cluster owns ordered node locks; never double-acquire.
        check_free_port(config.host, config.port) if config.kind == 'single' else None
        run_id = uuid.uuid4().hex
        if config.attested: config.activate_cluster(run_id, write=True)
        stopped = StopToken(config.state / 'stop-request.json', run_id)
        config.cancel = stopped
        previous = {}
        # SIGHUP: the terminal or SSH session dropped. Without a handler the default
        # action kills this launcher before `finally`, leaving a detached server that
        # still holds the instance and GPU locks.
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            previous[sig] = signal.signal(sig, lambda *_: stopped.set())
        proc = None
        cluster_attempted = False
        record = {'schema': 'rexl3.instance.v1', **config.identity, 'run_id': run_id, 'phase': 'preparing',
                  'kind': config.kind, 'owner': process_identity(os.getpid()), 'child': None, 'cluster_active': False,
                  'server_exit_code': None, 'smoke_passed': False}
        demand(record['owner'] is not None, 22, 'PROCESS_IDENTITY_UNAVAILABLE')
        atomic_json(config.state / 'instance.json', record)
        log = None
        log_path = None
        progress = Progress()
        rc = 24
        try:
            import doctor
            # Static doctor is profile-independent; this adapter checks the selected
            # site's binding, argv, ownership and payload separately.
            preflight(config, doctor, progress)
            if config.kind == 'single':
                require_idle_gpu(doctor)
            progress.enter('model', 'preparing the model for profile ' + config.name)
            config.prepare(accept_download=accept_download, cancel=stopped, progress=progress.say)
            if stopped.is_set():
                rc = 0
                return rc
            secure_directory(config.state / 'logs')
            log_path = config.state / 'logs' / (run_id + '.log')
            log = stack.enter_context(private_open(log_path, 'x'))
            record['phase'] = 'starting'
            atomic_json(config.state / 'instance.json', record)
            deadline = time.monotonic() + config.choice['readiness_timeout_s']
            progress.enter('server boot', 'starting the server (it has ' + str(config.choice['readiness_timeout_s'])
                           + ' s to become ready; its log: ./launch.sh logs)')
            tail = BootTail(log_path) if config.kind == 'single' else None
            if tail is not None:
                stack.callback(tail.close)
            if config.kind == 'single':
                # Downloads may be long: recheck non-cooperating compute jobs.
                require_idle_gpu(doctor)
                check_free_port(config.host, config.port)
                # Inherit both locks: a hard-killed wrapper cannot allow another model
                # while its server is still alive. Normal children close them on exit.
                proc = subprocess.Popen(config.argv, env=config.child_env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(lifetime.fileno(), gpu_lock.fileno()))
                record['child'] = process_identity(proc.pid)
                if record['child'] is None:
                    raise child_exited_before_ready(config, proc, log_path)
            else:
                for command in ('validate', 'check'):
                    result = config.cluster_call(command, timeout=max(.1, deadline-time.monotonic()), log=log, cancel=stopped)
                    demand(result.returncode == 0, 24, 'CLUSTER_' + command.upper() + '_FAILED')
                cluster_attempted = True
                record['cluster_active'] = True
                atomic_json(config.state / 'instance.json', record)
                result = config.cluster_call('up', timeout=max(.1, deadline-time.monotonic()), log=log, cancel=stopped)
                demand(result.returncode == 0, 24, 'CLUSTER_UP_FAILED')
            atomic_json(config.state / 'instance.json', record)
            while not stopped.is_set():
                demand(time.monotonic() < deadline, 24, 'READINESS_TIMEOUT')
                for line in (tail.phases() if tail is not None else ()):
                    progress.say(line)
                if proc is not None:
                    if proc.poll() is not None or not same_process(record['child']):
                        raise child_exited_before_ready(config, proc, log_path)
                    if not listener_owned(proc.pid, config.port):
                        stopped.wait(.05)
                        continue
                else:
                    demand(config.cluster_call('status', timeout=max(.1, deadline-time.monotonic()), log=log, cancel=stopped).returncode == 0,
                           24, 'CLUSTER_STATUS_FAILED')
                try:
                    config.ownership()
                    # The server's boot-to-fit report is read from this launch's own log; until the tail has it, a
                    # reduced window is a mismatch and is retried like any other.
                    reduced = api_identity(config, min(deadline, time.monotonic()+1), fit=tail.fit if tail is not None else None)
                    break
                except RuntimeFailure as error:
                    # A local pack's verdict is the engine's answer to its receipt: it does not change while it boots.
                    if config.local and str(error).startswith('MODEL_NOT_VALIDATED'):
                        raise
                    stopped.wait(.05)
            if stopped.is_set():
                rc = 0
                return rc
            for line in (tail.phases() if tail is not None else ()):
                progress.say(line)
            if reduced is not None:
                record['boot_window_fit'] = reduced
                progress.say('server: booted at a ' + str(reduced['granted']) + '-token window, not the profile\'s '
                             + str(reduced['requested']) + ' (boot-to-fit; minimum ' + str(reduced['minimum']) + ')')
            progress.enter('first requests', 'the server answers; sending the profile\'s test requests')
            smoke(config, deadline)
            if proc is not None:
                demand(proc.poll() is None and same_process(record['child']) and listener_owned(proc.pid, config.port),
                       24, 'OWNERSHIP_LOST_BEFORE_READY')
            config.ownership()
            record.update(phase='ready', smoke_passed=True)
            atomic_json(config.state / 'instance.json', record)
            host = '[' + config.host + ']' if ':' in config.host else config.host
            progress.say(progress.total())
            if reduced is not None:
                print(window_reduced_warning(reduced), file=sys.stderr, flush=True)
            print('READY: http://' + host + ':' + str(config.port) + ' (foreground; Ctrl-C or launch.sh stop to stop)', flush=True)
            if config.api_key_file is not None:
                print('API_KEY_REQUIRED: clients send "Authorization: Bearer <key>" with the key in ' + str(config.api_key_file),
                      flush=True)
            while not stopped.wait(.2):
                if proc is not None:
                    if proc.poll() is not None:
                        record['server_exit_code'] = proc.returncode
                        demand(proc.returncode == 0, 24, 'SERVER_EXITED')
                        break
                else:
                    demand(config.cluster_call('status', timeout=10, log=log, cancel=stopped).returncode == 0, 24, 'CLUSTER_DEGRADED')
                    config.ownership()
                    stopped.wait(.8)
            rc = 0
            return rc
        except RuntimeFailure as error:
            if stopped.is_set():
                rc = 0
                return rc
            if str(error) == 'READINESS_TIMEOUT':
                raise readiness_timeout(config, log_path) from error
            raise
        finally:
            # A full disk or failed state write must NEVER bypass child cleanup.
            clean = False
            try:
                record['phase'] = 'stopping'
                atomic_json(config.state / 'instance.json', record)
            finally:
                try:
                    record['forced_stop'] = terminate_owned(proc)
                    if proc is not None:
                        record['server_exit_code'] = proc.returncode
                    if cluster_attempted:
                        down = config.cluster_call('down', timeout=config.teardown_budget()[1], log=log)
                        if down.returncode == 1:
                            # DownReport::clean is false after a successful KILL.
                            # Never infer cleanup from text or a failed status:
                            # require a second bounded, native verification pass.
                            down = config.cluster_call('down', timeout=config.teardown_budget()[1], log=log)
                        demand(down.returncode == 0, 24, 'CLUSTER_CLEANUP_FAILED')
                    clean = True
                finally:
                    for sig, handler in previous.items():
                        signal.signal(sig, handler)
                    record['phase'] = 'stopped' if rc == 0 and clean else 'failed'
                    if clean:
                        record.update(owner=None, child=None, cluster_active=False)
                    atomic_json(config.state / 'instance.json', record)


def status(config):
    record = config.read_state()
    if not record:
        print(json.dumps({'phase': 'stopped', 'api_key': config.api_key_state(), **config.identity})); return 24
    config.matching_state(record)
    phase = record['phase']
    if phase in ACTIVE_PHASES:
        demand(lock_held(config.state / 'instance.lock') and same_process(record.get('owner')), 22, 'STALE_OR_REUSED_PID_REFUSED')
        if phase == 'ready':
            if config.kind == 'single':
                demand(same_process(record.get('child')) and listener_owned(record['child']['pid'], config.port), 22, 'SERVER_OWNERSHIP_MISMATCH')
            else:
                demand(config.cluster_call('status').returncode == 0, 24, 'CLUSTER_DEGRADED')
            config.ownership()
            demand(record.get('smoke_passed') is True, 24, 'SMOKE_NOT_VERIFIED')
            # A boot that became ready at a reduced window recorded the server's report; the server must still state that window.
            api_identity(config, time.monotonic()+3, fit=record.get('boot_window_fit'))
    fit = recorded_window_fit(record)
    print(json.dumps({'phase': phase, 'api_key': config.api_key_state(), **config.identity,
                      **({'boot_window_fit': fit} if fit is not None else {})}))
    return 0 if phase == 'ready' else 24


def recorded_window_fit(record):
    """The boot-to-fit window a ready boot recorded (requested, granted, minimum), as integers only; None when it ran at the
    profile's window or the record holds anything else."""
    fit = (record or {}).get('boot_window_fit')
    if not isinstance(fit, dict) or not all(type(fit.get(key)) is int for key in ('requested', 'granted', 'minimum')):
        return None
    return {key: fit[key] for key in ('requested', 'granted', 'minimum')}


ORPHAN_KILL_SECONDS = 5


def _wait_gone(identity, seconds):
    deadline = time.monotonic() + seconds
    while same_process(identity):
        if time.monotonic() >= deadline:
            return False
        time.sleep(.05)
    return True


def terminate_recorded_child(identity):
    """TERM, then KILL, a recorded server whose pid AND start identity still match.

    Used only when the owning launcher is gone. Every signal goes through
    signal_identity (pidfd opened, identity rechecked, then signalled), so a pid
    that was reused by anything else is never signalled. The waits are bounded.
    Return True only when this cleanup actually escalated to KILL.
    """
    forced = False
    for sig, seconds in ((signal.SIGTERM, STOP_GRACE_SECONDS), (signal.SIGKILL, ORPHAN_KILL_SECONDS)):
        if not same_process(identity):
            return forced
        try:
            sent = signal_identity(identity, sig)
            forced = sig == signal.SIGKILL and sent
        except RuntimeFailure as error:
            # Identity changed between the check and the signal: it is gone.
            if str(error) != 'STALE_OR_REUSED_PID_REFUSED' or same_process(identity):
                raise
            return forced
        if _wait_gone(identity, seconds):
            return forced
    raise RuntimeFailure(24, 'STOP_TIMEOUT: recorded server did not exit; inspect locally')


def orphan_work(record):
    """True when the recorded owner is gone but a recorded server or cluster remains."""
    return bool(record) and record.get('phase') in ACTIVE_PHASES and not same_process(record.get('owner')) \
        and (same_process(record.get('child')) or bool(record.get('cluster_active')))


def recover_orphan(config, record):
    """Clean up after a launcher that died without running its `finally`."""
    # Profiles of one runtime share a state directory: never act on another profile's record.
    config.matching_state(record)
    forced_stop = terminate_recorded_child(record.get('child'))
    # A single-node server holds the instance lock until it exits; a cluster
    # leaves it free. Taking it now also serialises against a new start.
    deadline = time.monotonic() + ORPHAN_KILL_SECONDS
    with ExitStack() as stack:
        while True:
            try:
                stack.enter_context(advisory_lock(config.state / 'instance.lock'))
                break
            except RuntimeFailure as error:
                if str(error) != 'RUNTIME_BUSY':
                    raise
                demand(time.monotonic() < deadline, 24, 'STOP_TIMEOUT: instance lock still held; inspect locally')
                time.sleep(.05)
        current = config.read_state()
        demand(current is not None and current.get('run_id') == record['run_id'], 22, 'INSTANCE_CHANGED_DURING_STOP')
        demand(not same_process(current.get('owner')) and not same_process(current.get('child')),
               22, 'STALE_OR_REUSED_PID_REFUSED')
        clean = False
        try:
            if current.get('cluster_active'):
                down = config.cluster_call('down', timeout=config.teardown_budget()[1])
                if down.returncode == 1:
                    down = config.cluster_call('down', timeout=config.teardown_budget()[1])
                demand(down.returncode == 0, 24, 'CLUSTER_CLEANUP_FAILED')
            clean = True
        finally:
            current['phase'] = 'stopped' if clean else 'failed'
            current['forced_stop'] = forced_stop
            if clean:
                current.update(owner=None, child=None, cluster_active=False)
            atomic_json(config.state / 'instance.json', current)


def report_stop(record):
    """A forced stop is completed cleanup, not a graceful-stop success."""
    if record and record.get('forced_stop') is True:
        print('STOPPED_FORCED: server required SIGKILL; inspect server_exit_code in diagnostics', file=sys.stderr)
        return 24
    print('STOPPED')
    return 0


def stop(config):
    record = config.read_state()
    if not record:
        demand(not lock_held(config.state / 'instance.lock'), 22, 'INSTANCE_STARTING_RETRY_STOP')
        print('STOPPED'); return 0
    config.matching_state(record)
    if record['phase'] not in ACTIVE_PHASES:
        ensure_no_live_record(record)
        return report_stop(record)
    if orphan_work(record):
        recover_orphan(config, record)
        return report_stop(config.read_state())
    try:
        demand(lock_held(config.state / 'instance.lock'), 22, 'STALE_OR_REUSED_PID_REFUSED')
        # Signal 0 (pidfd on Linux) is only an ownership/liveness probe. The
        # run-ID request is safe under concurrent stop, owner exit and PID reuse.
        signal_identity(record.get('owner'), 0)
        atomic_json(config.state / 'stop-request.json', {'run_id': record['run_id']})
    except RuntimeFailure:
        current = config.read_state()
        if (current and current.get('run_id') == record['run_id'] and current['phase'] in ('stopped', 'failed')
                and not current.get('owner') and not current.get('child') and not current.get('cluster_active')):
            return report_stop(current)
        raise
    deadline = time.monotonic()+config.teardown_budget()[2]
    while time.monotonic() < deadline:
        current = config.read_state()
        if current and current.get('run_id') != record['run_id']:
            raise RuntimeFailure(22, 'INSTANCE_CHANGED_DURING_STOP')
        if current and current['phase'] in ('stopped', 'failed') and not current.get('owner') and not current.get('cluster_active'):
            return report_stop(current)
        demand(not (current and current['phase'] == 'failed' and current.get('cluster_active')),
               24, 'CLUSTER_CLEANUP_FAILED: active marker retained; inspect locally')
        time.sleep(.05)
    raise RuntimeFailure(24, 'STOP_TIMEOUT: inspect locally; no unsafe external escalation attempted')


def logs(config, lines=80, follow=False, rank=0):
    record = config.read_state()
    if record:
        config.matching_state(record)
    if config.kind == 'cluster':
        demand(not follow, 2, 'CLUSTER_LOG_FOLLOW_UNSUPPORTED: use repeated --no-follow')
        result = config.cluster_call('logs', ('--rank', str(rank), '--lines', str(lines)))
        demand(result.returncode == 0, 24, 'CLUSTER_LOGS_FAILED')
        print(result.stdout, end=''); return 0
    demand(record is not None and re.fullmatch(r'[0-9a-f]{32}', record.get('run_id', '')) is not None, 24,
           'NO_OWNED_LOG: no server has been started from this bundle with this profile and site yet; a log exists '
           'after the first ./launch.sh start')
    path = safe_file(config.state, 'logs/' + record['run_id'] + '.log')
    with path.open(encoding='utf-8', errors='replace') as stream:
        print(''.join(deque(stream, maxlen=lines)), end='', flush=True)
        while follow:
            line = stream.readline()
            if line:
                print(line, end='', flush=True)
            else:
                if not lock_held(config.state / 'instance.lock'):
                    break
                time.sleep(.1)
    return 0


def diagnostics(config):
    record = config.read_state() or {}
    report = {'schema': 'rexl3.diagnostics.v1', 'runtime_id': config.release['runtime_id'] if config.local else config.profile['runtime_id'], **config.identity,
              'phase': record.get('phase', 'stopped'), 'state_matches': all(record.get(k) == v for k, v in config.identity.items()),
              'bundle_integrity': 'verified',
              'model_revision': None if config.local else config.models['packs'][config.pack]['revision'],
              'production_commit': config.release['production_commit'],
              'forced_stop': record.get('forced_stop') is True, 'api_key': config.api_key_state(),
              'server_exit_code': record.get('server_exit_code') if type(record.get('server_exit_code')) is int else None,
              'boot_window_fit': recorded_window_fit(record)}
    secure_directory(config.state)
    atomic_json(config.state / 'diagnostics.json', report)
    print(json.dumps(report, indent=2)); return 0


def reset_state(config):
    secure_directory(config.state)
    record = config.read_state()
    if orphan_work(record):
        recover_orphan(config, record)
    with advisory_lock(config.state / 'instance.lock'):
        ensure_no_live_record(config.read_state())
        for name in ('instance.json', 'stop-request.json'):
            path = config.state / name
            if path.exists():
                demand(not path.is_symlink(), 22, 'UNSAFE_INSTANCE_STATE')
                path.unlink()
    print('STATE_RESET: models, logs, dependency environment and user configuration preserved')
    return 0


def main(argv=None, root=ROOT):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ['local']:
        try:
            return local_main(argv[1:], Path(root))
        except RuntimeFailure as error:
            print(str(error), file=sys.stderr); return error.code
        except ContractError as error:
            print('CONTRACT_INVALID: ' + str(error), file=sys.stderr); return 2
        except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
            print('RUNTIME_OPERATION_FAILED: local ' + ' '.join(argv[1:2]) + ' did not complete', file=sys.stderr); return 24
        except KeyboardInterrupt:
            return 130
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='start', choices=('setup', 'print-command', 'start', 'status', 'stop', 'logs', 'verify', 'diagnostics', 'reset-state'))
    which = parser.add_mutually_exclusive_group()
    which.add_argument('--profile')
    which.add_argument('--local', metavar='NAME', help='a pack made and validated on this device (./launch.sh local list)')
    parser.add_argument('--site', type=Path)
    parser.add_argument('--accept-model-download', action='store_true')
    follow = parser.add_mutually_exclusive_group()
    follow.add_argument('--follow', action='store_true')
    follow.add_argument('--no-follow', action='store_true')
    parser.add_argument('--lines', type=int, default=80)
    parser.add_argument('--rank', type=int, default=0)
    options = parser.parse_args(argv)
    try:
        demand(1 <= options.lines <= 1000 and options.rank >= 0, 2, 'INVALID_LOG_OPTIONS')
        if options.local is not None:
            config = LocalConfiguration(root, options.local, options.site)
        else:
            config = Configuration(root, options.profile, options.site)
        command = options.command
        if command == 'print-command':
            print(json.dumps(config.output(), indent=2)); return 0
        if command == 'start':
            return start(config, options.accept_model_download)
        if command == 'setup':
            import doctor
            progress = Progress()
            preflight(config, doctor, progress)
            progress.enter('model', 'preparing the model for profile ' + config.name)
            config.prepare(accept_download=options.accept_model_download, progress=progress.say)
            print('SETUP_VERIFIED'); return 0
        if command == 'verify':
            config.prepare(verify_only=True, progress=Progress().say)
            print('BUNDLE_AND_MODELS_VERIFIED'); return 0
        if command == 'status':
            return status(config)
        if command == 'stop':
            return stop(config)
        if command == 'logs':
            return logs(config, options.lines, options.follow, options.rank)
        if command == 'diagnostics':
            return diagnostics(config)
        return reset_state(config)
    except RuntimeFailure as error:
        print(str(error), file=sys.stderr); return error.code
    except ContractError as error:
        # Even invalid diagnostics inputs must not echo arbitrary duplicate keys,
        # file paths or other user-controlled strings into a shareable report.
        binary = missing_binary_help(error)
        print('DIAGNOSTICS_REFUSED_INVALID_CONTRACT' if options.command == 'diagnostics'
              else 'CONTRACT_INVALID: ' + str(error) + ('. ' + binary + '; see docs/SETUP.md' if binary else ''),
              file=sys.stderr)
        integrity = ('BUNDLE_', 'CONFIGURATION_HASH_', 'SYMLINK_', 'UNSAFE_OR_MISSING_FILE', 'RELEASE_INVENTORY_', 'EXTRA_MANAGED_')
        return 23 if str(error).startswith(integrity) else 2
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError):
        print('RUNTIME_OPERATION_FAILED: inspect the owned log locally', file=sys.stderr); return 24
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
