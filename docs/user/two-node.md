# Add a second node

A two-node profile splits one model across two GB10 machines with tensor parallelism. One machine is the **leader**: it
serves the HTTP API. The other is the **follower**: it serves no HTTP. You run the launcher on one machine, the
**controller**, which reaches both nodes over SSH. The controller can be the leader itself.

The launcher does not install anything on the nodes and does not download the model to them. You stage both nodes
first; the launcher then checks each one before it starts the server.

## Preconditions

- Two GB10 machines, each meeting the requirements on the install and doctor page.
- A direct network link between them for the tensor-parallel traffic, with its interface name and RDMA device
  names on each node. Find them with `ip -br link` and `ibdev2netdev` (or `rdma link`).
- The same versions on both nodes of the NVIDIA driver, the CUDA runtime, cuBLAS and `libnccl2`. Each node alone may
  be accepted while the pair is refused (see "Refusals").
- From the controller, non-interactive SSH to each node, as the user named in the site file, with that node's host key
  already in `known_hosts`. The launcher uses strict host-key checking and batch mode, with your account's default key
  files (such as `~/.ssh/id_ed25519`), not `~/.ssh/config` and not an SSH agent. If the controller is the leader, it also
  connects to itself this way. For each node this must end without a word:
  `ssh -F /dev/null -o BatchMode=yes <user>@<address> true`
- An API key file (see "The API key").

## 1. Stage both nodes

Do this on the leader and on the follower.

1. **Engine binaries.** Run the same `rexl3-update.sh install` command, with the same folder, on both nodes and on the
   controller. Each then has the bundle and its binaries at the same path, and the site file does not name them. Without
   the updater, put the release's `rexl3-serve` and `rexl3-cluster`, checked against the hashes in the approval's
   `engine_binaries`, in one directory (the node's `binary_dir`), with mode 0755.
2. **Dependencies.** Install the locked packages. In the model's folder on each node, run
   `./launch.sh --yes install-deps` and `./launch.sh doctor`.
3. **Model.** Put a complete copy of the pinned model in one directory (the node's `model_dir`): every file the
   bundle's `model.lock.json` lists for the profile's model, at the pinned revision. This command, run in the model's
   folder, downloads exactly those files:

   ```bash
   python3 -c 'import json; p = json.load(open("model.lock.json"))["packs"]["target"]; print("\n".join([p["repo"], "--revision", p["revision"], *p["files"]]))' |
     xargs -d '\n' hf download --local-dir /models/<model>
   ```

   Don't download the whole repository: some hold folders the lock does not list, such as `encoding/` and `inference/` in
   the DeepSeek-V4.1 1214 packs and `ASSETS/` in RED-SNOW, and `setup` refuses them (`UNLISTED_MODEL_DIRECTORY`). If you
   have such a copy, remove those folders. The two nodes may use different paths. They must hold the same bytes.

## 2. Write the site file

Copy `site.example.json` from the bundle to a private file outside the bundle, and replace every example value.

```json
{
  "nodes": {
    "leader": {
      "address": "198.51.100.10",
      "fabric_address": "198.51.100.10",
      "user": "rexl3",
      "model_dir": "/models/<model>",
      "api_key_file": "/ABSOLUTE/PATH/ON/LEADER/rexl3-api-key"
    },
    "follower": {
      "address": "198.51.100.11",
      "fabric_address": "198.51.100.11",
      "user": "rexl3",
      "model_dir": "/models/<model>"
    }
  },
  "http_port": 8940,
  "tp_port": 29600,
  "fabric_interface": "<interface>",
  "hca": ["<device>:1", "<device>:1"],
  "api_key_file": "/ABSOLUTE/PATH/ON/CONTROLLER/rexl3-api-key"
}
```

| Field | Required | Value |
| --- | --- | --- |
| `nodes.leader`, `nodes.follower` | yes | Exactly these two nodes |
| `.address` | yes | The node's IPv4 address. The controller connects here over SSH, and the leader's HTTP API binds here |
| `.fabric_address` | yes | The node's IPv4 address on the tensor-parallel link. The follower reaches the leader at this address |
| `.user` | yes | The SSH user on that node |
| `.model_dir` | yes | Absolute path of the staged model on that node |
| `.binary_dir` | no | Absolute path of `rexl3-serve` and `rexl3-cluster` on that node. Without it, the node has this bundle at the same path as the controller. If you name it, change it after every update: the binaries of another version are refused |
| `nodes.leader.api_key_file` | with `api_key_file` | Absolute path of the key file on the leader |
| `http_port` | no | The HTTP port, in place of the profile's |
| `tp_port` | yes | The leader's port for the follower's connection. Must differ from `http_port` |
| `fabric_interface` | yes | The network interface of the tensor-parallel link, the same name on both nodes |
| `hca` | yes | One or more RDMA `device:port` rails, for example `["<device>:1"]`; list every rail to use |
| `api_key_file` | see below | Absolute path of the key file on the controller |
| `log_requests` | no | `true` for one line in the leader's server log when a request ends: how it ended, token counts and times, never its text (`./launch.sh logs --rank 0`; the API page describes the line under "The request log") |
| `pack` | no | Which locked model role to use; leave it out to use the profile's own |

Pass the file with `--site` to every command for this server, and keep it the same while the server runs.

## 3. The API key

The leader's HTTP API listens on the leader's `address` from the site file, not on the profile's loopback default; a
two-node site has no `http_host` field. That address is normally one other machines can reach, and `rexl3-serve` does
not start on such an address without an API key. It refuses with:

```text
--host <address> is reachable from other machines and no API key is set: start with --api-key-file PATH (a file only you can read, holding one line of 16 or more characters), or pass --allow-keyless-network-bind to serve everyone who can reach the port
```

and `start` reports `CHILD_EXITED_BEFORE_READY` with that line. Of the two ways the message names, the site file's
`api_key_file` is the supported one: the two-node profiles do not pass `--allow-keyless-network-bind`, and a site file
cannot add it. Only a leader `address` that is a loopback address needs no key.

This follows from the launcher and the server code; it has not yet been run on a two-node pair for this release.

The same key is needed in two places: on the leader, where the server reads it, and on the controller, which sends it
with its own readiness and test requests.

1. On the leader, as the leader's SSH user, make the key file:

   ```bash
   (umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$HOME/rexl3-api-key")
   ```

2. Copy it to the controller without loosening it:

   ```bash
   (umask 077; ssh <user>@<leader-address> 'cat "$HOME/rexl3-api-key"' > "$HOME/rexl3-api-key")
   ```

   If the controller is the leader and the same account, one file serves both.

3. Name both in the site file: `api_key_file` (on the controller) and `nodes.leader.api_key_file` (on the leader).
   Naming only one is refused with `SITE_API_KEY_FILES_REQUIRED`.

The file rules and the client side are on the single-node setup page, under "Require an API key".

## 4. Check, verify, start

From the bundle directory on the controller:

```bash
SITE="$HOME/rexl3-two-node-site.json"
./launch.sh print-command --profile <tp2-profile> --site "$SITE"       # resolves the configuration; contacts no node
./launch.sh --yes setup --profile <tp2-profile> --site "$SITE"         # installs on the controller, checks both nodes
./launch.sh verify --profile <tp2-profile> --site "$SITE"              # checks both nodes again
./launch.sh --yes start --profile <tp2-profile> --site "$SITE"         # foreground until READY
```

`setup` and `verify` connect to both nodes over SSH at the same time and check, read-only: the engine binaries against the
release, the complete model payload, the installed dependency versions, and that both nodes run the same versions. They print
`SETUP_VERIFIED` and `BUNDLE_AND_MODELS_VERIFIED`. `--accept-model-download` does not download anything to the nodes.

`start` checks both nodes again, starts both ranks, and prints `READY: http://<leader-address>:<port>` when the server
answered its checks, then `API_KEY_REQUIRED`.

```bash
curl -s http://<leader-address>:<port>/v1/models -H "Authorization: Bearer $(cat "$HOME/rexl3-api-key")"
```

## Day to day

Use the same bundle, profile and site file as `start`:

```bash
./launch.sh status --profile <tp2-profile> --site "$SITE"
./launch.sh logs --profile <tp2-profile> --site "$SITE" --rank 0 --lines 80 --no-follow    # --rank 1 for the follower
./launch.sh stop --profile <tp2-profile> --site "$SITE"
./launch.sh diagnostics --profile <tp2-profile> --site "$SITE"
```

Logs of a two-node server are read per rank and do not follow (`CLUSTER_LOG_FOLLOW_UNSUPPORTED`): run the command
again for new lines.

To upgrade a driver or package, stop the server and upgrade both nodes to the same version before you start again.

## Memory and the prefix cache

Both ranks take the same memory and cache options, pinned by the profile (only the rank flags differ). The GLM-5.3-Flash and RED-SNOW-5.3-Flash two-node
profiles run `--prefix-cache pool`: cache entries live in the KV pool's idle pages and last until a request needs those pages.
Of the two-node models GLM-5.3-Flash and RED-SNOW-5.3-Flash take that option at one slot only, and NemoChonk at any slot count. DeepSeek-V4.1
refuses it by name, and refuses `--kv-tokens` too, since it sizes its own pool. The single-node setup page, under "Memory and the prefix cache", and the
[memory planning page](../technical/memory-planning.md) have the details.

## Refusals

| Refusal | Cause | What to do |
| --- | --- | --- |
| `EXPLICIT_TWO_NODE_SITE_REQUIRED` | No `--site`, or a site without `nodes` | Write the site file (step 2) and pass it with `--site` |
| `EXACT_TWO_SITE_NODES_REQUIRED` | `nodes` is not exactly `leader` and `follower` | Name exactly those two |
| `INVALID_SITE_NODE_FIELDS` | A node lacks a required field or has an unknown one | Give each node `address`, `fabric_address`, `user`, `model_dir`, and `binary_dir` where needed; only the leader may add `api_key_file` |
| `INVALID_SITE_ADDRESS` | An address is not a literal IPv4 address, or is `0.0.0.0` or multicast | Use each node's IPv4 address |
| `DUPLICATE_SITE_NODE` | Both nodes have the same `address` | Use the two machines' addresses |
| `INVALID_SSH_USER` | The user name has characters a Linux user name cannot have | Use the node's login name |
| `SITE_TP_PORT_REQUIRED`, `SITE_FABRIC_INTERFACE_REQUIRED`, `SITE_HCA_REQUIRED` | A network field is missing | Add `tp_port`, `fabric_interface` and `hca` |
| `SITE_FABRIC_INTERFACE_PLACEHOLDER`, `SITE_HCA_PLACEHOLDER` | The `REPLACE_WITH_...` example names are still there | Put your interface and device names in |
| `INVALID_SITE_INTERFACE`, `INVALID_SITE_HCA`, `INVALID_SITE_PORT`, `INVALID_SITE_LOG_REQUESTS` | A value of the wrong form | An interface name of up to 32 characters; rails as `device:port`, no duplicates; ports 1 to 65535; `log_requests` is `true` or `false` |
| `PORT_COLLISION` | `tp_port` equals `http_port` | Use two different ports |
| `SITE_API_KEY_FILES_REQUIRED` | Only one of `api_key_file` and `nodes.leader.api_key_file` | Name both (step 3) |
| `RANK_IDENTITY_FAILED: <rank> (<CODE>)` | The check of rank `<rank>` (0 is the leader, 1 the follower) failed; `<CODE>` is that node's own reason | See the next table |
| `RANK_IDENTITY_RESPONSE_INVALID` | A node's answer could not be read | Check that the node runs the same release, and that its SSH login prints nothing extra |
| `DRIVER_VERSION_MISMATCH_ACROSS_RANKS`, `DEPENDENCY_VERSION_MISMATCH_ACROSS_RANKS`, `NATIVE_VERSION_MISMATCH_ACROSS_RANKS` | The nodes differ in driver, a locked package, or a CUDA library the engine loads | Install the same version on both nodes |
| `ORPHANED_CLUSTER_REFUSED` | A two-node server from an earlier launch is still recorded as active | Run `stop` with the original bundle, profile and site, then `start` again |
| `CHILD_EXITED_BEFORE_READY` naming `no API key is set` | No API key in the site file | Add the key (step 3) |

Common `<CODE>` values after `RANK_IDENTITY_FAILED`:

| `<CODE>` | Meaning |
| --- | --- |
| `SSH_LOGIN_REFUSED` | The node refused the login. Add your account's public key to that user's `~/.ssh/authorized_keys` on the node; a key that only `~/.ssh/config` or an agent names is not used (see "Preconditions") |
| `SSH_HOST_KEY_NOT_TRUSTED` | Your account has no trusted host key for the node, or another one than it shows. Connect once by hand, compare the key's fingerprint with the node's own, and accept it only if they match |
| `SSH_UNREACHABLE` | Nothing answered at the node's `address`: check the address, that the node is up, and that its SSH server runs |
| `SSH_CONNECTION_FAILED` | The connection failed or ended for another reason, for example because the node went down during the check. The command under "Preconditions" shows SSH's own message |
| `UNLISTED_MODEL_DIRECTORY`, `UNLISTED_MODEL_PAYLOAD` | An extra directory or file in that node's `model_dir`. `.cache/huggingface/` left by `hf download --local-dir` is tolerated; remove anything else |
| `MISSING_MODEL_PAYLOAD`, `PAYLOAD_SIZE_MISMATCH`, `PAYLOAD_HASH_MISMATCH`, `MODEL_INDEX_MISMATCH`, `MODEL_FINGERPRINT_MISMATCH` | The staged model is incomplete or another revision. Stage it again at the pinned revision |
| `DIRECTORY_MISSING`, `NOT_A_DIRECTORY`, `SYMBOLIC_LINK_IN_PATH` | A folder is not there on that node, or its path goes through a symbolic link, such as the updater's `current`. Install the same version at the same path on both nodes and remove `binary_dir`, or name the real folder |
| `ENGINE_BINARY_MISMATCH` | `rexl3-serve` or `rexl3-cluster` on that node is of another version. Install the same version on both nodes; if the site file names `binary_dir`, remove it or change it to the new version's folder |
| `NATIVE_VERSION_MISMATCH`, `NATIVE_ARCH_MISMATCH` | The binary in `binary_dir` is not the release's, or the node's CUDA libraries do not match it |
| `DEPENDENCY_MISSING`, `DEPENDENCY_VERSION_MISMATCH` | A locked package is missing or at a refused version on that node. Install it there |
| `NONREGULAR_OR_LINKED_FILE`, `UNSAFE_OWNER`, `UNSAFE_WRITE_PERMISSIONS` | A link in place of a file, or a staged file or directory another account could change. Make them owned by the SSH user and not writable by others |

The launcher never changes a node to make a check pass. Fix the node, then run `verify` again.
