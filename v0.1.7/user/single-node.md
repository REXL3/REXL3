# Single-node setup

A single-node profile runs the whole model on one GB10. It needs no site file: the quick start runs it as shipped.
Use a site file when you want to change where the model or the engine binary comes from, change the port, or require
an API key.

## The site file

A site file is a JSON object in a private file outside the bundle. Pass it with `--site FILE` to every command for
that server (`print-command`, `setup`, `verify`, `start`, `status`, `logs`, `stop`, `diagnostics`). Changing the file
changes the server's identity, so keep it the same while the server runs.

| Field | Value | What it does |
| --- | --- | --- |
| `http_host` | A literal loopback address, such as `"127.0.0.1"` | The address the server binds. Any other address is refused (`UNSUPPORTED_NONLOOPBACK_SINGLE_BINDING`) |
| `http_port` | An integer from 1 to 65535 | The port the server listens on, in place of the profile's port |
| `model_dir` | An absolute path | Use a complete copy of the pinned model that you already hold, read-only, in place of the managed download |
| `binary_dir` | An absolute path | Run `rexl3-serve` from this directory; it must be the exact binary the release names |
| `api_key_file` | An absolute path | Require an API key (see below) |
| `log_requests` | `true` or `false` | With `true`, the server writes one line to its log when a request ends: how it ended, token counts and times, never its text. The API page describes the line under "The request log"; read it with `./launch.sh logs` |
| `pack` | A model role from the bundle's `model.lock.json` | Which locked model to prepare; leave it out to use the profile's own |

A profile accepts only the fields it declares in `site_fields` in its `profile.json`; `model_dir` and `binary_dir` are not
offered by every profile. `api_key_file` and `log_requests` are accepted by every profile. Anything else is refused before
anything starts:

| Refusal | Cause |
| --- | --- |
| `UNAPPROVED_SITE_FIELD` | A field the profile does not declare, or an unknown field |
| `UNSUPPORTED_SITE_OVERRIDE` | A field this launcher cannot apply to this profile |
| `INVALID_SITE_PORT`, `INVALID_SITE_ADDRESS`, `INVALID_SITE_PACK`, `INVALID_SITE_LOG_REQUESTS` | A value of the wrong form |
| `UNUSED_SITE_OVERRIDE` | A field the profile's command does not use |
| `HTTP_HOST_MUST_BE_LITERAL_ADDRESS` | `http_host` is a name, not an address |

An unreadable site file is refused with what is wrong: missing, not UTF-8, or invalid JSON at a given line and column.

Check what a site file resolves to before you start:

```bash
./launch.sh print-command --profile <name> --site "$HOME/rexl3-site.json"
```

## Use a model you already have

```json
{"model_dir": "/models/<model>"}
```

The directory must hold every file of the pinned revision that the bundle's `model.lock.json` lists, with the same
sizes and hashes. `setup` and `verify` check it read-only. The launcher never downloads into it, repairs it or
deletes from it. Files that `hf download --local-dir` leaves under `.cache/huggingface/` are tolerated.

A download of the whole repository can hold folders the lock does not list, such as `encoding/` and `inference/` in the
DeepSeek-V4.1 1214 packs. The check refuses them. Remove them, or download only the listed files with the command in
[Two nodes, step 1](two-node.md#1-stage-both-nodes).

If the check fails, the launcher refuses with `EXISTING_MODEL_IDENTITY_FAILED: <CODE>`:

| `<CODE>` | Meaning | What to do |
| --- | --- | --- |
| `UNLISTED_MODEL_DIRECTORY` | A directory the lock does not list | Remove it, or point `model_dir` at a clean copy |
| `UNLISTED_MODEL_PAYLOAD` | A file the lock does not list | Remove it, or point `model_dir` at a clean copy |
| `MISSING_MODEL_PAYLOAD` | A locked file is absent | Complete the copy at the pinned revision |
| `PAYLOAD_SIZE_MISMATCH`, `PAYLOAD_HASH_MISMATCH` | A file's size or contents differ from the lock | Download that revision again into a new directory |
| `MODEL_INDEX_MISMATCH`, `MODEL_FINGERPRINT_MISMATCH` | The shard index, or the engine's fingerprint of the pack, differs from the lock | The copy is another revision or another pack; use the pinned one |
| `NONREGULAR_OR_LINKED_FILE` | A link or special file in place of a model file | Replace it with a regular file |
| `UNSAFE_...` | Ownership or permissions that another account could change | Make the directory and its files yours, not writable by others |
| `DIRECTORY_MISSING`, `NOT_A_DIRECTORY`, `SYMBOLIC_LINK_IN_PATH` | `model_dir` itself does not exist, is a file, or is reached through a symbolic link | Name the real directory |

A `binary_dir` that does not lead to this version's `rexl3-serve` is refused as `ENGINE_BINARY_IDENTITY_FAILED: <CODE>`:
`ENGINE_BINARY_MISMATCH` is another version's binary, usual after an update, and the three codes above are about the
folder. Remove `binary_dir`, or change it to this version's directory.

## Require an API key

By default the server asks for no key: on a single node it listens on loopback only. To require one, put a key in a
file that only your account can read, and name the file in the site file.

```bash
(umask 077; python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$HOME/rexl3-api-key")
```

```json
{"api_key_file": "/ABSOLUTE/PATH/TO/rexl3-api-key"}
```

The file must be:

- a regular file, not a link, owned by the account that runs the launcher, with no access for other accounts
  (`chmod 600`);
- one line of 16 to 512 visible ASCII characters.

| Refusal | Meaning |
| --- | --- |
| `API_KEY_FILE_MISSING` | The file does not exist |
| `UNSAFE_API_KEY_FILE` | The file is a link, or has another owner or mode; the message gives the `chmod 600` to run |
| `INVALID_API_KEY_FILE` | The file is too large, or is not one line of 16 to 512 visible ASCII characters |

`start` then prints `API_KEY_REQUIRED` with the path of the key file. Clients send the key as a bearer token:

```bash
curl -s http://127.0.0.1:$PORT/v1/models -H "Authorization: Bearer $(cat "$HOME/rexl3-api-key")"
```

OpenAI-compatible clients send this header when you give them the key as their API key. A request without the key, or
with a wrong one, gets HTTP 401 with `"code": "invalid_api_key"`. The health routes (`/health/live`, `/health`,
`/health/ready`, `/v1/health`) stay open for `GET` and `HEAD`.

The key is never put on a command line or in the launcher's state, logs or reports. `status`, `diagnostics` and
`print-command` show only `"api_key": "configured"` or `"none"`. To stop using a key, remove the field and start again.
To change the key, replace the file while the server is stopped.

## Reach the server from another machine

A single-node server listens on loopback only. To use it from another machine, open an SSH tunnel from that machine:

```bash
ssh -N -L 8000:127.0.0.1:<port> <user>@<gb10-host>
curl -s http://localhost:8000/v1/models
```

A loopback server checks the `Host` of each request. It answers a request addressed to an IP address, `localhost`, or
the machine's own host name (with or without `.local`); any other `Host` gets HTTP 403. A reverse proxy in front of the
server must therefore forward one of those as the `Host`. The server has no TLS; a proxy that serves other machines
should terminate TLS itself. See the security page.

## Memory and the prefix cache

Each profile pins its memory and cache options in its command: `print-command` shows them in `argv`, and a site file
cannot change them. When you run `rexl3-serve` yourself, for example on a pack you quantized, two options matter:

- `--kv-tokens N` is the KV cache planned across all slots. Without the flag it is one full context, which the slots
  share; `--slots` x `--max-model-len` gives every slot a full context. Qwen3.8-Flash-Next, CYBER-FROST 3.8,
  Qwen4-35B-A3B, MiniCPM-V-4.7 and Nemotron-3.5 refuse a larger value by name, except with `--prefix-cache pool`,
  where a larger pool remembers more conversations. DeepSeek-V4.1, Inkling-2, LFM3 and NemoChonk give every slot a
  full context and refuse the flag.
- `--prefix-cache pool` keeps prefix-cache entries in the KV pool's idle pages instead of memory of their own, so a
  window that fits once but not twice still has a cache. An entry lasts until a request needs its pages. Qwen3.8-27B,
  Qwen3.8-Flash-Next, CYBER-FROST 3.8, Qwen4-35B-A3B, MiniCPM-V-4.7, Nemotron-3.5, NemoChonk, LFM3 and MiniCPM5 take it at any slot count;
  GLM-5.3-Flash and RED-SNOW-5.3-Flash at `--slots 1` only. Ling-3.1, DeepSeek-V4.1 and Inkling-2 refuse it with
  `--prefix-cache pool: the <family> family keeps its prefix cache in a region of its own`. It takes no size, so
  `--prefix-cache-mib` beside it is refused.

The [memory planning page](../technical/memory-planning.md) lists every flag of the plan and how to read it in the boot
log.

## Keep it running

`start` runs in the foreground, and stops the server when its terminal closes. To keep a server running after you log
out:

```bash
tmux new -s rexl3
./launch.sh --yes start                 # inside tmux; detach with Ctrl-b d
```

You can also run `./launch.sh --yes start` under your own service manager. It must keep the command in the foreground and stop
it with `SIGTERM`; the launcher then stops the server it started. Use the same bundle, profile and site file for
`status`, `logs` and `stop` as for `start`.
