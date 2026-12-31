# Reproducible builds

One engine commit builds to the same binaries, byte for byte, on any matching machine, in any directory, for any user,
from an empty target directory or an old one. Every release names the commit its binaries were built from and publishes
that commit's source, so anyone can rebuild a released binary and compare hashes.

## Rebuild a released binary

1. Download the release's engine source archive, `rexl3-engine-source-<version>-<commit>.tar.gz`, and check its SHA-256
   against `engine_source_asset.sha256` in any approval of that release (reading a receipt shows how).
2. Extract it into a fresh directory outside any Git checkout. `SOURCE_BUILD.md` inside it names the commit, the Git tree
   and the Rust toolchain.
3. Provide the build tools that file lists: the pinned Rust toolchain, a C and C++ compiler, the linker and `ar`, the
   CUDA 13.0 toolkit with `nvcc` for `sm_121`, and `python3` (a build helper is a small Python program). For the RoCE
   transport, also the RDMA development headers (`libibverbs-dev`).
4. Build from an empty target directory, with the commit stamped explicitly (the archive has no Git metadata):

    ```sh
    export REXL3_CUDA_ARCH=sm_121
    export REXL3_COMMIT=<the commit named in SOURCE_BUILD.md>
    export CARGO_TARGET_DIR="$PWD/target-native"
    cargo build --release --locked -p gb-server --bin rexl3-serve
    cargo build --release --locked -p gb-cluster
    "$CARGO_TARGET_DIR/release/rexl3-serve" --version
    sha256sum "$CARGO_TARGET_DIR/release/rexl3-serve" "$CARGO_TARGET_DIR/release/rexl3-cluster"
    ```

5. Check `--version`: the commit must be the one above, the CUDA architecture `sm_121`, and the kernel hash must not be
   `none`. A build without the CUDA toolkit can succeed as a CPU-only stub; that is not the released binary.
6. Compare the SHA-256 with `engine_binaries` in the approval, or with the release notes' asset list.

`SOURCE_BUILD.md` in the archive is the authority for its release: follow it where it differs from this summary.

## What must match

The commit is not the only input. Two builds produce the same files when all of these match:

| Input | Where it is fixed |
| --- | --- |
| The commit, with a clean tree (a dirty tree is stamped `-dirty`) and the same `REXL3_COMMIT` when set | Your checkout or the source archive |
| The Rust toolchain and the dependency lock | `rust-toolchain.toml`, `Cargo.lock` (`--locked`) |
| The CUDA toolkit version, the host C compiler and the linker | `nvcc --version`, `gcc --version`, `ld --version` |
| The CPU target | `.cargo/config.toml` builds for the native Arm core on aarch64, so every GB10 agrees and another Arm machine may not |
| The build profile and `REXL3_CUDA_ARCH` | The command line |

A machine that differs in one of these builds a different file. That is a real difference in the build, not noise. Align
the machine, or copy the binaries from one that is aligned.

## How build paths and times are kept out of the binary

Three things used to tie a binary to where and when it was built. Each is fixed before the compiler runs; nothing is
patched afterwards.

- **Source and Cargo paths in Rust code** (panic locations, debug information): a small compiler wrapper,
  `.cargo/rustc-remap`, maps the checkout to `/rexl3` and Cargo's home to `/cargo`.
- **Cargo paths in dependencies' C code**: dependency C code is built without debug information (`CFLAGS = "-g0"`).
- **Kernel source paths, modification times and nvcc's process id** (kernel names, device line tables): `nvcc` compiles a
  copy of the kernel sources staged at a path derived from their hash, with one fixed modification time.

A test compiles the kernel sources from two checkouts at different paths and times and requires identical object bytes;
it runs in the GB10 build gate.

## Limits

- Your own `RUSTC_WRAPPER` or `CFLAGS` override the repository's. A build with a caching wrapper works but is not
  reproducible across paths: do not build release binaries that way.
- The kernel staging directory under `/tmp` is per user. If it belongs to another user, the build warns and compiles in
  place, and the result is not reproducible across paths.
- Start the first release build from an empty target directory.
- Debuggers see `/rexl3/...` and `/cargo/...`; map them back (in gdb: `set substitute-path /rexl3 <checkout>`).

## Two-node groups

Each machine of a two-node group may build its own binaries or take a copy; the hash is the same either way. The boot
handshake compares the build of both ranks and refuses a mismatch, and the launcher checks each rank's binary against
the release's hash before starting.

## The source archive itself

The engine source archive is also reproducible: the exporter reads Git objects, not the working tree, and writes fixed
archive metadata (zero times and owners, sorted paths, fixed modes and compression). From a repository holding the commit,
the exporter's `--check` mode regenerates the archive and compares every byte. `SOURCE_IDENTITY.json` in the archive binds
each file to its Git blob, SHA-256, size and mode. Model weights and tensor fixtures are never in it.
