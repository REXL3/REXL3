## New features and improvements

- Pull requests that change the engine source are built and CPU-tested on a GitHub-hosted runner (`community-cpu`):
  `cargo fmt`, `clippy` and the CPU workspace tests, with no secrets and a read-only token. The toolchain, build
  settings and every existing test and fixture come from the protected base, so a pull request cannot replace the
  tests and fixtures it is judged by. Its code is tested merged into the current base.
- Tests that assert a wall-clock bound, or read a binary fixture the public tree leaves out, are skipped in that check
  (`tools/community_cpu_skips.txt`); they still run with every other engine test on maintainer hardware. The two
  absent fixtures the source includes at compile time get empty stand-ins so the code builds
  (`tools/community_cpu_absent_fixtures.txt`). Clippy findings are reported as warnings; the lint step fails only when
  the code does not compile.
