## Fixes

- `verify` and `model-completeness` now run on pull requests from forks. The pinned checkout action refuses a fork's
  head in a `pull_request_target` workflow unless the workflow opts in, so both required checks failed at checkout on
  every outside pull request. They opt in on the candidate checkout only, where the head is read as data and never run.
- `community-intake-labels` now applies labels when the intake check fails, and a failed `verify` prints its error
  line. Both steps captured the exit status after a failing command, which the step shell never reached.
