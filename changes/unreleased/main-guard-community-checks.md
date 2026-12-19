## New features and improvements

- Pull requests to `main` now also need `community-import-only` and `license/cla` to pass. The committed copy of the
  `main-guard` ruleset lists them beside `verify`, `pr-rules`, `model-completeness` and `local-validation`. Outside
  engine source changes are therefore imported into the development repository rather than merged here, and no
  pull request merges before its author has signed the contributor licence agreement.
