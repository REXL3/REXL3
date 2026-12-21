## Bug fixes

- Two release-tooling tests that check the release-notes fragment parser no longer fail once a release cut has
  emptied `changes/unreleased/`. Each now parses a pinned copy of the fragment it checked before, so `verify` on pull
  requests to `main` passes again after a release.
