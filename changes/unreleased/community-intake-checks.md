## New features and improvements

- Pull requests from outside contributors get an intake check (`community-intake`): title, branch, template, a linked
  issue for large changes, maintainer-only paths, the no-ported-code attestation, licence headers and third-party
  notices, no edits to existing tests or fixtures, and an optional GPU receipt bound to the head commit. Size and
  scope labels are applied, and changes to build scripts, procedural macros or dependencies are flagged for a
  maintainer to read first. It runs from the protected base and never runs the pull request's code. The contributor
  licence agreement is not part of it: the CLA bot reports it as its own check (`license/cla`), which updates when
  the contributor signs.
- A separate check, `community-import-only`, fails by design on any outside pull request that changes engine source:
  engine source from outside is imported into the development repository and closed here as imported, never merged
  here. Maintainers' engine source updates and outside docs or tools changes pass it.
- The intake check enforces the limit of 3 open pull requests per outside author. Trusted testers hold the contributor
  role: they are outside collaborators on this repository with the Triage role (GitHub reports them as `COLLABORATOR`).
  They are exempt from that limit and from the linked issue rule for large changes. Every other repository rule still
  applies to them, including the CLA (`license/cla`), the intake and static checks, import-only for engine source
  and maintainer review.
