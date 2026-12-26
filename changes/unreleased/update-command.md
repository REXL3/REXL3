## New features and improvements

- One command now updates REXL3: `rexl3-update.sh check` shows what is new, `install latest` or `install v<X.Y.Z>` stays
  on releases, and `install main` brings tested fixes and new models before the next release. It holds every model, never
  stops a running server, goes back to any installed version, and downloads weights only when a pack changes. The README
  section "Stay up to date" has the steps (#260).
