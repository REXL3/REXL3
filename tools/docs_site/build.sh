#!/usr/bin/env bash
# Build the documentation site into OUT (default: site/ at the repository root) with the pinned, hash-checked tools.
#   tools/docs_site/build.sh [OUT]
# The tools are installed into a private virtual environment under ${XDG_CACHE_HOME:-~/.cache}/rexl3-docs-site, keyed by
# the requirements file's hash; the build is strict (any broken link, missing anchor or nav problem fails it).
# REXL3_DOCS_FORBID_PENDING=1 (at a release cut) also fails on any page that still holds a pending section.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
OUT=${1:-$ROOT/site}
REQ=$ROOT/tools/docs_site/requirements.txt
KEY=$(sha256sum "$REQ" | cut -c1-16)
VENV=${XDG_CACHE_HOME:-$HOME/.cache}/rexl3-docs-site/$KEY
if [ ! -x "$VENV/bin/mkdocs" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --quiet --require-hashes --no-deps -r "$REQ"
  "$VENV/bin/python" -m pip check
fi
cd "$ROOT"
NO_MKDOCS_2_WARNING=1 "$VENV/bin/mkdocs" build --strict --site-dir "$OUT"
for f in llms.txt llms-full.txt index.md; do
  [ -s "$OUT/$f" ] || { printf 'DOCS_SITE_INCOMPLETE: %s is missing or empty\n' "$f" >&2; exit 1; }
done
missing=$(grep -ohE '(href|src)="?[^" >]*assets/[^" >]+' "$OUT/index.html" | sed -E 's/^(href|src)="?//' | sort -u | while read -r f; do
  [ -s "$OUT/$f" ] || printf ' %s' "$f"; done)
[ -z "$missing" ] && ls "$OUT"/assets/stylesheets/main.*.css "$OUT"/assets/javascripts/bundle.*.js >/dev/null ||
  { printf 'DOCS_SITE_INCOMPLETE: the theme files are missing:%s\n' "$missing" >&2; exit 1; }
printf 'DOCS_SITE_BUILT: %s\n' "$OUT"
