"""MkDocs hooks for the REXL3 documentation site (mkdocs.yml `hooks:`). Standard library and MkDocs only.

Four things are added to the built site, all derived from the page sources, in a fixed order, with no timestamps:

1. A Markdown twin of every page at a predictable URL: the page's URL without its trailing slash plus `.md`
   (`user/install/` -> `user/install.md`; the home page -> `index.md`). The twin is the page's source text as written.
2. `llms.txt` at the site root: the site title, its description, then one line per page, grouped by top folder, each
   linking to the page's Markdown twin with the page's first sentence as its description.
3. `AGENTS.md` at the site root: the source of the agent guide (docs/user/for-agents.md), when the site has one.
4. `llms-full.txt` at the site root: the home page and every user page, concatenated in navigation order, each
   preceded by a line naming its twin's URL.

Links in llms.txt and llms-full.txt are absolute: the site URL, then REXL3_DOCS_VERSION and a slash when that is set
(the versioned deploy sets it to the release tag, so the files stay correct when copied to the site root).

A relative link to a file under docs/ that the site does not publish (a maintainer record) fails the build: MkDocs itself
reports such a link only at INFO level, and on the site it would be a broken link.

At a release cut, set REXL3_DOCS_FORBID_PENDING=1: the build then fails on any page that still holds a
`<!-- PENDING: <slug> -->` marker, so no pending section is published by accident.
"""
from __future__ import annotations

import os
import posixpath
import re
from pathlib import Path

try:
    from mkdocs.exceptions import PluginError
except ImportError:  # the unit tests run without MkDocs installed
    PluginError = RuntimeError

PENDING = re.compile(r"<!--\s*PENDING:\s*([a-z0-9-]+)\s*-->")
GROUPS = (("", "Start"), ("user/", "User guide"), ("technical/", "Technical"), ("reference/", "Reference"))
FULL_PREFIXES = ("", "user/")
AGENT_GUIDE = "user/for-agents.md"

LINK = re.compile(r"\]\(\s*<?([^)\s>]+)>?")
_published: set[str] = set()
_pages: dict[str, dict] = {}
_order: list[str] = []


def twin_path(url: str) -> str:
    """The site-relative path of a page's Markdown twin."""
    url = url.strip("/")
    return (url or "index") + ".md"


def site_base(config) -> str:
    """The absolute URL the twins are linked from: the site URL, plus the deployed version when one is set."""
    base = (config.get("site_url") or "").rstrip("/") + "/"
    version = os.environ.get("REXL3_DOCS_VERSION", "").strip("/")
    if version and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version):
        raise PluginError("REXL3_DOCS_VERSION must be a plain version name such as v0.1.4")
    return base + (version + "/" if version else "")


def first_sentence(markdown: str) -> str:
    """The first sentence of the first prose paragraph (not a heading, list, table, quote, comment or code)."""
    in_fence = False
    for block in re.split(r"\n\s*\n", markdown):
        text = block.strip()
        if text.startswith(("```", "~~~")):
            in_fence = text.count("```") % 2 == 1 or text.count("~~~") % 2 == 1
            continue
        if in_fence or not text or text[0] in "#|>-*<!" or re.match(r"\d+\.", text):
            continue
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", " ".join(text.split()))
        match = re.match(r"(.+?[.!?])(\s|$)", text)
        return (match.group(1) if match else text)[:200]
    return ""


def on_pre_build(config, **kwargs):
    _pages.clear()
    _order.clear()


def on_files(files, config, **kwargs):
    _published.clear()
    _published.update(f.src_uri for f in files if not getattr(f, "inclusion", None) or f.inclusion.is_included())
    return files


def unpublished_links(uri: str, markdown: str, published: set[str]) -> list[str]:
    """Relative links in a page that point at a .md file the site does not publish."""
    bad, fence = [], False
    for line in markdown.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
            continue
        if fence:
            continue
        for target in LINK.findall(re.sub(r"`[^`]*`", "", line)):
            if re.match(r"^[a-z][a-z0-9+.-]*:|^#|^/", target):
                continue
            path = target.split("#")[0].split("?")[0]
            if not path.endswith(".md"):
                continue
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(uri), path))
            if resolved not in published:
                bad.append(target)
    return bad


def on_nav(nav, config, files, **kwargs):
    _order[:] = [page.file.src_uri for page in nav.pages]
    return nav


def on_page_markdown(markdown, page, config, files, **kwargs):
    if _published:
        bad = unpublished_links(page.file.src_uri, markdown, _published)
        if bad:
            raise PluginError(page.file.src_uri + ": links to files the site does not publish: " + ", ".join(bad)
                              + " (link the public repository's copy, or name the document without a link)")
    found = PENDING.findall(markdown)
    if found and os.environ.get("REXL3_DOCS_FORBID_PENDING") == "1":
        raise PluginError(page.file.src_uri + ": pending sections remain: " + ", ".join(sorted(set(found))))
    _pages[page.file.src_uri] = {"title": page.title or page.file.src_uri, "url": page.url, "source": markdown,
                                 "summary": first_sentence(markdown), "pending": sorted(set(found))}
    return markdown


def _ordered() -> list[str]:
    seen = [uri for uri in _order if uri in _pages]
    return seen + sorted(uri for uri in _pages if uri not in seen)


def on_post_build(config, **kwargs):
    site = Path(config["site_dir"])
    base = site_base(config)
    order = _ordered()
    for uri in order:
        page = _pages[uri]
        target = site / twin_path(page["url"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page["source"], encoding="utf-8")

    lines = ["# " + config["site_name"], "", "> " + (config.get("site_description") or ""), ""]
    for prefix, heading in GROUPS:
        members = [uri for uri in order if _group(uri) == prefix]
        if not members:
            continue
        lines += ["## " + heading, ""]
        for uri in members:
            page = _pages[uri]
            line = "- [" + page["title"] + "](" + base + twin_path(page["url"]) + ")"
            if page["summary"]:
                line += ": " + page["summary"]
            lines.append(line)
        lines.append("")
    (site / "llms.txt").write_text("\n".join(lines), encoding="utf-8")
    if AGENT_GUIDE in _pages:
        (site / "AGENTS.md").write_text(_pages[AGENT_GUIDE]["source"], encoding="utf-8")

    full = []
    for uri in order:
        if _group(uri) not in FULL_PREFIXES:
            continue
        page = _pages[uri]
        full += ["<!-- source: " + base + twin_path(page["url"]) + " -->", page["source"].rstrip("\n"), ""]
    (site / "llms-full.txt").write_text("\n".join(full), encoding="utf-8")


def _group(uri: str) -> str:
    for prefix, _ in GROUPS[1:]:
        if uri.startswith(prefix):
            return prefix
    return ""
