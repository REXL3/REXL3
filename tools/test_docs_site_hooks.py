"""Tests for tools/docs_site/hooks.py, the documentation site's build hooks. Runs without MkDocs installed."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location("docs_site_hooks", Path(__file__).resolve().parent / "docs_site" / "hooks.py")
hooks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hooks)


def page(uri, url, title):
    return SimpleNamespace(file=SimpleNamespace(src_uri=uri), url=url, title=title)


class Helpers(unittest.TestCase):
    def test_twin_path(self):
        self.assertEqual(hooks.twin_path(""), "index.md")
        self.assertEqual(hooks.twin_path("user/install/"), "user/install.md")
        self.assertEqual(hooks.twin_path("user/api/index/"), "user/api/index.md")

    def test_site_base_adds_the_deployed_version(self):
        config = {"site_url": "https://example.org/x"}
        old = os.environ.pop("REXL3_DOCS_VERSION", None)
        try:
            self.assertEqual(hooks.site_base(config), "https://example.org/x/")
            os.environ["REXL3_DOCS_VERSION"] = "v0.1.4"
            self.assertEqual(hooks.site_base(config), "https://example.org/x/v0.1.4/")
            os.environ["REXL3_DOCS_VERSION"] = "../x"
            with self.assertRaises(hooks.PluginError):
                hooks.site_base(config)
        finally:
            os.environ.pop("REXL3_DOCS_VERSION", None)
            if old is not None:
                os.environ["REXL3_DOCS_VERSION"] = old

    def test_links_to_unpublished_files_are_found(self):
        published = {"user/a.md", "user/api/b.md", "index.md"}
        text = ("[ok](api/b.md#x) [home](../index.md) [web](https://x.org/y.md) [rec](../PROMOTION.md)\n"
                "`[code](../X.md)`\n```\n[fenced](../Y.md)\n```\n[root](../../SECURITY.md)\n")
        self.assertEqual(hooks.unpublished_links("user/a.md", text, published), ["../PROMOTION.md", "../../SECURITY.md"])

    def test_first_sentence_skips_headings_tables_comments_and_code(self):
        text = "# Title\n\n<!-- PENDING: x -->\n\n```bash\nls\n```\n\n| a |\n| - |\n\nThe [first](a.md) one. The second.\n"
        self.assertEqual(hooks.first_sentence(text), "The first one.")
        self.assertEqual(hooks.first_sentence("# Only a heading\n"), "")


class Build(unittest.TestCase):
    def build(self, pages, forbid=False):
        config = {"site_name": "REXL3", "site_description": "d", "site_url": "https://example.org/x/"}
        hooks.on_pre_build(config)
        nav = SimpleNamespace(pages=[p for p, _ in pages])
        hooks.on_nav(nav, config, None)
        old = os.environ.pop("REXL3_DOCS_FORBID_PENDING", None)
        if forbid:
            os.environ["REXL3_DOCS_FORBID_PENDING"] = "1"
        try:
            for p, text in pages:
                hooks.on_page_markdown(text, p, config, None)
        finally:
            os.environ.pop("REXL3_DOCS_FORBID_PENDING", None)
            if old is not None:
                os.environ["REXL3_DOCS_FORBID_PENDING"] = old
        with tempfile.TemporaryDirectory() as site:
            config["site_dir"] = site
            hooks.on_post_build(config)
            return {str(p.relative_to(site)): p.read_text() for p in Path(site).rglob("*") if p.is_file()}

    PAGES = [
        (page("index.md", "", "Home"), "# Home\n\nStart here.\n"),
        (page("user/quick-start.md", "user/quick-start/", "Quick start"), "# Quick start\n\nRun it.\n"),
        (page("technical/arch.md", "technical/arch/", "Architecture"), "# Architecture\n\nHow it works.\n"),
    ]

    def test_twins_llms_and_full_text(self):
        out = self.build(self.PAGES)
        self.assertEqual(out["user/quick-start.md"], "# Quick start\n\nRun it.\n")
        self.assertEqual(out["index.md"], "# Home\n\nStart here.\n")
        self.assertIn("- [Quick start](https://example.org/x/user/quick-start.md): Run it.", out["llms.txt"])
        self.assertIn("## Technical", out["llms.txt"])
        self.assertIn("Run it.", out["llms-full.txt"])
        self.assertNotIn("How it works.", out["llms-full.txt"], "only the home page and user pages are in the full text")

    def test_agent_guide_is_served_at_the_root(self):
        pages = self.PAGES + [(page("user/for-agents.md", "user/for-agents/", "For agents"), "# For agents\n\nRules.\n")]
        self.assertEqual(self.build(pages)["AGENTS.md"], "# For agents\n\nRules.\n")
        self.assertNotIn("AGENTS.md", self.build(self.PAGES))

    def test_output_is_deterministic(self):
        self.assertEqual(self.build(self.PAGES), self.build(self.PAGES))

    def test_pending_marker_fails_only_when_forbidden(self):
        pages = [(page("user/a.md", "user/a/", "A"), "# A\n\n<!-- PENDING: guided-flow -->\n\nText.\n")]
        self.build(pages)
        with self.assertRaises(hooks.PluginError) as caught:
            self.build(pages, forbid=True)
        self.assertIn("guided-flow", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
