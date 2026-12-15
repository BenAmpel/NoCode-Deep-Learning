"""MkDocs hooks: serve the root TUTORIAL.md as the site's tutorial page.

TUTORIAL.md lives at the repository root so it reads well on GitHub, where it
links its pictures as docs/img/tutorial/... and other root files by name.
MkDocs only builds files inside docs/, so this hook adds TUTORIAL.md as a
generated page (tutorial.md) and rewrites its links for the site:

- docs/... becomes a path inside the site;
- any other relative link (README.md, SETUP.md) becomes a GitHub link.

Course pages link the tutorial as ../../TUTORIAL.md for GitHub. On the site
those links point to ../tutorial.md instead.
"""
from __future__ import annotations

import re
from pathlib import Path

from mkdocs.structure.files import File

REPO_BLOB = "https://github.com/BenAmpel/NoCode-Deep-Learning/blob/main/"
LINK_RE = re.compile(r"(\]\()([^)\s]+)(\))")


def _rewrite_root_links(markdown: str) -> str:
    def fix(match: re.Match) -> str:
        target = match.group(2)
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match.group(0)
        if target.startswith("docs/"):
            target = target[len("docs/"):]
        else:
            target = REPO_BLOB + target
        return f"{match.group(1)}{target}{match.group(3)}"

    return LINK_RE.sub(fix, markdown)


def on_files(files, config):
    root = Path(config["config_file_path"]).parent
    source = (root / "TUTORIAL.md").read_text(encoding="utf-8")
    files.append(File.generated(config, "tutorial.md", content=_rewrite_root_links(source)))
    return files


def on_page_markdown(markdown, page, config, files):
    if page.file.src_uri.startswith("course/"):
        markdown = markdown.replace("](../../TUTORIAL.md", "](../tutorial.md")
    return markdown
