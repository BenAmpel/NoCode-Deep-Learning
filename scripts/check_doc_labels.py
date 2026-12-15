"""Fail when the student docs quote a UI label that the app no longer has.

The tutorial (TUTORIAL.md) and the course pages (docs/course/*.md) write every
UI label in bold: **Load Tutorial**, **Train & Export**, **Model architecture**.
This script collects every string literal in the app's UI code (app.py, ui/
and models/registry.py, which holds the model names) and checks that each bold
span in the docs matches one of them exactly, after both sides drop leading
icons such as emoji or "▶" and collapse whitespace.

Two kinds of bold are not labels and are skipped:

- a lead-in with its "." or ":" inside the bold (for example **Goal.** or
  **Settings to know:**);
- text inside code blocks or inline code.

So when a list item starts with a real label, put the colon outside the bold
(**Image size**:) so the label is still checked.

It also checks that every local image the docs link to exists.

Run it from the repository root:

    python scripts/check_doc_labels.py

It only uses the standard library, so it does not import gradio or torch.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Where UI labels live.
CODE_SOURCES = [ROOT / "app.py", ROOT / "models" / "registry.py", *sorted((ROOT / "ui").rglob("*.py"))]

# Which docs quote them.
DOC_FILES = [ROOT / "TUTORIAL.md", *sorted((ROOT / "docs" / "course").glob("*.md"))]

BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
FENCE_RE = re.compile(r"^(```|~~~)")
INLINE_CODE_RE = re.compile(r"`[^`]*`")


def normalize(text: str) -> str:
    """Drop leading icons and punctuation, collapse whitespace."""
    text = " ".join(text.split())
    # Strip leading characters that are not letters, digits or an opening
    # bracket (emoji, variation selectors, arrows like ▶ and ⏹).
    i = 0
    while i < len(text):
        ch = text[i]
        if ch.isalnum() or ch in "($":
            break
        i += 1
    return text[i:].strip()


def code_strings() -> set[str]:
    """Every string literal (and f-string fragment) in the UI code, normalized."""
    found: set[str] = set()
    for path in CODE_SOURCES:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                value = node.value
                found.add(normalize(value))
                # Labels inside Markdown strings, e.g. "Click **Load Tutorial**".
                for inner in BOLD_RE.findall(value):
                    found.add(normalize(inner))
    found.discard("")
    return found


def doc_lines(path: Path):
    """Yield (line number, text) for prose lines, skipping code blocks and inline code."""
    in_fence = False
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if FENCE_RE.match(line.strip()):
            in_fence = not in_fence
            continue
        if not in_fence:
            yield number, INLINE_CODE_RE.sub("", line)


def is_lead_in(span: str) -> bool:
    return span.rstrip().endswith((".", ":"))


def check() -> list[str]:
    labels = code_strings()
    problems: list[str] = []
    checked = 0
    for path in DOC_FILES:
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT).as_posix()
        for number, line in doc_lines(path):
            for span in BOLD_RE.findall(line):
                if is_lead_in(span):
                    continue
                checked += 1
                if normalize(span) not in labels:
                    problems.append(f"{rel}:{number}: UI label not found in the app code: **{span}**")
            for target in IMAGE_RE.findall(line):
                if "://" in target:
                    continue
                image = (path.parent / target.split("#")[0]).resolve()
                if not image.is_file():
                    problems.append(f"{rel}:{number}: image not found: {target}")
    if checked == 0:
        problems.append("No bold UI labels found in the docs. Is the checker reading the right files?")
    print(f"Checked {checked} quoted UI labels in {sum(p.is_file() for p in DOC_FILES)} files.")
    return problems


def main() -> int:
    problems = check()
    for problem in problems:
        print(problem)
    if problems:
        print(
            f"\n{len(problems)} problem(s). If you renamed a control in ui/, update the docs to match. "
            "If the bold text is not a UI label, end it with '.' or ':' or remove the bold."
        )
        return 1
    print("All quoted UI labels exist in the app code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
