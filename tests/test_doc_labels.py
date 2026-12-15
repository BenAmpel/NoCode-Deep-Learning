"""The student docs must only quote UI labels the app really has."""
import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_doc_labels.py"
_spec = importlib.util.spec_from_file_location("check_doc_labels", _SCRIPT)
check_doc_labels = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_doc_labels)


def test_quoted_ui_labels_exist():
    assert check_doc_labels.check() == []


def test_normalize_drops_icons():
    assert check_doc_labels.normalize("▶ Train & Export") == "Train & Export"
    assert check_doc_labels.normalize("🏷️ Annotation Studio") == "Annotation Studio"


def test_unknown_label_is_reported(tmp_path, monkeypatch):
    doc = tmp_path / "TUTORIAL.md"
    doc.write_text("Click **Train & Export**, then **Launch Rocket**.\n", encoding="utf-8")
    monkeypatch.setattr(check_doc_labels, "DOC_FILES", [doc])
    monkeypatch.setattr(check_doc_labels, "ROOT", tmp_path)
    problems = check_doc_labels.check()
    assert len(problems) == 1 and "Launch Rocket" in problems[0]


def test_label_with_colon_outside_bold_is_checked(tmp_path, monkeypatch):
    doc = tmp_path / "TUTORIAL.md"
    doc.write_text("- **Image size**: ok\n- **Launch Rocket**: renamed\n- **Settings to know:** lead-in\n",
                   encoding="utf-8")
    monkeypatch.setattr(check_doc_labels, "DOC_FILES", [doc])
    monkeypatch.setattr(check_doc_labels, "ROOT", tmp_path)
    problems = check_doc_labels.check()
    assert len(problems) == 1 and "Launch Rocket" in problems[0]
