"""Regenerate the screenshots in docs/img/tutorial/ from the running app.

The script starts the app on a local port, drives it with a headless
Chromium (Playwright), loads each built-in tutorial dataset, trains the Iris
tutorial, and saves one PNG per tutorial figure.

    python -m pip install playwright
    python -m playwright install chromium
    python scripts/capture_tutorial_screenshots.py

Options:
    --out DIR       where to write the PNGs (default docs/img/tutorial)
    --only NAMES    comma-separated shot names, for a quick retake
    --port N        port for the app (default 7899)

Two details keep the images stable and free of machine details:

- Absolute paths of this checkout are shown as "NoCode-Deep-Learning/..."
  and the hardware card on the home screen is masked.
- Run timestamps are shown as one fixed time, and a PNG is only rewritten
  when more than 0.02% of its pixels changed clearly, so a rerun with no UI
  change does not produce a diff.

The app's saved workspace mode (outputs/project_state.json) is restored when
the script ends.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATE_FILE = ROOT / "outputs" / "project_state.json"
VIEWPORT = {"width": 1440, "height": 900}
TRAIN_TIMEOUT_MS = 15 * 60 * 1000
LOAD_TIMEOUT_MS = 10 * 60 * 1000

# The image, text, audio, time-series and video tutorials only need a preview.
PREVIEW_MODALITIES = ["image", "text", "audio", "timeseries", "video"]


# ── App process ──────────────────────────────────────────────────────────────

def start_app(port: int) -> subprocess.Popen:
    env = {**os.environ, "GRADIO_ANALYTICS_ENABLED": "False", "PYTHONUNBUFFERED": "1"}
    code = f"from app import launch_app; launch_app(inbrowser=False, server_port={port})"
    log = open(ROOT / "outputs" / "screenshot_app.log", "w", encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + 300
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"The app exited early. See {log.name}.")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).status == 200:
                return proc
        except OSError:
            time.sleep(2)
    proc.terminate()
    raise SystemExit("The app did not answer within 5 minutes.")


# ── Page helpers ─────────────────────────────────────────────────────────────

SANITIZE_JS = r"""
(root) => {
  // Local paths become "NoCode-Deep-Learning/...", and run timestamps (bundle
  // folder suffixes and history dates) become one fixed time, so reruns match.
  const swap = (s) => s.split(root).join('NoCode-Deep-Learning')
    .replace(/_\d{8}_\d{6}/g, '_20260101_120000')
    .replace(/\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?/g, '2026-01-01 12:00');
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const swapped = swap(node.nodeValue);
    if (swapped !== node.nodeValue) node.nodeValue = swapped;
  }
  for (const el of document.querySelectorAll('input, textarea')) {
    if (el.value && swap(el.value) !== el.value) el.value = swap(el.value);
  }
}
"""


def sanitize(page) -> None:
    page.evaluate(SANITIZE_JS, str(ROOT))
    # Stop rather than publish a path from this machine.
    home = str(Path.home())
    if home in page.inner_text("body") or page.evaluate(
            "(h) => [...document.querySelectorAll('input, textarea')].some(e => e.value.includes(h))", home):
        raise RuntimeError(f"The page still shows a path under {home}. Extend SANITIZE_JS before taking pictures.")
    # Pop-up notices (toasts) and the keyboard skip link come and go with
    # timing and focus, so keep them out of the pictures.
    page.add_style_tag(content=".toast-wrap, .studio-skip-link { display: none !important; }")


def open_tab(page, name: str) -> None:
    bar = page.locator("#studio-main-content > .tab-wrapper")
    tab = bar.get_by_role("tab", name=name, exact=True)
    if tab.count() and tab.first.is_visible():
        tab.first.click()
    else:
        # Tabs that do not fit sit behind the "More tabs" button at the end of the bar.
        bar.get_by_role("button", name="More tabs").click()
        bar.locator("button:visible", has_text=name).last.click()
    page.wait_for_timeout(600)


def choose(page, label: str, value: str) -> None:
    box = page.get_by_label(label, exact=True)
    box.click()
    # The selected option reads "✓ value", so match the value at the end.
    page.get_by_role("option", name=re.compile(rf"(^|\s){re.escape(value)}$")).click()
    page.wait_for_timeout(400)


def wait_for_text(page, selector_fn, *, absent: str | None = None, present: str | None = None, timeout: int) -> None:
    deadline = time.time() + timeout / 1000
    while time.time() < deadline:
        text = selector_fn()
        if (absent is None or absent not in text) and (present is None or present in text) and text.strip():
            return
        page.wait_for_timeout(1000)
    raise TimeoutError(f"Timed out waiting for text (absent={absent!r}, present={present!r})")


def summary_text(page) -> str:
    return page.get_by_label("Dataset summary", exact=True).input_value()


def load_tutorial(page, modality: str) -> None:
    """Load a built-in tutorial, then preview it, as the tutorial tells students to."""
    data_path = page.get_by_role("textbox", name=re.compile("^Data path"))
    old_path = data_path.input_value()
    old_summary = summary_text(page)
    choose(page, "Tutorial modality", modality)
    page.get_by_role("button", name="✨ Load Tutorial").click()
    # The first load downloads or generates the dataset, then fills Data path.
    wait_for_text(page, lambda: data_path.input_value() if data_path.input_value() != old_path else "",
                  timeout=LOAD_TIMEOUT_MS)
    # Load Tutorial previews the new dataset itself; wait for that summary.
    wait_for_text(page, lambda: summary_text(page) if summary_text(page) != old_summary else "",
                  timeout=LOAD_TIMEOUT_MS)
    page.wait_for_timeout(2000)
    # Click Preview anyway, as the tutorial tells students to. It shows the
    # same summary, so wait for the app to go quiet rather than for a change.
    open_tab(page, "🗂 Data")
    page.get_by_role("button", name="🔍 Preview Dataset").click()
    page.wait_for_timeout(1000)
    page.locator(".progress-text, .eta-bar").first.wait_for(state="hidden", timeout=LOAD_TIMEOUT_MS)
    page.wait_for_timeout(2500)


# ── Saving ───────────────────────────────────────────────────────────────────

def changed_enough(old: Path, new: Path, threshold: float = 0.0002) -> bool:
    """True when more than ``threshold`` of the pixels differ clearly.

    0.02% of the largest picture is about 800 pixels, less than one renamed
    button, so a label change always counts. Anti-aliasing noise does not.
    """
    if not old.is_file():
        return True
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return old.read_bytes() != new.read_bytes()
    a, b = Image.open(old).convert("RGB"), Image.open(new).convert("RGB")
    if a.size != b.size:
        return True
    diff = ImageChops.difference(a, b).convert("L").point(lambda v: 255 if v > 16 else 0)
    changed = diff.histogram()[255]
    return changed / (a.size[0] * a.size[1]) > threshold


class Shooter:
    def __init__(self, out: Path, only: set[str] | None):
        self.out = out
        self.only = only
        self.tmp = Path(tempfile.mkdtemp(prefix="nocode-shots-"))
        self.written: list[str] = []
        self.kept: list[str] = []

    def wanted(self, name: str) -> bool:
        return self.only is None or name in self.only

    def shoot(self, page, name: str, locator=None, *, mask=None, full_page: bool = False) -> None:
        if not self.wanted(name):
            return
        sanitize(page)
        page.wait_for_timeout(300)
        tmp = self.tmp / f"{name}.png"
        if locator is None:
            page.screenshot(path=str(tmp), full_page=full_page, mask=mask or [], mask_color="#e7efe9")
        else:
            locator.screenshot(path=str(tmp), mask=mask or [], mask_color="#e7efe9")
        dest = self.out / f"{name}.png"
        if changed_enough(dest, tmp):
            shutil.copyfile(tmp, dest)
            self.written.append(name)
        else:
            self.kept.append(name)
        print(f"  {name}.png {'updated' if name in self.written else 'unchanged'}", flush=True)


# ── The tour ─────────────────────────────────────────────────────────────────

def run_tour(page, shots: Shooter) -> None:
    main = page.locator("#studio-main-content")
    page.get_by_role("tab", name="🗂 Data").wait_for(timeout=120000)
    page.wait_for_timeout(1500)

    # Guided is the default workspace mode. Click it so a saved mode on this
    # machine does not change what the screenshots show.
    page.get_by_label("Guided", exact=True).check()
    page.wait_for_timeout(800)

    hero_card = page.locator(".studio-hero__meta-card").nth(1)
    tutorial_card = page.get_by_role("button", name="✨ Load Tutorial").locator("xpath=ancestor::div[contains(@class,'studio-card')][1]")
    top = tutorial_card.bounding_box()
    if shots.wanted("home"):
        page.set_viewport_size({"width": VIEWPORT["width"], "height": int(top["y"] + top["height"] + 24)})
        shots.shoot(page, "home", mask=[hero_card])
        page.set_viewport_size(VIEWPORT)

    for modality in PREVIEW_MODALITIES:
        name = f"data-{modality}"
        if not shots.wanted(name):
            continue
        print(f"Loading the {modality} tutorial", flush=True)
        load_tutorial(page, modality)
        open_tab(page, "🗂 Data")
        shots.shoot(page, name, main)

    # The Iris tutorial carries the rest of the tour: it trains in seconds on a
    # CPU.
    print("Loading the tabular tutorial", flush=True)
    load_tutorial(page, "tabular")
    shots.shoot(page, "tutorial-loaded", tutorial_card)
    open_tab(page, "🗂 Data")
    shots.shoot(page, "data-tabular", main)

    open_tab(page, "🧠 Model")
    page.get_by_role("button", name="✨ Get Guided Recommendations").click()
    page.wait_for_timeout(4000)
    shots.shoot(page, "model-tab", main)

    open_tab(page, "🚀 Train")
    print("Training the Iris tutorial", flush=True)
    page.get_by_role("button", name="▶ Train & Export").click()
    # The run is done when the training log reports the saved bundle.
    log_box = page.get_by_label("Training log", exact=True).first
    deadline = time.time() + TRAIN_TIMEOUT_MS / 1000
    while "Bundle saved to" not in log_box.input_value():
        if time.time() > deadline:
            raise TimeoutError("Training did not finish in time.")
        errors = page.locator(".toast-wrap").inner_text() if page.locator(".toast-wrap").count() else ""
        if "Error" in errors:
            raise RuntimeError(f"Training failed: {errors.strip()[:300]}")
        page.wait_for_timeout(2000)
    page.wait_for_timeout(4000)
    shots.shoot(page, "train-tab", main)

    open_tab(page, "📊 Evaluate")
    page.wait_for_timeout(1500)
    shots.shoot(page, "evaluate-tab", main)
    threshold_card = page.get_by_label("Decision threshold (flag when P(positive) ≥ threshold)").locator(
        "xpath=ancestor::div[contains(@class,'studio-card')][1]")
    # Example dollar values, so the score chart has a shape to read.
    for label, value in (("Value per caught positive ($)", "100"), ("Cost per false alarm ($)", "20"),
                         ("Cost per missed positive ($)", "50")):
        box = page.get_by_label(label, exact=True)
        box.fill(value)
        box.press("Tab")
        page.wait_for_timeout(700)
    page.get_by_role("button", name="Use best threshold").click()
    page.wait_for_timeout(2500)
    shots.shoot(page, "threshold-cost", threshold_card)

    open_tab(page, "📈 Dashboard")
    page.wait_for_timeout(1500)
    shots.shoot(page, "dashboard-tab", main)

    open_tab(page, "🧪 Try Your Model")
    page.get_by_role("tab", name="📊 Tabular", exact=True).click()
    page.wait_for_timeout(600)
    page.get_by_role("button", name="✨ Use detected sample").click()
    page.wait_for_timeout(1500)
    page.locator("#studio-main-content").get_by_role("button", name="🔮 Predict").locator("visible=true").first.click()
    page.wait_for_timeout(4000)
    shots.shoot(page, "try-your-model", main)

    page.get_by_role("tab", name="📁 Batch", exact=True).click()
    page.wait_for_timeout(800)
    shots.shoot(page, "batch-prediction", main)

    open_tab(page, "📦 Export & History")
    page.get_by_role("button", name="🔄 Refresh History").click()
    page.wait_for_timeout(2000)
    shots.shoot(page, "export-history", main)

    open_tab(page, "🤖 Language Model")
    shots.shoot(page, "language-model", main)

    open_tab(page, "🎯 Object Detection")
    shots.shoot(page, "object-detection", main)

    open_tab(page, "🏷️ Annotation Studio")
    shots.shoot(page, "annotation-studio", main)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "docs" / "img" / "tutorial"))
    parser.add_argument("--only", default="")
    parser.add_argument("--port", type=int, default=7899)
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs").mkdir(exist_ok=True)
    only = {n.strip() for n in args.only.split(",") if n.strip()} or None
    saved_state = STATE_FILE.read_bytes() if STATE_FILE.is_file() else None

    proc = start_app(args.port)
    shots = Shooter(out, only)
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport=VIEWPORT, color_scheme="light", device_scale_factor=1)
            page.set_default_timeout(60000)
            page.goto(f"http://127.0.0.1:{args.port}/", wait_until="domcontentloaded")
            run_tour(page, shots)
            browser.close()
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        if saved_state is not None:
            STATE_FILE.write_bytes(saved_state)
        shutil.rmtree(shots.tmp, ignore_errors=True)

    print(f"Updated {len(shots.written)} screenshot(s), {len(shots.kept)} unchanged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
