"""Static-contract tests for the hand-written frontend under ``web/``.

These are deliberately *not* browser tests. They pin the invariants that the
JavaScript and the Tailwind config silently depend on, so a routine markup or
stylesheet edit cannot quietly break the UI:

* asset integrity  — every local asset a page references exists on disk
* id integrity     — ids are unique per page, and every id ``main.js`` looks up
  is actually present in some page (a renamed id is a dead feature)
* theme integrity  — one light palette, no ``dark:`` utilities without a
  ``darkMode`` config (which would be inert)
* a11y integrity   — ``label[for]`` targets exist, icon-only buttons are
  labelled, and the global focus ring is not suppressed
* language options — the ``#mon-lang`` choices must be languages the detector
  actually grades, or the UI silently promises coverage that does not exist

No server, no network, no JS engine required.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from config.settings import LANG_COVERAGE_MAP

WEB = Path(__file__).resolve().parents[1] / "web"
PAGES = sorted(WEB.glob("*.html"))
MAIN_JS = WEB / "assets" / "js" / "main.js"
TAILWIND_CONFIG = WEB / "assets" / "js" / "tailwind-config.js"

# /soon is a deliberate placeholder: it ships its own copy and does not load
# main.js, so the JS-driven expectations below skip it.
SCRIPTED_PAGE_NAMES = {"index.html", "evaluator.html", "monitoring.html"}

_HTML_ID_RE = re.compile(r'\bid="([A-Za-z0-9_-]+)"')
_QUOTED_ATTR_RE = re.compile(r'\b(?:src|href)="([^"]+)"')
_LABEL_FOR_RE = re.compile(r'<label[^>]*\bfor="([A-Za-z0-9_-]+)"')
_BUTTON_RE = re.compile(r"<button\b[^>]*>(.*?)</button>", re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")
_JS_LOOKUP_RE = re.compile(
    r"""\$\("#([A-Za-z0-9_-]+)"\)|getElementById\("([A-Za-z0-9_-]+)"\)"""
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _local_asset(ref: str) -> str | None:
    """Return the on-disk relative path for a page-local reference, else None."""
    if ref.startswith(("http://", "https://", "//", "#", "mailto:", "data:", "/")):
        return None
    return ref.split("?", 1)[0].split("#", 1)[0]


def test_pages_exist() -> None:
    assert {p.name for p in PAGES} >= SCRIPTED_PAGE_NAMES


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_referenced_local_assets_exist(page: Path) -> None:
    missing = [
        ref
        for ref in _QUOTED_ATTR_RE.findall(_read(page))
        if (asset := _local_asset(ref)) and not (WEB / asset).is_file()
    ]
    assert not missing, f"{page.name} references missing local assets: {missing}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_ids_are_unique_within_page(page: Path) -> None:
    ids = _HTML_ID_RE.findall(_read(page))
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    assert not duplicates, f"{page.name} has duplicate ids: {duplicates}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_label_for_targets_exist(page: Path) -> None:
    markup = _read(page)
    ids = set(_HTML_ID_RE.findall(markup))
    dangling = sorted({t for t in _LABEL_FOR_RE.findall(markup) if t not in ids})
    assert not dangling, f"{page.name} has label[for] with no matching id: {dangling}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_icon_only_buttons_are_labelled(page: Path) -> None:
    markup = _read(page)
    unlabelled = []
    for match in _BUTTON_RE.finditer(markup):
        opening = match.group(0)[: match.group(0).index(">")]
        text = _TAG_RE.sub("", match.group(1)).strip()
        if not text and "aria-label" not in opening:
            unlabelled.append(opening[:80])
    assert not unlabelled, f"{page.name} has unlabelled icon-only buttons: {unlabelled}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_pages_opt_into_the_light_palette(page: Path) -> None:
    markup = _read(page)
    root = re.search(r"<html\b[^>]*>", markup)
    assert root is not None, f"{page.name} has no <html> element"
    assert 'class="light"' in root.group(0), f"{page.name} must declare class=\"light\""
    assert 'lang="en"' in root.group(0), f"{page.name} must declare lang=\"en\""
    assert 'class="dark"' not in root.group(0), f"{page.name} must not claim a dark theme"


def test_tailwind_config_defines_no_dark_mode() -> None:
    config = _read(TAILWIND_CONFIG)
    assert "darkMode" not in config, "a darkMode config must be paired with real dark: styling"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_no_dark_variants_without_dark_mode(page: Path) -> None:
    offenders = sorted(set(re.findall(r"\bdark:[A-Za-z0-9\-\[\]/.%]+", _read(page))))
    assert not offenders, f"{page.name} uses dark: utilities while the config has no darkMode: {offenders}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_pages_do_not_suppress_the_focus_ring(page: Path) -> None:
    markup = _read(page)
    for suppressed in ("focus:outline-none", "focus:ring-0"):
        assert suppressed not in markup, (
            f"{page.name} suppresses the global :focus-visible ring with {suppressed}"
        )


def test_pages_load_the_shared_javascript_and_config() -> None:
    for page in sorted(WEB.glob("*.html")):
        if page.name not in SCRIPTED_PAGE_NAMES:
            continue
        markup = _read(page)
        assert 'src="assets/js/tailwind-config.js"' in markup, f"{page.name} misses the palette config"
        assert 'src="assets/js/main.js"' in markup, f"{page.name} misses the shared behaviour"


def test_soon_page_is_a_standalone_placeholder() -> None:
    """soon.html deliberately ships no main.js, so nothing can overwrite its copy."""
    markup = _read(WEB / "soon.html")
    assert "assets/js/main.js" not in markup
    assert "IN_DEV" in markup


def test_every_id_main_js_looks_up_exists_somewhere() -> None:
    looked_up = {a or b for a, b in _JS_LOOKUP_RE.findall(_read(MAIN_JS))}
    assert looked_up, "expected main.js to bind at least one element id"
    declared: set[str] = set()
    for page in PAGES:
        declared |= set(_HTML_ID_RE.findall(_read(page)))
    missing = sorted(looked_up - declared)
    assert not missing, f"main.js binds ids that no page renders: {missing}"


def test_monitoring_language_options_are_graded_languages() -> None:
    markup = _read(WEB / "monitoring.html")
    select = re.search(r'<select\b[^>]*\bid="mon-lang".*?</select>', markup, re.DOTALL)
    assert select is not None, "monitoring.html must render the #mon-lang select"
    options = re.findall(r'<option\s+value="([^"]+)"', select.group(0))
    assert options, "#mon-lang must offer at least one language"
    unknown = sorted(set(options) - set(LANG_COVERAGE_MAP))
    assert not unknown, (
        f"#mon-lang offers {unknown}, which the detector does not grade "
        f"(no coverage entry -> silent 'none' penalty). Known: {sorted(LANG_COVERAGE_MAP)}"
    )


def test_monitoring_view_caption_matches_what_is_counted() -> None:
    """#claims-scanned counts /v1/stories/top rows, so the caption must say 'view'."""
    markup = _read(WEB / "monitoring.html")
    assert 'id="claims-scanned-label">STORIES_IN_VIEW' in markup
    assert "STORIES_TRACKED" not in markup


def test_health_status_placeholder_only_exists_on_the_placeholder_page() -> None:
    """#api-status-text is live on scripted pages and static only on /soon."""
    for page in sorted(WEB.glob("*.html")):
        markup = _read(page)
        if 'id="api-status-text"' not in markup:
            continue
        if page.name in SCRIPTED_PAGE_NAMES:
            assert "IN_DEV" not in markup, f"{page.name} should poll, not hardcode, IN_DEV"
