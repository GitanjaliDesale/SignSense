import json
import re
import xml.dom.minidom

import pytest

from src.config import CSS_DIR, HTML_DIR, ASSETS_DIR
from src.services.speech_service import EmptyTextError, build_speech_component
from src.ui.assets import Raw, read_css, render_template


def test_every_html_template_renders_with_its_own_placeholders():
    for path in HTML_DIR.glob("*.html"):
        keys = set(re.findall(r"\{\{\s*(\w+)\s*\}\}", path.read_text()))
        out = render_template(path.stem, **{k: "x" for k in keys})
        assert "{{" not in out, path.name


def test_template_values_are_escaped_unless_raw():
    out = render_template("welcome", username='<script>alert(1)</script>')
    assert "<script>" not in out and "&lt;script&gt;" in out
    assert "<b>ok</b>" in render_template("empty_state", title="t", body="b", extra=Raw("<b>ok</b>"))


def test_missing_template_key_raises():
    with pytest.raises(KeyError):
        render_template("welcome")


def test_speech_component_embeds_config_as_json_and_blocks_breakout():
    html = build_speech_component('HI</script><script>alert(1)', 1.0, "hi-IN", "dark")
    assert "</script><script>alert" not in html
    cfg = json.loads(re.search(r'id="ss-config">(.*?)</script>', html, re.S).group(1))
    assert cfg["lang"] == "hi-IN" and cfg["rate"] == 1.0 and cfg["text"].startswith("HI")
    assert "speechSynthesis" in html and "#8C8DBA" in html            # dark button colours
    with pytest.raises(EmptyTextError):
        build_speech_component("  ")
    assert json.loads(re.search(r'id="ss-config">(.*?)</script>', build_speech_component("A", 9), re.S).group(1))["rate"] == 1.5


def test_frontend_files_are_separate_assets():
    for rel in ("css/base.css", "css/theme-light.css", "css/theme-dark.css", "css/auth.css", "js/speech.js",
                "js/remember_cookie.js", "images/login_illustration.svg"):
        assert (ASSETS_DIR / rel).stat().st_size > 100, rel
    xml.dom.minidom.parse(str(ASSETS_DIR / "images" / "login_illustration.svg"))   # well-formed SVG


def test_removed_footer_text_is_gone_everywhere_in_the_ui():
    needle = "academic AIML project"
    from pathlib import Path
    root = ASSETS_DIR.parent
    for path in list((root / "pages").glob("*.py")) + list((root / "src" / "ui").glob("*.py")) + \
            list(HTML_DIR.glob("*.html")) + list(CSS_DIR.glob("*.css")) + [root / "app.py"]:
        assert needle not in path.read_text(), path


def test_removed_pages_do_not_exist():
    root = ASSETS_DIR.parent / "pages"
    for name in ("model_performance.py", "about.py", "help.py"):
        assert not (root / name).exists()
    assert "model_performance" not in (root.parent / "app.py").read_text()


# ---------------------------------------------------------------- theme colours and contrast
def _vars(theme: str) -> dict:
    text = (CSS_DIR / f"theme-{theme}.css").read_text()
    return dict(re.findall(r"--([\w-]+)\s*:\s*(#[0-9A-Fa-f]{6})", text))


def _lum(hex_colour: str) -> float:
    rgb = [int(hex_colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_both_themes_define_the_same_variables():
    light, dark = set(re.findall(r"--([\w-]+)\s*:", (CSS_DIR / "theme-light.css").read_text())), \
        set(re.findall(r"--([\w-]+)\s*:", (CSS_DIR / "theme-dark.css").read_text()))
    assert light == dark


def test_supplied_palette_is_used():
    css = "".join(p.read_text().upper() for p in CSS_DIR.glob("*.css"))
    for colour in ("#172335", "#F5F2EF", "#8C8DBA", "#5D7067", "#BD7B32", "#DFAE69", "#ADADC0", "#EBE7E2", "#32435C"):
        assert colour in css, colour


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_text_contrast_meets_wcag_aa(theme):
    v = _vars(theme)
    pairs = {"text on bg": ("text", "bg"), "text on surface": ("text", "surface"), "muted on bg": ("text-muted", "bg"),
             "muted on surface": ("text-muted", "surface"), "button": ("btn-fg", "btn-bg"),
             "sidebar text": ("sidebar-text", "sidebar-bg"), "sidebar muted": ("sidebar-muted", "sidebar-bg"),
             "success on bg": ("success", "bg"), "warning on bg": ("warning", "bg"), "danger on bg": ("danger", "bg"),
             "text on field": ("text", "field-bg")}
    failures = {n: round(contrast(v[a], v[b]), 2) for n, (a, b) in pairs.items() if contrast(v[a], v[b]) < 4.5}
    assert not failures, failures


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_confidence_meter_is_visible_against_its_track_and_page(theme):
    """Meter fill (btn-bg / warning when low) must reach 3:1 against the page background (WCAG non-text)."""
    v = _vars(theme)
    assert contrast(v["btn-bg"], v["bg"]) >= 3.0
    assert contrast(v["warning"], v["bg"]) >= 3.0
    css = (CSS_DIR / "base.css").read_text()
    assert ".ss-meter>span{ display:block; height:100%; background:var(--btn-bg)" in css
