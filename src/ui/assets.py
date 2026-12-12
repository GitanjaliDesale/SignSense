
"""Load CSS / JS / HTML from the assets folder so Python files stay free of markup."""

from __future__ import annotations

import base64
import html
import re

from functools import lru_cache
from pathlib import Path

from src.config import CSS_DIR, HTML_DIR, JS_DIR


class Raw(str):
    """Marks a string as trusted HTML so render_template does not escape it."""


@lru_cache(maxsize=None)
def _read(path: Path) -> str:
    """Read an asset file and cache its contents."""
    return path.read_text(encoding="utf-8")


def read_css(*names: str) -> str:
    """Load and combine multiple CSS files."""
    return "\n".join(
        _read(CSS_DIR / f"{name}.css")
        for name in names
    )


def read_js(name: str) -> str:
    """Load a JavaScript asset."""
    return _read(JS_DIR / f"{name}.js")


_PLACEHOLDER = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


def render_template(name: str, **context) -> str:
    """Fill ``{{ key }}`` placeholders in assets/html/<name>.html.

    Values are HTML-escaped unless wrapped in ``Raw``. Unknown keys raise
    KeyError so typos are caught instead of silently rendering blanks.
    """
    template = _read(HTML_DIR / f"{name}.html")

    def substitute(match: re.Match) -> str:
        value = context[match.group(1)]

        if isinstance(value, Raw):
            return str(value)

        return html.escape(str(value))

    return _PLACEHOLDER.sub(substitute, template)


def data_uri(path: Path, mime: str = "image/svg+xml") -> str:
    """Inline a small file as a data URI so <img> tags work without a static file server."""
    encoded = base64.b64encode(
        Path(path).read_bytes()
    ).decode("ascii")

    return f"data:{mime};base64,{encoded}"
