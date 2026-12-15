"""Rendering templates: pages, fragments, icons and links.

Every link is built from the base path the app is mounted under
(:func:`root`), never from the host and scheme of the request, which behind
the Open OnDemand proxy are the compute node's. Static files get a version
in their link (``?v=`` and a hash of the file), so browsers can cache them
for good and still load a changed file at once.
"""

from __future__ import annotations

import functools
import hashlib
import re
import time
import tomllib
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from markupsafe import Markup, escape

import textlab
from textlab.ui.web import i18n
from textlab.ui.web.i18n import gettext as _
from textlab.ui.web.settings import WebSettings

HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = HERE / "templates"
STATIC_DIR = HERE / "static"
ICONS_DIR = STATIC_DIR / "vendor" / "lucide"

#: Response header that marks an error notice for
#: ``static/js/core/notices.js``.
NOTICE_HEADER = "X-Textlab-Notice"

#: The speculation rules every page names in its ``Speculation-Rules``
#: header, below ``static/``: they let the browser load a page of the
#: navigation while the pointer rests on its link, so that the click
#: finds it loaded. A header, not a ``<script>``, keeps the page free of
#: inline scripts.
SPECULATION_RULES = "speculation-rules.json"


def root(request: Request) -> str:
    """Return the base path the app is mounted under, without a final slash.

    Args:
        request: The current request.

    Returns:
        For example ``/node/gnode21.hpc.unibe.ch/31234``; ``""`` when the
        app is served at the root.
    """
    return request.scope.get("root_path", "").rstrip("/")


def is_htmx(request: Request) -> bool:
    """Return whether htmx sent the request (rather than a page load).

    Args:
        request: The current request.

    Returns:
        ``True`` for requests with the ``HX-Request`` header.
    """
    return request.headers.get("HX-Request") == "true"


def file_size(size: int | float | None) -> str:
    """Return a file size for people to read, in decimal units.

    Args:
        size: The size in bytes.

    Returns:
        For example ``"512 bytes"``, ``"48.2 MB"`` or ``"10 GB"``.
    """
    if size is None:
        return ""
    if size < 1000:
        return _("%(count)s bytes", count=int(size))
    for unit in ("kB", "MB", "GB", "TB"):
        size /= 1000
        if size < 1000 or unit == "TB":
            return f"{size:.1f} {unit}".replace(".0 ", " ")
    raise AssertionError("unreachable")


def duration(seconds: int | float | None) -> str:
    """Return a duration for people to read.

    Args:
        seconds: The duration.

    Returns:
        For example ``"45 s"``, ``"2 min 05 s"`` or ``"1 h 02 min"``.
    """
    if seconds is None:
        return ""
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min"
    if minutes:
        return f"{minutes} min {seconds:02d} s"
    return f"{seconds} s"


def shorten(text: str, limit: int) -> str:
    """Return ``text`` on one line, cut at a word to ``limit`` characters.

    Args:
        text: The text, such as a message that names a job.
        limit: The most characters, the ellipsis included.

    Returns:
        The line, ending with an ellipsis if it was cut.
    """
    line = " ".join(text.split())
    if len(line) <= limit:
        return line
    cut = line[: limit - 1].rsplit(" ", 1)[0] or line[: limit - 1]
    return cut.rstrip(" ,.;:") + "\u2026"


@functools.cache
def _markdown_parser() -> Any:
    """Return the Markdown parser for model output, built once."""
    from markdown_it import MarkdownIt

    parser = MarkdownIt(
        "commonmark", {"html": False, "linkify": False, "typographer": False}
    )
    parser.enable(["table", "strikethrough"])
    parser.disable("image")

    def link_open(renderer, tokens, index, options, env):
        tokens[index].attrSet("target", "_blank")
        tokens[index].attrSet("rel", "noopener noreferrer")
        return renderer.renderToken(tokens, index, options, env)

    parser.add_render_rule("link_open", link_open)
    return parser


def markdown(text: str) -> Markup:
    """Render Markdown a model wrote as HTML that is safe to show.

    HTML in the text is escaped, not passed on; links with schemes such as
    ``javascript:`` are not made links; images are not shown (the page
    would not load them anyway); links open in a new tab. Tables and
    strikethrough are read, as models write them.

    Args:
        text: The Markdown.

    Returns:
        The HTML.
    """
    return Markup(_markdown_parser().render(text))


def media_time(seconds: int | float | None) -> str:
    """Return a time in a recording, as players show it.

    Args:
        seconds: Seconds from the start.

    Returns:
        For example ``"00:14"``, ``"12:40"`` or ``"1:02:05"``; ``""`` for
        ``None``.
    """
    if seconds is None:
        return ""
    seconds = max(0, int(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def time_left(seconds: int | float | None) -> str:
    """Return the time left in a session, to the minute.

    Args:
        seconds: The seconds left.

    Returns:
        For example ``"2 h 05 min"``, ``"14 min"`` or ``"under 1 min"``.
    """
    if seconds is None:
        return ""
    minutes = int(max(0, seconds) // 60)
    if minutes < 1:
        return _("under 1 min")
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def clock_time(timestamp: float | None) -> str:
    """Return the local time of day of a timestamp, such as ``"14:05"``.

    Args:
        timestamp: Seconds since the epoch.

    Returns:
        The time, or ``""`` for ``None``.
    """
    if timestamp is None:
        return ""
    return time.strftime("%H:%M", time.localtime(timestamp))


@functools.cache
def _icon_markup(name: str) -> str:
    """Return a vendored Lucide icon as one line of inline SVG."""
    text = (ICONS_DIR / f"{name}.svg").read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r'\s*class="[^"]*"', "", text, count=1)
    text = " ".join(text.split()).replace(" />", "/>").replace("> <", "><")
    return text.replace(
        "<svg", '<svg class="icon" aria-hidden="true" focusable="false"', 1
    )


def icon(name: str, label: str = "", size: str = "") -> Markup:
    """Return a Lucide icon from ``static/vendor/lucide/`` as inline SVG.

    Inline icons take the colour of the text around them and need no
    request of their own.

    Args:
        name: The icon's file name without ``.svg``, such as ``"upload"``.
        label: Text for screen readers when the icon stands alone; without
            it, the icon is hidden from them.
        size: ``"sm"`` or ``"lg"`` for a smaller or larger icon.

    Returns:
        The ``<svg>`` element.

    Raises:
        FileNotFoundError: If the icon is not vendored.
    """
    markup = _icon_markup(name)
    if size:
        markup = markup.replace('class="icon"', f'class="icon icon--{size}"')
    if label:
        markup = markup.replace(
            'aria-hidden="true"', f'role="img" aria-label="{escape(label)}"'
        )
    return Markup(markup)


@functools.cache
def textlab_version() -> str:
    """Return Text Lab's version, from ``pyproject.toml`` next to ``src/``.

    Returns:
        For example ``"3.0.1"``; ``""`` if the file is not there.
    """
    pyproject = Path(textlab.__file__).resolve().parents[2] / "pyproject.toml"
    try:
        with pyproject.open("rb") as handle:
            return str(tomllib.load(handle)["project"]["version"])
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return ""


class Renderer:
    """Renders the templates in ``templates/`` for one app.

    Every template gets, besides its own context:

    - ``root``: the base path, for links (``{{ root }}/transcription``);
    - ``static(path)``: the versioned link of a static file;
    - ``icon(name)``: an inline icon;
    - ``csrf_token``: the session's CSRF token, or ``""`` before login;
    - ``current_path``: the request's path below the base path;
    - ``session_jobs``: the session's listed jobs, for the job indicator;
    - ``session_left``: the seconds until the session ends, or ``None``;
    - ``ui_language``, the language of the page, ``ui_languages``, those to
      choose from, and ``page_address``, the page to come back to after
      choosing one (:mod:`~textlab.ui.web.i18n`);
    - ``settings``, ``version``, the navigation (``tools``,
      ``tool_groups``, ``page_path``, ``page_label``, set by the app) and
      the filters ``file_size``, ``duration``, ``media_time``,
      ``time_left``, ``clock_time``, ``markdown``, ``number``,
      ``translated`` (a text marked with ``i18n.N_``) and
      ``language_label``.
    """

    def __init__(self, settings: WebSettings):
        """Load the templates.

        Args:
            settings: The app's settings, available to every template.
        """
        self.environment = Environment(
            loader=FileSystemLoader(TEMPLATES_DIR),
            autoescape=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            extensions=["jinja2.ext.i18n"],
        )
        # The functions read the language of the request when they are
        # called, so one environment serves every language. Keep _("...")
        # out of the top level of a file of macros: what is set there is
        # worked out once.
        self.environment.install_gettext_callables(
            i18n.gettext, i18n.ngettext, newstyle=True
        )
        self.environment.globals.update(
            icon=icon,
            settings=settings,
            version=textlab_version(),
            ui_languages=i18n.LANGUAGES,
            translated_pages=i18n.TRANSLATED_PAGES,
            script_messages=i18n.script_messages,
        )
        self.environment.filters.update(
            file_size=file_size,
            duration=duration,
            media_time=media_time,
            clock_time=clock_time,
            time_left=time_left,
            markdown=markdown,
            number=i18n.number,
            translated=i18n.gettext,
            language_label=i18n.language_label,
        )

    @functools.cache  # noqa: B019 - one renderer per app; files are fixed.
    def static_version(self, path: str) -> str:
        """Return a short hash of a static file's content.

        Args:
            path: The file's path below ``static/``.

        Returns:
            Ten hexadecimal digits, or ``"0"`` if the file is missing.
        """
        try:
            content = (STATIC_DIR / path).read_bytes()
        except OSError:
            return "0"
        return hashlib.sha256(content).hexdigest()[:10]

    def static_link(self, base: str, path: str) -> str:
        """Return the versioned link of a static file.

        Args:
            base: The base path the app is mounted under.
            path: The file's path below ``static/``.

        Returns:
            The link, with ``?v=`` and a hash of the file.
        """
        return f"{base}/static/{path}?v={self.static_version(path)}"

    def context(self, request: Request) -> dict[str, Any]:
        """Return the values every template gets for ``request``.

        Args:
            request: The current request.

        Returns:
            The shared context; see the class docstring.
        """
        base = root(request)
        session = getattr(request.state, "session", None)
        path = request.url.path
        current = path[len(base) :] if path.startswith(base) else path

        def static(file: str) -> str:
            return self.static_link(base, file)

        # The answer to a form, such as Sign out, has no address to return
        # to.
        address = f"{base}/"
        if request.method == "GET" and path.startswith(address):
            query = request.url.query
            address = f"{path}?{query}" if query else path
        runner = getattr(request.app.state, "runner", None)
        end = request.app.state.settings.session_end
        return {
            "request": request,
            "root": base,
            "static": static,
            "csrf_token": session.csrf_token if session else "",
            "current_path": current or "/",
            "ui_language": i18n.current_language(),
            "page_address": address,
            "session_jobs": (
                runner.jobs(listed=True) if runner is not None else []
            ),
            "session_left": None if end is None else end - time.time(),
        }

    def render(self, request: Request, name: str, **context: Any) -> str:
        """Render a template to a string.

        Args:
            request: The current request.
            name: The template's path below ``templates/``.
            **context: The template's own values.

        Returns:
            The HTML.
        """
        template = self.environment.get_template(name)
        return template.render({**self.context(request), **context})

    def response(
        self,
        request: Request,
        name: str,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        **context: Any,
    ) -> HTMLResponse:
        """Render a template into a response.

        Args:
            request: The current request.
            name: The template's path below ``templates/``.
            status_code: The response's status.
            headers: Extra response headers.
            **context: The template's own values.

        Returns:
            The HTML response, a whole page or a fragment for htmx. A
            whole page names the :data:`SPECULATION_RULES` in its headers.
        """
        headers = dict(headers or {})
        if not is_htmx(request):
            rules = self.static_link(root(request), SPECULATION_RULES)
            headers.setdefault("Speculation-Rules", f'"{rules}"')
        return HTMLResponse(
            self.render(request, name, **context),
            status_code=status_code,
            headers=headers,
        )


def renderer(request: Request) -> Renderer:
    """Return the renderer of the app that handles ``request``.

    Args:
        request: The current request.

    Returns:
        The app's :class:`Renderer`.
    """
    return request.app.state.renderer
