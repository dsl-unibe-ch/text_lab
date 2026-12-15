"""The languages of the web UI: which one a request is shown in, and texts.

The code and the templates are written in English, and the English text is
the key of its translation. The translations are the files
``locales/<language>.json``; a text without one is shown in English.

The language of a request is the one the user chose (the cookie
:data:`COOKIE`), else the first one their browser asks for that the UI has,
else English. :class:`LanguageChoice` finds it and keeps it in a context
variable, which the request's route, its templates and its event stream
read. Jobs work in threads of their own, where the language is always
English: what they report and keep is shown as they wrote it, apart from
values marked with :func:`N_`, which templates translate when they show
them (the filter ``translated``).

In templates, texts are marked with ``{% trans %}`` or ``_("...")``; in
Python with :func:`gettext` (imported as ``_``), :func:`ngettext` or
:func:`N_`; in scripts with ``TextLab.t("...")``. ``scripts/ui_messages.py``
finds them all and brings the files in ``locales/`` up to date.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import json
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from starlette.requests import HTTPConnection
from starlette.types import ASGIApp, Receive, Scope, Send

#: The translations, one JSON file per language.
LOCALES_DIR = Path(__file__).resolve().parent / "locales"

#: The language the UI is written in.
SOURCE_LANGUAGE = "en"

#: The languages to choose from, each by its own name.
LANGUAGES = {"en": "English", "de": "Deutsch", "fr": "Français"}

#: Cookie that keeps the language a user chose.
COOKIE = "textlab_language"

#: What separates the thousands of a number.
_THOUSANDS = {"en": ",", "de": "’", "fr": " "}

_LANGUAGE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "textlab_ui_language", default=SOURCE_LANGUAGE
)


@dataclasses.dataclass(frozen=True)
class Catalog:
    """The translations into one language, by their English text.

    Attributes:
        messages: The texts of templates and Python code. A text that
            depends on a number has two forms, for one and for more.
        scripts: The texts of the scripts in ``static/js/``.
        languages: The names of languages, such as those Transcription
            offers.
    """

    messages: dict[str, str | list[str]] = dataclasses.field(
        default_factory=dict
    )
    scripts: dict[str, str] = dataclasses.field(default_factory=dict)
    languages: dict[str, str] = dataclasses.field(default_factory=dict)


@functools.cache
def catalog(language: str) -> Catalog:
    """Return the translations into a language, read once.

    Args:
        language: One of :data:`LANGUAGES`.

    Returns:
        The translations; none for English.
    """
    if language == SOURCE_LANGUAGE:
        return Catalog()
    path = LOCALES_DIR / f"{language}.json"
    return Catalog(**json.loads(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# The language of a request
# ---------------------------------------------------------------------------


def current_language() -> str:
    """Return the language of the current request, such as ``"de"``."""
    return _LANGUAGE.get()


def preferred_language(header: str) -> str:
    """Return the first language a browser asks for that the UI has.

    Args:
        header: The ``Accept-Language`` header, such as
            ``"fr-CH, fr;q=0.9, en;q=0.8"``.

    Returns:
        One of :data:`LANGUAGES`; English if none is asked for.
    """
    wishes = []
    for item in header.split(","):
        tag, _, parameter = item.partition(";")
        language = tag.strip().partition("-")[0].lower()
        try:
            weight = float(parameter.strip().removeprefix("q=") or 1)
        except ValueError:
            continue
        if language in LANGUAGES and weight > 0:
            wishes.append((weight, language))
    # The first of those wanted most: max keeps the order of equals.
    return max(wishes, key=lambda wish: wish[0], default=(0, "en"))[1]


class LanguageChoice:
    """ASGI middleware that sets the language of each request."""

    def __init__(self, app: ASGIApp):
        """Wrap ``app``.

        Args:
            app: The ASGI app.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        """Set the language for everything the request runs."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        connection = HTTPConnection(scope)
        language = connection.cookies.get(COOKIE)
        if language not in LANGUAGES:
            language = preferred_language(
                connection.headers.get("accept-language", "")
            )
        token = _LANGUAGE.set(language)
        try:
            await self.app(scope, receive, send)
        finally:
            _LANGUAGE.reset(token)


# ---------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------


def N_(message: str) -> str:  # noqa: N802 - the usual name in gettext.
    """Mark a text for translation where it is written, and return it.

    For constants and values of jobs, which are translated when they are
    shown, with :func:`gettext` or the template filter ``translated``.

    Args:
        message: The English text.

    Returns:
        ``message``, unchanged.
    """
    return message


def ngettext_noop(singular: str, plural: str) -> tuple[str, str]:
    """Mark a text that depends on a number, where it is written.

    The counterpart of :func:`N_` for :func:`ngettext`, which translates
    the two when they are shown.

    Args:
        singular: The English text for one.
        plural: The English text for any other number.

    Returns:
        The two texts, unchanged.
    """
    return singular, plural


def gettext(message: str, /, **values: object) -> str:
    """Return a text in the language of the request.

    Args:
        message: The English text, with a place such as ``%(name)s`` for
            every value.
        **values: The values. Without any, the text is returned as it is.

    Returns:
        The translation, or the English text if there is none.
    """
    found = catalog(current_language()).messages.get(message)
    if isinstance(found, list):
        found = found[0]
    text = found or message
    return text % values if values else text


def ngettext(
    singular: str, plural: str, number: int, /, **values: object
) -> str:
    """Return a text that depends on a number, in the request's language.

    Args:
        singular: The English text for one.
        plural: The English text for any other number.
        number: The number.
        **values: The values of the text's places; see :func:`gettext`.

    Returns:
        The translation, or the English text if there is none.
    """
    language = current_language()
    # French counts none like one ("0 fichier").
    one = number < 2 if language == "fr" else number == 1
    found = catalog(language).messages.get(singular)
    if isinstance(found, list) and all(found):
        text = found[0] if one else found[1]
    else:
        text = singular if number == 1 else plural
    return text % values if values else text


def language_label(name: str) -> str:
    """Return the name of a language in the language of the request.

    Args:
        name: Its English name, such as ``"Swiss German"``.

    Returns:
        The translated name, or ``name`` if there is none.
    """
    return catalog(current_language()).languages.get(name) or name


def named_languages(codes: Mapping[str, str]) -> list[tuple[str, str]]:
    """Return languages to choose from, in the language of the request.

    Args:
        codes: The languages' codes by their English names.

    Returns:
        ``(code, name)`` pairs by name; letters with and without accents
        are sorted alike.
    """

    def place(item: tuple[str, str]) -> str:
        plain = unicodedata.normalize("NFKD", item[1]).casefold()
        return "".join(c for c in plain if not unicodedata.combining(c))

    return sorted(
        ((code, language_label(name)) for name, code in codes.items()),
        key=place,
    )


def number(value: int) -> str:
    """Return a whole number with its thousands separated.

    Args:
        value: The number.

    Returns:
        For example ``"12,500"``, in German ``"12’500"``.
    """
    return f"{value:,}".replace(",", _THOUSANDS[current_language()])


def script_messages() -> dict[str, str]:
    """Return the texts of the scripts for the page to hand to them.

    Returns:
        The translations into the language of the request, by their English
        text; empty for English.
    """
    return catalog(current_language()).scripts
