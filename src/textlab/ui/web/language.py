"""The route behind the language menu.

Choosing a language sets a cookie and shows the page again. The cookie is
kept for a year and for every session, so the choice outlasts the session
it was made in. The login page offers the languages too, so the route needs
no session; it accepts forms of the portal's own pages only.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import RedirectResponse, Response

from textlab.ui.web.auth import origin_allowed
from textlab.ui.web.i18n import COOKIE, LANGUAGES
from textlab.ui.web.i18n import gettext as _
from textlab.ui.web.render import root

#: How long a browser keeps the choice, in seconds: a year.
COOKIE_AGE = 365 * 24 * 60 * 60

router = APIRouter()


@router.post("/language")
def choose_language(
    request: Request,
    language: Annotated[str, Form()],
    next_path: Annotated[str, Form(alias="next")] = "",
) -> Response:
    """Keep the chosen language and go back to the page.

    Args:
        request: The current request.
        language: One of ``i18n.LANGUAGES``.
        next_path: The page the language was chosen on.

    Returns:
        A redirect to that page, or to Home.

    Raises:
        HTTPException: If the form comes from another origin (403) or
            names a language the UI does not have (422).
    """
    if not origin_allowed(request):
        raise HTTPException(status_code=403)
    if language not in LANGUAGES:
        raise HTTPException(
            status_code=422, detail=_("Choose a language from the list.")
        )
    base = root(request)
    target = next_path if is_own_path(next_path, base) else f"{base}/"
    response = RedirectResponse(target, status_code=303)
    response.set_cookie(
        COOKIE,
        language,
        max_age=COOKIE_AGE,
        path="/",
        httponly=True,
        secure=True,
        samesite="lax",
    )
    return response


def is_own_path(target: str, base: str) -> bool:
    """Return whether a form names a page of this app to go back to.

    Unlike ``auth.safe_next``, this allows the login page.

    Args:
        target: The path, with its query.
        base: The base path the app is mounted under.

    Returns:
        ``False`` for other sites and anything but a plain path.
    """
    return (
        target.startswith(f"{base}/")
        and "//" not in target
        and "\\" not in target
        and target.isprintable()
    )
