"""The UI in German and French: the choice of a language, the note that the
translations were made by a machine, and the files of translations.
"""

import ast
import importlib.util
import json
import re
import threading

import pytest

from textlab.ui.web import i18n, service_texts
from textlab.ui.web.i18n import LanguageChoice, preferred_language
from textlab.ui.web.tests.conftest import BASE, PASSWORD, PORTAL
from textlab.ui.web.tests.test_rules import EMOJI, STATIC_DIR, WEB

TRANSLATIONS = [code for code in i18n.LANGUAGES if code != "en"]
SCRIPT = WEB.parents[3] / "scripts" / "ui_messages.py"


@pytest.fixture(scope="module")
def tool():
    """The script that finds the UI's texts."""
    spec = importlib.util.spec_from_file_location("ui_messages", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entries(language):
    """Return ``(section, English text, translation)`` of a language."""
    path = i18n.LOCALES_DIR / f"{language}.json"
    for section, texts in json.loads(path.read_text("utf-8")).items():
        for text, value in texts.items():
            for form in value if isinstance(value, list) else [value]:
                yield section, text, form


def choose(client, language, **data):
    """Choose a language, as the menu does."""
    return client.post(f"{BASE}/language", data={"language": language, **data})


def language_of(response):
    """Return the language a page says it is in."""
    return re.search(r'<html lang="([a-z]+)">', response.text).group(1)


# -- The files of translations ----------------------------------------------


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_every_text_is_translated_and_no_other(tool, language):
    # Fails after a text changed: run scripts/ui_messages.py --update and
    # fill in the new entries.
    path = i18n.LOCALES_DIR / f"{language}.json"
    assert tool.problems(tool.collect(), tool.read(path)) == []


def test_the_files_are_those_of_the_languages():
    files = {path.stem for path in i18n.LOCALES_DIR.glob("*.json")}
    assert files == set(TRANSLATIONS)


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_translations_keep_places_and_tags(language):
    places = re.compile(r"%\(\w+\)[a-z]|\{\w+\}")
    tags = re.compile(r"<[^>]+>")
    for _section, text, form in entries(language):
        # A singular may write the number out ("1 job").
        allowed = set(places.findall(text)) | {"%(count)s"}
        assert set(places.findall(form)) <= allowed, form
        assert set(places.findall(text)) <= set(places.findall(form)), form
        assert sorted(tags.findall(form)) == sorted(tags.findall(text)), form
        # Templates put texts into attributes as they are.
        assert not re.search("[\"']", tags.sub("", form)), form
        assert not EMOJI.search(form), form
        assert not re.search(r"%(?!\()", places.sub("", form)), form


def test_german_is_written_as_in_switzerland():
    assert [form for _, _, form in entries("de") if "ß" in form] == []


def test_scripts_mark_their_texts():
    # A text of the scripts shown without t() would stay English.
    shown = re.compile(
        r'(?:textContent = |showError\(\s*|title = |"aria-label", )"[A-Z]'
    )
    for folder in ("core", "components", "pages"):
        for path in (STATIC_DIR / "js" / folder).glob("*.js"):
            assert not shown.search(path.read_text("utf-8")), path.name


def download_labels():
    """Return the labels the services give their downloads.

    Each stands right before its file's type (``"Plain text",
    "text/plain"``) in a call or a tuple.
    """
    kind = re.compile(r"(text|image|application)/[\w.+-]+(;.*)?")
    found = set()
    for path in (WEB.parents[1] / "features").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text("utf-8"))):
            if isinstance(node, ast.Call):
                parts = node.args
            elif isinstance(node, ast.Tuple):
                parts = node.elts
            else:
                continue
            for label, after in zip(parts, parts[1:], strict=False):
                if not (
                    isinstance(after, ast.Constant)
                    and kind.fullmatch(str(after.value))
                ):
                    continue
                choices = (
                    [label.body, label.orelse]
                    if isinstance(label, ast.IfExp)
                    else [label]
                )
                found |= {
                    choice.value
                    for choice in choices
                    if isinstance(choice, ast.Constant)
                    and str(choice.value)[:1].isupper()
                }
    return found


def test_the_texts_of_the_services_are_listed():
    # A text a service changed, or a new one, would be shown in English.
    from textlab.features.meeting_notes.service import SUMMARY_MODES
    from textlab.features.ocr.engines import glm_ocr
    from textlab.features.ocr.service import ENGINES
    from textlab.features.topic_modeling import models
    from textlab.features.translation import engine
    from textlab.features.visualization import preview, reports, viz_config
    from textlab.ui.web.pages import topic_charts

    modes = SUMMARY_MODES.values()
    assert set(service_texts.SUMMARY_TYPES) == {
        mode[key] for mode in modes for key in ("label", "description")
    }
    assert set(service_texts.OCR_ENGINES) == {
        *(reader.description for reader in ENGINES.values()),
        *glm_ocr.MODES,
    }
    assert set(service_texts.TRANSLATION_ENGINES) == {
        backend.description for backend in engine.BACKENDS.values()
    }
    assert set(service_texts.FORMALITY) == {
        choice.capitalize() for choice in engine.FORMALITY_CHOICES
    }
    assert set(service_texts.TOPIC_MODELING) == {
        *(algorithm.label for algorithm in models.Algorithm),
        *(algorithm.description for algorithm in models.Algorithm),
        *models.TOP2VEC_BACKEND_LABELS.values(),
    }
    assert set(service_texts.TOPIC_SCORES) == set(topic_charts.METRICS)
    assert set(service_texts.ANALYSES) == set(viz_config._TOOL_LABELS.values())
    assert service_texts.NO_R_CODE == reports.R_NOT_AVAILABLE
    assert set(preview.KIND_NAMES.values()) < set(service_texts.COLUMN_KINDS)
    assert service_texts.COLUMN_VALUES == tuple(preview.VALUE_TEXTS.values())
    assert service_texts.PREVIEW_PROBLEMS == (
        preview.UNREADABLE,
        preview.EMPTY,
    )
    assert service_texts.EXAMPLE_REQUESTS == preview.EXAMPLE_REQUESTS


def test_the_downloads_of_the_services_are_translated():
    labels = download_labels()
    assert {"Plain text", "Searchable PDF", "Report with charts and code"} <= (
        labels
    )
    texts = {text for _section, text, _form in entries("de")}
    assert labels - texts == set()


# -- The choice ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "language"),
    [
        ("", "en"),
        ("de-CH,de;q=0.9,en;q=0.8", "de"),
        ("FR", "fr"),
        ("it-CH, fr;q=0.7, de;q=0.8", "de"),
        ("it,es", "en"),
        ("de;q=0, fr;q=0.1", "fr"),
        ("de;q=x, en", "en"),
    ],
)
def test_the_browsers_first_language_the_ui_has(header, language):
    assert preferred_language(header) == language


def test_a_page_is_english_without_a_wish(client):
    page = client.get(f"{BASE}/")
    assert language_of(page) == "en"
    assert "data-messages" not in page.text
    assert "language-note" not in page.text
    assert "Translated by a machine" not in page.text


def test_a_page_follows_the_browser_until_a_language_is_chosen(client):
    german = {"Accept-Language": "de-CH"}
    assert language_of(client.get(f"{BASE}/", headers=german)) == "de"
    choose(client, "fr")
    assert language_of(client.get(f"{BASE}/", headers=german)) == "fr"
    choose(client, "en")
    assert language_of(client.get(f"{BASE}/", headers=german)) == "en"


def test_choosing_a_language_keeps_it_for_later_sessions(client):
    response = choose(client, "de", next=f"{BASE}/transcription?x=1")
    assert response.status_code == 303
    assert response.headers["location"] == f"{BASE}/transcription?x=1"
    cookie = response.headers["set-cookie"]
    assert "Path=/;" in cookie and "Secure" in cookie
    assert "Max-Age=31536000" in cookie


@pytest.mark.parametrize(
    "target",
    ["https://example.org/", "//example.org", f"{BASE}//example.org", "", "/"],
)
def test_choosing_a_language_leads_to_no_other_site(client, target):
    response = choose(client, "de", next=target)
    assert response.headers["location"] == f"{BASE}/"


def test_an_unknown_language_is_refused(client):
    response = choose(client, "xx")
    assert response.status_code == 422
    assert "set-cookie" not in response.headers


def test_a_form_of_another_site_is_refused(client):
    url, data = f"{BASE}/language", {"language": "de"}
    other = {"Origin": "https://example.org"}
    assert client.post(url, data=data, headers=other).status_code == 403
    portal = {"Origin": f"https://{PORTAL}"}
    assert client.post(url, data=data, headers=portal).status_code == 303


def test_the_login_page_offers_the_languages(anonymous):
    address = f"{BASE}/login?next={BASE}/transcription"
    page = anonymous.get(address)
    assert f'name="next" value="{address}"' in page.text
    choose(anonymous, "de", next=address)
    page = anonymous.get(address)
    assert "Bei dieser Sitzung anmelden" in page.text
    assert "Maschinell übersetzt" in page.text


def test_signing_out_leaves_an_address_to_come_back_to(client):
    page = client.post(f"{BASE}/logout", data={"csrf_token": client.csrf})
    assert f'name="next" value="{BASE}/"' in page.text


# -- Pages --------------------------------------------------------------------


@pytest.mark.parametrize("language", TRANSLATIONS)
def test_every_page_opens_in_every_language(client, language):
    from textlab.ui.web import pages

    choose(client, language)
    for path in ["/", *(tool.path for tool in pages.TOOLS)]:
        page = client.get(f"{BASE}{path}", follow_redirects=True)
        assert page.status_code == 200, path
        assert language_of(page) == language


@pytest.mark.parametrize(
    ("path", "german", "english"),
    [
        ("meeting-notes", "Neue Notizen", "New notes"),
        ("ocr", "Dokument hier ablegen", "Drop a document here"),
        ("translation", "Sprachen tauschen", "Swap the languages"),
        ("chat", "Was möchten Sie wissen?", "What would you like to know?"),
        ("knowledge-graph", "Neues Projekt", "New project"),
        ("topic-modeling", "Sammlung hier ablegen", "Drop a collection here"),
        ("visualize-data", "Tabelle hier ablegen", "Drop a table here"),
    ],
)
def test_the_tools_in_german(client, path, german, english):
    choose(client, "de")
    page = client.get(f"{BASE}/{path}", follow_redirects=True).text
    assert german in page
    assert english not in page


def test_transcription_in_german(client):
    choose(client, "de")
    page = client.get(f"{BASE}/transcription").text
    assert "<title>Transkription · Text Lab</title>" in page
    assert "Aufnahme hier ablegen" in page
    assert ">Schweizerdeutsch</option>" in page
    assert "Drop a recording here" not in page
    assert ">Wissensgraph<" in page  # the navigation


def test_the_note_about_the_machine_names_its_language(client):
    choose(client, "fr")
    page = client.get(f"{BASE}/").text
    assert 'data-language-note="fr"' in page
    assert "Cette traduction a été réalisée par une machine" in page
    # The language menu says it for good.
    assert "Traduit par une machine" in page


def test_scripts_get_their_texts(client):
    choose(client, "fr")
    page = client.get(f"{BASE}/").text
    handed = re.search(r"data-messages='([^']*)'", page).group(1)
    assert json.loads(handed)["Dismiss"] == "Fermer"


def test_errors_are_translated(client):
    choose(client, "de")
    response = client.post(
        f"{BASE}/transcription",
        data={"mode": "nothing"},
        headers={"X-CSRF-Token": client.csrf, "HX-Request": "true"},
    )
    assert response.status_code == 422
    assert "Wählen Sie, was transkribiert werden soll." in response.text
    assert "Eingabe prüfen" in response.text
    page = client.get(f"{BASE}/nowhere")
    assert "Nicht gefunden" in page.text


def test_a_notices_label_follows_the_request(client):
    # Macros imported without the context are loaded once: a label set at
    # the top of their file would keep the first request's language.
    headers = {"X-CSRF-Token": client.csrf, "HX-Request": "true"}
    labels = []
    for language in ("en", "de", "fr"):
        choose(client, language)
        answer = client.post(
            f"{BASE}/transcription", data={"mode": "x"}, headers=headers
        ).text
        labels.append(re.search(r'notice__label">(\w+)<', answer).group(1))
    assert labels == ["Error", "Fehler", "Erreur"]


def test_a_page_with_an_odd_file_name_is_escaped(client):
    # Translated texts are markup; what is put into them must not be.
    from textlab.ui.web.render import Renderer

    environment = Renderer(client_settings()).environment
    template = environment.from_string(
        "{% trans title=name %}Result of {{ title }}{% endtrans %}"
        '{{ _("Speaker %(number)s", number=name) }}'
        "{{ name | translated }}"
    )
    assert "<b>" not in template.render(name="<b>100%</b>")


def client_settings():
    """Return settings to build a renderer with."""
    from textlab.ui.web.settings import WebSettings

    return WebSettings(
        token=PASSWORD,
        base_path=BASE,
        owner="",
        public_host="",
        upload_limit=1,
    )


# -- Texts and numbers --------------------------------------------------------


def within(language, function):
    """Return ``function()`` as a request in ``language`` would run it."""
    token = i18n._LANGUAGE.set(language)
    try:
        return function()
    finally:
        i18n._LANGUAGE.reset(token)


@pytest.mark.parametrize(
    ("language", "count", "expected"),
    [
        ("en", 0, "x (0 recordings)"),
        ("en", 1, "x (1 recording)"),
        ("de", 0, "x (0 Aufnahmen)"),
        ("de", 1, "x (1 Aufnahme)"),
        ("fr", 0, "x (0 enregistrement)"),
        ("fr", 2, "x (2 enregistrements)"),
    ],
)
def test_plurals(language, count, expected):
    text = within(
        language,
        lambda: i18n.ngettext(
            "%(name)s (%(count)s recording)",
            "%(name)s (%(count)s recordings)",
            count,
            name="x",
            count=count,
        ),
    )
    assert text == expected


def test_numbers():
    written = [
        within(code, lambda: i18n.number(12500)) for code in ("en", "de", "fr")
    ]
    assert written == ["12,500", "12’500", "12 500"]


def test_a_text_without_translation_is_english():
    assert within("de", lambda: i18n.gettext("Not a text")) == "Not a text"


def test_threads_of_jobs_stay_english():
    found = []

    def work():
        found.append(i18n.gettext("Cancel"))

    def request():
        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        return i18n.gettext("Cancel")

    assert within("de", request) == "Abbrechen"
    assert found == ["Cancel"]


def test_the_language_is_set_around_the_whole_app(app):
    assert isinstance(app, LanguageChoice)
