"""Find the web UI's texts and bring its translations up to date.

The texts are written in English in the templates, the Python code and the
scripts of ``src/textlab/ui/web``; their translations are in its
``locales/<language>.json`` (see "Languages" in its README).

    python scripts/ui_messages.py            # say what is missing
    python scripts/ui_messages.py --update   # add and drop entries

``--update`` adds new texts with an empty translation to fill in, and drops
those the UI no longer has. An empty translation is shown in English. Needs
Jinja2; the tests (``test_languages.py``) run the same check.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

from jinja2 import Environment

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "src" / "textlab" / "ui" / "web"
LOCALES = WEB / "locales"

#: The names of languages the translated pages show.
LANGUAGE_NAMES = ROOT / "src" / "textlab" / "common" / "language_mappings.py"
LANGUAGE_NAMES_VARIABLE = "TRANSCRIBE_LANGUAGE_MAPPING"

#: Functions that mark a text in Python.
MARKERS = {"_", "N_", "gettext", "ngettext"}

#: A text in a script: ``t("...")`` or ``TextLab.t("...")``.
SCRIPT_TEXT = re.compile(r'\bt\(\s*("(?:[^"\\]|\\.)*")')

#: The texts of a section, each with whether it has a plural.
Texts = dict[str, bool]


def template_texts(folder: Path) -> Texts:
    """Return the texts marked in the templates.

    Args:
        folder: The templates' folder.

    Returns:
        The texts, in the order of the files.
    """
    environment = Environment(
        extensions=["jinja2.ext.i18n"], trim_blocks=True, lstrip_blocks=True
    )
    environment.newstyle_gettext = True
    found: Texts = {}
    for path in sorted(folder.rglob("*.html")):
        source = path.read_text(encoding="utf-8")
        for _line, name, message in environment.extract_translations(source):
            parts = message if isinstance(message, tuple) else (message,)
            if isinstance(parts[0], str):
                plural = name == "ngettext"
                found[parts[0]] = found.get(parts[0], False) or plural
    return found


def python_texts(folder: Path) -> Texts:
    """Return the texts marked in the Python code, without the tests.

    Args:
        folder: The code's folder.

    Returns:
        The texts, in the order of the files.
    """
    found: Texts = {}
    for path in sorted(folder.rglob("*.py")):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in MARKERS
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                text = node.args[0].value
                plural = node.func.id == "ngettext"
                found[text] = found.get(text, False) or plural
    return found


def script_texts(folder: Path) -> Texts:
    """Return the texts marked in the scripts.

    Args:
        folder: The scripts' folder.

    Returns:
        The texts, in the order of the files.
    """
    return {
        json.loads(text): False
        for path in sorted(folder.rglob("*.js"))
        for text in SCRIPT_TEXT.findall(path.read_text(encoding="utf-8"))
    }


def language_names(path: Path) -> Texts:
    """Return the names of the languages Transcription offers.

    Args:
        path: The module that lists them, read without importing it.

    Returns:
        The names, in its order.
    """
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name)
            and target.id == LANGUAGE_NAMES_VARIABLE
            for target in node.targets
        ):
            return dict.fromkeys(ast.literal_eval(node.value), False)
    raise LookupError(f"{path} has no {LANGUAGE_NAMES_VARIABLE}")


def collect() -> dict[str, Texts]:
    """Return every text of the UI by section, as the JSON files have them.

    Returns:
        ``messages`` (templates and Python), ``scripts`` and
        ``languages``.
    """
    messages = template_texts(WEB / "templates")
    for text, plural in python_texts(WEB).items():
        messages[text] = messages.get(text, False) or plural
    return {
        "messages": messages,
        "scripts": script_texts(WEB / "static" / "js"),
        "languages": language_names(LANGUAGE_NAMES),
    }


def read(path: Path) -> dict[str, dict]:
    """Return a file of translations; empty if there is none yet.

    Args:
        path: The file.

    Returns:
        The translations by section.
    """
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def problems(texts: dict[str, Texts], translations: dict) -> list[str]:
    """Compare a file of translations with the UI's texts.

    Args:
        texts: The texts, from :func:`collect`.
        translations: The file's content.

    Returns:
        One line for every text not translated and every entry not used.
    """
    found = []
    for section, wanted in texts.items():
        there = translations.get(section, {})
        for text, plural in wanted.items():
            value = there.get(text)
            forms = value if isinstance(value, list) else [value]
            if not all(forms) or len(forms) != (2 if plural else 1):
                found.append(f"{section}: not translated: {text!r}")
        found += [
            f"{section}: no longer used: {text!r}"
            for text in there
            if text not in wanted
        ]
    return found


def updated(texts: dict[str, Texts], translations: dict) -> dict:
    """Return a file's content with the UI's texts, no more and no less.

    Args:
        texts: The texts, from :func:`collect`.
        translations: The file's content.

    Returns:
        The new content: known translations kept, new ones empty.
    """
    return {
        section: {
            text: translations.get(section, {}).get(
                text, ["", ""] if plural else ""
            )
            for text, plural in wanted.items()
        }
        for section, wanted in texts.items()
    }


def main() -> int:
    """Check or update the files of translations.

    Returns:
        1 if a text is not translated or an entry not used, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--update", action="store_true", help="add and drop entries"
    )
    arguments = parser.parse_args()
    texts = collect()
    failed = False
    for path in sorted(LOCALES.glob("*.json")):
        translations = read(path)
        if arguments.update:
            translations = updated(texts, translations)
            path.write_text(
                json.dumps(translations, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        for line in problems(texts, translations):
            failed = True
            print(f"{path.name}: {line}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
