"""Rules for the web UI's code, templates and static files.

- Pages import from the features only their ``service`` modules, and only
  the names those export in ``__all__``.
- Templates hold no scripts or styles of their own (the Content Security
  Policy would block them) and no emojis.
- Every icon and static file a template names exists.
- Every style sheet and script is linked where it belongs.
- Text in view beside the controls is short, and links to the user guide
  lead to a page and heading that exist.
- The dark colours are the same for the system setting and the switch.
- The vendored files are the ones checked against the registry.
"""

import ast
import hashlib
import re
from pathlib import Path

import pytest

from textlab.ui.web import pages
from textlab.ui.web.render import ICONS_DIR, STATIC_DIR, TEMPLATES_DIR

WEB = Path(pages.__file__).resolve().parents[1]
PAGE_MODULES = sorted((WEB / "pages").glob("*.py"))
TEMPLATES = sorted(TEMPLATES_DIR.rglob("*.html"))
TEMPLATE_IDS = [str(path.relative_to(TEMPLATES_DIR)) for path in TEMPLATES]
#: The UI's own style sheets: css/ with components/ and pages/.
STYLE_SHEETS = sorted((STATIC_DIR / "css").rglob("*.css"))
#: The UI's own scripts: js/ with core/, components/ and pages/.
SCRIPTS = sorted((STATIC_DIR / "js").rglob("*.js"))

#: Ranges of emoji and pictographs.
EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️]")


def feature_imports(path):
    """Return (module, [(name, local name)]) of a page's feature imports."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "textlab.features"
        ):
            found.append(
                (
                    node.module,
                    [(a.name, a.asname or a.name) for a in node.names],
                )
            )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("textlab.features"):
                    found.append((alias.name, []))
    return found


def attributes_read(path, local_name):
    """Return the names a page module reads as ``local_name.<name>``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == local_name
    }


@pytest.mark.parametrize("path", PAGE_MODULES, ids=lambda path: path.name)
def test_pages_use_only_the_services_exports(path):
    import importlib

    for module, names in feature_imports(path):
        if module.endswith(".service"):
            service = importlib.import_module(module)
            imported = {name for name, _ in names}
            assert imported <= set(service.__all__), (module, imported)
            continue
        # "from textlab.features.x import service [as y]" is the other way;
        # then only the exported names are read from it.
        assert [name for name, _ in names] == ["service"], (
            f"{path.name} imports {module}"
        )
        service = importlib.import_module(f"{module}.service")
        used = attributes_read(path, names[0][1])
        assert used <= set(service.__all__), used - set(service.__all__)


@pytest.mark.parametrize("path", TEMPLATES, ids=TEMPLATE_IDS)
def test_templates_hold_no_scripts_styles_or_emojis(path):
    text = path.read_text(encoding="utf-8")
    for tag in re.findall(r"<script\b[^>]*>", text):
        assert "src=" in tag, f"inline script in {path.name}"
    assert not re.search(r"\son[a-z]+\s*=", text), "inline event handler"
    assert not re.search(r"\sstyle\s*=", text), "inline style"
    assert "<style" not in text
    assert "javascript:" not in text
    assert not EMOJI.search(text), "emoji"


def test_every_icon_named_exists_and_no_other_is_vendored():
    names = set()
    for path in TEMPLATES:
        names |= set(re.findall(r'icon\("([a-z0-9-]+)"', path.read_text()))
    vendored = {path.stem for path in ICONS_DIR.glob("*.svg")}
    assert names == vendored


def test_every_static_file_named_exists():
    for path in TEMPLATES:
        for name in re.findall(r"static\('([^']+)'\)", path.read_text()):
            assert (STATIC_DIR / name).is_file(), (path.name, name)


def test_every_file_a_style_sheet_names_exists():
    for sheet in STYLE_SHEETS:
        for name in re.findall(r'url\("([^"]+)"\)', sheet.read_text()):
            assert (sheet.parent / name).resolve().is_file(), (
                sheet.name,
                name,
            )


def test_preloaded_fonts_are_the_ones_the_style_sheet_uses():
    head = (TEMPLATES_DIR / "partials" / "head.html").read_text()
    fonts = (STATIC_DIR / "css" / "fonts.css").read_text()
    preloaded = re.findall(
        r'href="\{\{ root \}\}/static/([^"]+\.woff2)"', head
    )
    assert preloaded
    for name in preloaded:
        assert f'url("../{name}")' in fonts


def test_static_files_hold_no_emojis():
    for path in STATIC_DIR.rglob("*"):
        if (
            path.suffix in {".css", ".js", ".svg"}
            and "vendor" not in path.parts
        ):
            assert not EMOJI.search(path.read_text(encoding="utf-8")), path


def test_dark_colours_are_the_same_for_the_system_and_the_switch():
    css = (STATIC_DIR / "css" / "tokens.css").read_text()

    def block(selector):
        start = css.index("{", css.index(selector)) + 1
        return sorted(
            line.strip()
            for line in css[start : css.index("}", start)].splitlines()
            if line.strip()
        )

    assert block(':root[data-theme="dark"]') == block(
        ':root:not([data-theme="light"])'
    )


def test_vendored_htmx_is_the_checked_release():
    content = (STATIC_DIR / "vendor" / "htmx-2.0.11.min.js").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    assert digest in (STATIC_DIR / "vendor" / "README.md").read_text()


def test_vendored_plotly_is_the_checked_release():
    folder = STATIC_DIR / "vendor" / "plotly-3.7.0"
    content = (folder / "plotly-strict.min.js").read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    assert digest in (STATIC_DIR / "vendor" / "README.md").read_text()


def test_vendored_vis_network_is_the_checked_release():
    folder = STATIC_DIR / "vendor" / "vis-network-9.1.2"
    readme = (STATIC_DIR / "vendor" / "README.md").read_text()
    for name in ("vis-network.min.js", "vis-network.min.css"):
        digest = hashlib.sha256((folder / name).read_bytes()).hexdigest()
        assert digest in readme, name


def test_plotly_style_sheet_is_read_from_its_bundle():
    import subprocess
    import sys

    folder = STATIC_DIR / "vendor" / "plotly-3.7.0"
    script = WEB.parents[3] / "scripts" / "plotly_css.py"
    written = subprocess.run(
        [sys.executable, str(script), str(folder / "plotly-strict.min.js")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert written == (folder / "plotly.css").read_text()
    assert ".js-plotly-plot .plotly .modebar" in written


def test_vendored_icons_are_unchanged_lucide_files():
    for path in ICONS_DIR.glob("*.svg"):
        text = path.read_text()
        assert text.startswith("<!-- @license lucide-static v1.71.0 - ISC -->")
        assert "<script" not in text


def top_level_rules(css):
    """Return ``(selectors, body)`` of the rules outside ``@media`` blocks."""
    outside, depth, start = [], 0, 0
    for match in re.finditer(r"@media[^{]*\{|\{|\}", css):
        if match.group().startswith("@media"):
            if depth == 0:
                outside.append(css[start : match.start()])
            depth += 1
        elif match.group() == "{" and depth:
            depth += 1
        elif match.group() == "}" and depth:
            depth -= 1
            if depth == 0:
                start = match.end()
    outside.append(css[start:])
    text = re.sub(r"/\*.*?\*/", "", "".join(outside), flags=re.S)
    return [
        ({part.strip() for part in head.split(",")}, body)
        for head, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text)
    ]


def class_roots(css):
    """Return the classes that begin the rules of a style sheet."""
    text = re.sub(r"/\*.*?\*/", "", css, flags=re.S)
    return set(re.findall(r"^\s*\.([a-zA-Z][\w-]*)", text, flags=re.M))


def css_sections(path):
    """Return the sections of a style sheet, by their titles."""
    css = path.read_text()
    parts = re.split(r"^/\* ---- (.+?) -*\s*\*/\s*$", css, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_each_section_styles_classes_of_its_own():
    # Chat's thread once had the class "transcript", which the audio
    # player's list of passages has: it took that list's height limit and
    # its scrolling. So a class is styled in one section only. The
    # sections of layout.css may share classes: its narrow screens
    # section changes the frame.
    layout = STATIC_DIR / "css" / "layout.css"
    everything, checked = {}, {}
    for path in STYLE_SHEETS:
        for title, css in css_sections(path).items():
            assert title not in everything, f"two sections named {title}"
            everything[title] = css
            if path != layout:
                checked[title] = css
    assert {"Chat", "Visualize Data"} <= set(checked)
    # .main:has(> .chat) widens the page's frame for Chat only.
    allowed = {("Chat", "main")}
    for title, css in checked.items():
        for other, other_css in everything.items():
            if other == title:
                continue
            for name in class_roots(css) & class_roots(other_css):
                assert (title, name) in allowed, (title, other, name)


def test_every_style_sheet_is_linked_where_it_belongs():
    # The shared sheets are linked in head.html, for every page; a page's
    # own sheet (css/pages/) in its template's block "styles", which
    # comes after them, so it loads only there and wins where both set
    # the same property.
    head = (TEMPLATES_DIR / "partials" / "head.html").read_text()
    page_link = re.compile(r"static\('(css/pages/[^']+)'\)")
    pages_linked = {
        name
        for path in TEMPLATES
        for name in page_link.findall(path.read_text())
    }
    for path in STYLE_SHEETS:
        name = path.relative_to(STATIC_DIR).as_posix()
        if path.parent.name == "pages":
            assert name in pages_linked, name
            assert name not in head, name
        else:
            assert f"static('{name}')" in head, name


def test_every_script_is_linked_where_it_belongs():
    # The shared scripts are linked in base.html, for every page; a page's
    # own script (js/pages/) in its template's block "scripts", between
    # them and core/start.js, which starts them all and so comes last.
    # theme.js is linked in head.html, before the page is drawn.
    base = (TEMPLATES_DIR / "base.html").read_text()
    head = (TEMPLATES_DIR / "partials" / "head.html").read_text()
    page_link = re.compile(r"static\('(js/pages/[^']+)'\)")
    pages_linked = {
        name
        for path in TEMPLATES
        for name in page_link.findall(path.read_text())
    }
    for path in SCRIPTS:
        name = path.relative_to(STATIC_DIR).as_posix()
        if path.parent.name == "pages":
            assert name in pages_linked, name
            assert name not in base, name
        elif name == "js/theme.js":
            assert f"static('{name}')" in head, name
        else:
            assert f"static('{name}')" in base, name
    links = re.findall(r"static\('(js/[^']+)'\)|(\{% block scripts %\})", base)
    order = [name or block for name, block in links]
    assert order[0] == "js/core/textlab.js"
    assert order[-2:] == ["{% block scripts %}", "js/core/start.js"]


def class_attributes(text):
    """Return the classes a template's class attributes name.

    Returns:
        The class names, and the beginnings of names a template completes
        (``status--{{ state }}`` gives ``status--``).
    """
    names, beginnings = set(), set()
    for value in re.findall(r'\bclass="([^"]*)"', text):
        names |= set(re.findall(r"[A-Za-z][\w-]*", value))
        beginnings |= set(re.findall(r"([A-Za-z][\w-]*[-_])\{", value))
    return names, beginnings


def test_a_page_style_sheet_styles_only_its_own_templates():
    # A page's own sheet loads on that page only, so a class that another
    # page's templates, or shared ones, use belongs in a shared sheet. OCR's
    # tables once took their heads from Translation's documents.
    texts = {
        str(path.relative_to(TEMPLATES_DIR)): path.read_text()
        for path in TEMPLATES
    }
    includers = {}
    for name, text in texts.items():
        for target in re.findall(
            r'\{%-?\s*(?:include|import|from)\s+"([^"]+)"', text
        ):
            includers.setdefault(target, set()).add(name)
    # .main:has(> .chat) widens the page's frame for Chat only.
    allowed = {("chat.css", "main")}
    for sheet in sorted((STATIC_DIR / "css" / "pages").glob("*.css")):
        link = f"static('css/pages/{sheet.name}')"
        # The folders of the templates that link it (error.html has none),
        # and the templates only those include, such as Home's catalogue.
        places = {
            name.rsplit("/", 1)[0] + "/" if "/" in name else name
            for name, text in texts.items()
            if link in text
        }
        own = {
            name
            for name in texts
            if any(name == place or name.startswith(place) for place in places)
        }
        own |= {
            name
            for name in texts
            if includers.get(name) and includers[name] <= own
        }
        roots = class_roots(sheet.read_text())
        for name, text in texts.items():
            if name in own:
                continue
            used, beginnings = class_attributes(text)
            for root in roots - {n for s, n in allowed if s == sheet.name}:
                assert root not in used, (sheet.name, name, root)
                assert not any(root.startswith(b) for b in beginnings), (
                    sheet.name,
                    name,
                    root,
                )


#: The most characters of a line of help that is always in view.
HELP_LIMIT = 90
#: The classes of such lines.
HELP_CLASSES = "field__help|option__text|choice__text|sheet__note"
#: The user guide's folder and address.
GUIDE = WEB.parents[3] / "docs"
GUIDE_URL = "https://text-lab.dsl.unibe.ch/"


@pytest.mark.parametrize("path", TEMPLATES, ids=TEMPLATE_IDS)
def test_help_in_view_is_one_short_line(path):
    # Users found the forms crowded with small text. What a step is about
    # goes into the macro "help", behind an "i", or into the user guide.
    text = re.sub(r"\{#.*?#\}", "", path.read_text(), flags=re.S)
    for _tag, line in re.findall(
        rf'<(p|span)\b[^>]*class="(?:{HELP_CLASSES})\b[^"]*"[^>]*>(.*?)</\1>',
        text,
        flags=re.S,
    ):
        # Alternatives of an {% if %} are lines of their own.
        for part in re.split(r"\{%.*?%\}", line):
            shown = re.sub(r"<[^>]+>|\{\{.*?\}\}", "", part).strip()
            assert len(shown) <= HELP_LIMIT, shown


def test_help_cards_are_hidden_until_they_are_opened():
    # The browser hides a closed popover with "display: none"; a display
    # of ours on the card would show every card at once.
    css = (STATIC_DIR / "css" / "components" / "help.css").read_text()
    display = [
        selectors
        for selectors, body in top_level_rules(css)
        if "display:" in body and any("help__card" in s for s in selectors)
    ]
    assert display == [{".help__card:popover-open"}]


def guide_headings(page):
    """Return the anchors of a user guide page, as MkDocs makes them."""
    anchors = {""}
    for title in re.findall(r"^#+ (.+)$", page.read_text(), flags=re.M):
        kept = re.sub(r"[^\w\s-]", "", title).strip().lower()
        anchors.add(re.sub(r"[-\s]+", "-", kept))
    return anchors


def test_links_to_the_guide_lead_somewhere():
    links = set()
    for path in TEMPLATES:
        text = path.read_text()
        links |= set(re.findall(rf'"{GUIDE_URL}([^"{{]*)"', text))
        links |= set(
            re.findall(r'call help\((?:_\()?"[^"]+"\)?, "([^"]+)"', text)
        )
    assert len(links) > 10
    for link in links:
        name, _, anchor = link.partition("#")
        page = GUIDE / f"{name.strip('/') or 'index'}.md"
        assert page.is_file(), link
        assert anchor in guide_headings(page), link


def test_the_menu_button_is_hidden_on_wide_screens():
    # The index is always shown on wide screens; a Menu button there would
    # do nothing. The general button rule must not show it again.
    css = (STATIC_DIR / "css" / "layout.css").read_text()
    display = [
        re.search(r"display:\s*([a-z-]+)", body).group(1)
        for selectors, body in top_level_rules(css)
        if selectors & {".statusbar__menu", ".statusbar__button"}
        and "display:" in body
    ]
    assert display[-1] == "none"
