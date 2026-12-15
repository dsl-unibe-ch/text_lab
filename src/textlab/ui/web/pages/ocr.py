"""The OCR page: text, tables and figures from scans, photos and PDFs.

One page for the OCR tools, chosen with a switcher; each has its own form
and route, and their jobs share the list below:

- **Standard**, the default: one PDF or image, or a ZIP of them read as
  a batch, by the automatic pipeline (``features.ocr.service``): pages
  with a usable text layer are read from it, the others by the
  recognition model. The result shows each page beside its text, with the
  regions outlined on the page; the tables, the figures and the models
  used; and every download. A batch gives a ZIP with a folder per file,
  and an overview.
- **Choose an engine**: the same files, read by one engine the user picks
  (EasyOCR, PaddleOCR, OlmOCR, GLM-OCR), with its language or what to
  read. The result shows each page beside its text; the lines an engine
  found are outlined on the page, and tables an engine wrote are shown as
  tables.

- **Historic handwriting** (:mod:`.ocr_handwriting`) and **Hugging Face
  model** (:mod:`.ocr_huggingface`), in modules of their own; this page
  draws their forms with what their ``form_context`` gives.

Survey extraction is left out of the web UI (see the web UI plan).
"""

from __future__ import annotations

import dataclasses
import re
from functools import partial
from pathlib import Path, PurePosixPath

from fastapi import Request
from fastapi.responses import HTMLResponse
from markupsafe import Markup
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData

from textlab.common import gpu_manager
from textlab.common.progress import Progress
from textlab.features.ocr import service
from textlab.ui.web import uploads
from textlab.ui.web.auth import Checked, protected_router
from textlab.ui.web.i18n import (
    N_,
    named_languages,
    ngettext,
    ngettext_noop,
)
from textlab.ui.web.i18n import gettext as _
from textlab.ui.web.jobs import Download, JobContext, render_card, runner_of
from textlab.ui.web.pages import ocr_handwriting, ocr_huggingface
from textlab.ui.web.render import renderer

router = protected_router()

#: The page's id, which also names its jobs.
PAGE = "ocr"

#: The OCR tools: their switcher value and name.
OCR_TOOLS = (
    ("standard", N_("Standard")),
    ("engine", N_("Choose an engine")),
    ("handwriting", N_("Historic handwriting")),
    ("huggingface", N_("Hugging Face model")),
)

#: What the Standard and engine tools read: documents and images, or a ZIP.
DOCUMENT_EXTENSIONS = (*service.INPUT_EXTENSIONS, ".zip")

#: The searchable PDF's language value when it is detected per page.
DETECT = "auto"

#: The engine tool's form: the engine's field.
ENGINE_FIELD = "engine"

#: The region types: their name, and how a count of them reads (in
#: English; :func:`region_label` and :func:`region_count` translate).
REGION_LABELS = {
    "text": (
        N_("Text"),
        *ngettext_noop("%(count)s text block", "%(count)s text blocks"),
    ),
    "title": (
        N_("Title"),
        *ngettext_noop("%(count)s title", "%(count)s titles"),
    ),
    "table": (
        N_("Table"),
        *ngettext_noop("%(count)s table", "%(count)s tables"),
    ),
    "figure": (
        N_("Figure"),
        *ngettext_noop("%(count)s figure", "%(count)s figures"),
    ),
    "formula": (
        N_("Formula"),
        *ngettext_noop("%(count)s formula", "%(count)s formulas"),
    ),
    "footnote": (
        N_("Footnote"),
        *ngettext_noop("%(count)s footnote", "%(count)s footnotes"),
    ),
    "header": (
        N_("Header"),
        *ngettext_noop("%(count)s header", "%(count)s headers"),
    ),
    "footer": (
        N_("Footer"),
        *ngettext_noop("%(count)s footer", "%(count)s footers"),
    ),
    "seal": (
        N_("Seal"),
        *ngettext_noop("%(count)s seal", "%(count)s seals"),
    ),
    "checkbox": (
        N_("Check box"),
        *ngettext_noop("%(count)s check box", "%(count)s check boxes"),
    ),
    "list": (
        N_("List"),
        *ngettext_noop("%(count)s list", "%(count)s lists"),
    ),
    "reference": (
        N_("Reference"),
        *ngettext_noop("%(count)s reference", "%(count)s references"),
    ),
    "other": (
        N_("Other"),
        *ngettext_noop("%(count)s other region", "%(count)s other regions"),
    ),
}


def region_label(region_type: str) -> str:
    """Return a region type's name.

    Args:
        region_type: The type, such as ``"table"``.

    Returns:
        For example "Table".
    """
    if region_type in REGION_LABELS:
        return _(REGION_LABELS[region_type][0])
    return region_type.capitalize()


def region_count(region_type: str, count: int) -> str:
    """Return how many regions of a type there are, for people.

    Args:
        region_type: The type, such as ``"text"``.
        count: How many there are.

    Returns:
        For example "12 text blocks" or "1 table".
    """
    if region_type not in REGION_LABELS:
        return f"{count} {region_type}"
    _label, one, many = REGION_LABELS[region_type]
    return ngettext(one, many, count, count=count)


def region_counts(counts: dict[str, int]) -> list[str]:
    """Return counts of regions, the most frequent first.

    Args:
        counts: How many regions there are of each type.

    Returns:
        For example ``["12 text blocks", "2 tables"]``.
    """
    return [
        region_count(kind, count)
        for kind, count in sorted(
            counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]


@dataclasses.dataclass(frozen=True)
class EngineChoice:
    """A manual engine, as the engine form offers it.

    Attributes:
        name: Its name, the form's value for it.
        slug: Its name in field names and ids, such as ``"glm_ocr"``.
        description: What it is good at.
        languages: The languages to choose from, as name and code, by
            name in the language of the request; empty when it has no
            choice.
        language: The code of the language chosen first.
        modes: What it can be asked to read; empty when there is no
            choice.
        problem: Why it cannot run now, or ``None``.
    """

    name: str
    slug: str
    description: str
    languages: tuple[tuple[str, str], ...]
    language: str
    modes: tuple[str, ...]
    problem: str | None

    @property
    def language_field(self) -> str:
        """The form field of its language."""
        return f"language_{self.slug}"

    @property
    def mode_field(self) -> str:
        """The form field of what to read."""
        return f"mode_{self.slug}"


def engine_slug(name: str) -> str:
    """Return an engine's name as it is used in field names and ids.

    Args:
        name: The engine's name, such as "GLM-OCR".

    Returns:
        For example ``"glm_ocr"``.
    """
    return re.sub(r"\W+", "_", name.lower()).strip("_")


def engine_choice(name: str) -> EngineChoice:
    """Return how the engine form offers an engine.

    Args:
        name: A key of ``service.ENGINES``.

    Returns:
        The engine's choice, with whether it can run now.
    """
    engine = service.ENGINES[name]
    languages = tuple(
        (label, code) for code, label in named_languages(engine.languages)
    )
    language = ""
    if engine.languages:
        label = engine.default_language
        if label not in engine.languages:
            label = next(iter(engine.languages))
        language = engine.languages[label]
    return EngineChoice(
        name=name,
        slug=engine_slug(name),
        description=engine.description,
        languages=languages,
        language=language,
        modes=tuple(engine.modes),
        problem=engine.problem(),
    )


def engine_setting(name: str, options: service.EngineOptions) -> str:
    """Return what an engine was asked to read with, for people.

    Args:
        name: The engine's name.
        options: Its settings.

    Returns:
        The language's name or the mode, in English, or "" for an engine
        without either.
    """
    engine = service.ENGINES[name]
    if engine.modes:
        return options.mode
    for label, code in engine.languages.items():
        if code == options.language:
            return label
    return ""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.get("/ocr")
def page(request: Request) -> HTMLResponse:
    """Show the OCR tools and the session's OCR jobs.

    Args:
        request: The current request.

    Returns:
        The page.
    """
    jobs = runner_of(request).jobs(PAGE)
    return renderer(request).response(
        request,
        "ocr/page.html",
        page_id=PAGE,
        ocr_tools=OCR_TOOLS,
        accept=",".join(DOCUMENT_EXTENSIONS),
        formats=_(
            "%(formats)s, or a ZIP of them",
            formats=uploads.format_names(service.INPUT_EXTENSIONS),
        ),
        languages=named_languages(service.TESSERACT_LANGUAGES),
        engines=[engine_choice(name) for name in service.ENGINES],
        **ocr_handwriting.form_context(),
        **ocr_huggingface.form_context(),
        cards=Markup("".join(render_card(request, job) for job in jobs[::-1])),
    )


@router.post("/ocr/standard")
async def standard(request: Request, session: Checked) -> HTMLResponse:
    """Read a document, an image or a ZIP of them with the standard tool.

    Args:
        request: The form: ``file``, and the options ``searchable_pdf``,
            ``ocr_lang``, ``highest_quality`` and ``describe_images``.
        session: The session, with its CSRF token checked.

    Returns:
        The new job's card.

    Raises:
        UploadError: If the file is missing or of another type, or an
            option is not valid.
    """
    form = await uploads.read_form(request, max_files=1)
    upload = uploads.single_file(form, "file", suffixes=DOCUMENT_EXTENSIONS)
    options = read_options(form)
    name = uploads.display_name(upload)
    batch = PurePosixPath(name).suffix.lower() == ".zip"
    runner = runner_of(request)
    job = runner.create(
        title=name,
        page=PAGE,
        gpu=gpu_manager.OCR,
        result_template="ocr/batch_result.html"
        if batch
        else "ocr/result.html",
    )
    try:
        path = await run_in_threadpool(uploads.save, upload, job.inputs)
    except BaseException:
        runner.discard(job)
        raise
    work = read_archive if batch else read_document
    runner.submit(job, partial(work, path, name, options))
    return HTMLResponse(render_card(request, job))


@router.post("/ocr/engine")
async def engine(request: Request, session: Checked) -> HTMLResponse:
    """Read a document, an image or a ZIP of them with a chosen engine.

    Args:
        request: The form: ``file``, ``engine``, and the engine's
            ``language_<slug>`` or ``mode_<slug>``.
        session: The session, with its CSRF token checked.

    Returns:
        The new job's card.

    Raises:
        UploadError: If the file is missing or of another type, the engine
            cannot run, or a setting is not valid.
    """
    form = await uploads.read_form(request, max_files=1)
    upload = uploads.single_file(form, "file", suffixes=DOCUMENT_EXTENSIONS)
    name, options = read_engine_options(form)
    title = uploads.display_name(upload)
    batch = PurePosixPath(title).suffix.lower() == ".zip"
    runner = runner_of(request)
    job = runner.create(
        title=title,
        page=PAGE,
        gpu=gpu_manager.OCR,
        ollama_model=service.ENGINES[name].ollama_model,
        result_template="ocr/engine_batch_result.html"
        if batch
        else "ocr/engine_result.html",
    )
    try:
        path = await run_in_threadpool(uploads.save, upload, job.inputs)
    except BaseException:
        runner.discard(job)
        raise
    work = read_archive_with_engine if batch else read_with_engine
    runner.submit(job, partial(work, path, title, name, options))
    return HTMLResponse(render_card(request, job))


def read_engine_options(form: FormData) -> tuple[str, service.EngineOptions]:
    """Read the chosen engine and its settings from the form.

    Args:
        form: The form.

    Returns:
        The engine's name and its settings; no previews are drawn, as the
        result shows the page images and outlines itself.

    Raises:
        UploadError: If the engine is not one offered or cannot run now, or
            its language or mode is not one offered.
    """
    name = str(form.get(ENGINE_FIELD) or "")
    if name not in service.ENGINES:
        raise uploads.UploadError(_("Choose an engine from the list."))
    choice = engine_choice(name)
    if choice.problem:
        raise uploads.UploadError(
            _(
                "%(name)s cannot run now. %(reason)s",
                name=name,
                reason=choice.problem,
            )
        )
    language, mode = service.EngineOptions().language, ""
    if choice.languages:
        language = str(form.get(choice.language_field) or choice.language)
        if language not in dict(choice.languages).values():
            raise uploads.UploadError(
                _("Choose the document's language from the list.")
            )
    if choice.modes:
        mode = str(form.get(choice.mode_field) or choice.modes[0])
        if mode not in choice.modes:
            raise uploads.UploadError(_("Choose what to read from the list."))
    return name, service.EngineOptions(
        language=language, mode=mode, previews=False
    )


def read_options(form: FormData) -> service.OcrOptions:
    """Read the automatic pipeline's options from the form.

    Args:
        form: The form.

    Returns:
        The options; survey extraction is never asked for.

    Raises:
        UploadError: If the language is not one offered.
    """
    searchable = bool(form.get("searchable_pdf"))
    language = service.DEFAULT_TESSERACT_LANG
    if searchable:
        language = str(form.get("ocr_lang") or DETECT)
        if language != DETECT and (
            language not in service.TESSERACT_LANGUAGES.values()
        ):
            raise uploads.UploadError(
                _("Choose the document's language from the list.")
            )
    return service.OcrOptions(
        native_fast_lane=not form.get("highest_quality"),
        describe_images=bool(form.get("describe_images")),
        searchable_pdf=searchable,
        ocr_lang=language,
    )


# ---------------------------------------------------------------------------
# The jobs' work
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Recognized:
    """A document read by the automatic pipeline: what its result shows.

    Attributes:
        document: The saved document: pages, regions, tables, figures.
        options: The options it was read with.
    """

    document: service.SavedDocument
    options: service.OcrOptions

    @property
    def counts(self) -> list[str]:
        """The regions found, most frequent first: "12 text blocks"."""
        return region_counts(self.document.summary.get("region_counts", {}))

    @property
    def notices(self) -> list[str]:
        """What to check in the result."""
        summary = self.document.summary
        found = []
        if summary.get("n_uncertain_marks"):
            count = summary["n_uncertain_marks"]
            found.append(
                ngettext(
                    "%(count)s check box or mark could not be read with "
                    "certainty.",
                    "%(count)s check boxes or marks could not be read with "
                    "certainty.",
                    count,
                    count=count,
                )
            )
        if summary.get("n_markup_disagreements"):
            count = summary["n_markup_disagreements"]
            found.append(
                ngettext(
                    "For %(count)s mark, the text recognition and the shape "
                    "of the mark disagree; the text was kept.",
                    "For %(count)s marks, the text recognition and the shape "
                    "of the mark disagree; the text was kept.",
                    count,
                    count=count,
                )
            )
        return found

    def label(self, region_type: str) -> str:
        """Return the name of a region type.

        Args:
            region_type: The type, such as ``"title"``.

        Returns:
            Its name, such as "Title".
        """
        return region_label(region_type)

    def types(self, saved_page: service.SavedPage) -> list[str]:
        """Return the region types outlined on a page, for its legend.

        Args:
            saved_page: The page.

        Returns:
            The types, in the order of :data:`REGION_LABELS`.
        """
        present = {region.type for region in saved_page.regions if region.box}
        return [kind for kind in REGION_LABELS if kind in present]


@dataclasses.dataclass(frozen=True)
class ReadArchive:
    """A ZIP read by the automatic pipeline: an overview of its files.

    Attributes:
        files: Each file's overview.
        seconds: How long the batch took.
        options: The options it was read with.
    """

    files: tuple[service.BatchFile, ...]
    seconds: float
    options: service.OcrOptions

    @property
    def pages(self) -> int:
        """How many pages the files have in all."""
        return sum(item.pages for item in self.files)

    def counts(self, item: service.BatchFile) -> str:
        """Return a file's regions, most frequent first.

        Args:
            item: The file.

        Returns:
            For example "12 text blocks, 2 tables".
        """
        return ", ".join(region_counts(item.region_counts))


def read_document(
    path: Path,
    name: str,
    options: service.OcrOptions,
    context: JobContext,
) -> Recognized:
    """Read one PDF or image and offer every output.

    Args:
        path: The upload, in the job's inputs.
        name: Its name as uploaded.
        options: How to read it.
        context: The job's context.

    Returns:
        The document to show.
    """
    context.report(Progress("Starting", 0.0))
    result = service.recognize_document(
        name,
        path.read_bytes(),
        options,
        on_progress=context.report,
        cancel=context.cancel,
    )
    context.report(Progress("Saving the results", 1.0))
    saved = service.save_document(result, context.outputs)
    for item in saved.files:
        context.offer(
            Download(
                item.name,
                item.label,
                item.media_type,
                path=item.path,
                listed=item.listed,
            )
        )
    return Recognized(document=saved, options=options)


def read_archive(
    path: Path,
    name: str,
    options: service.OcrOptions,
    context: JobContext,
) -> ReadArchive:
    """Read every document and image in a ZIP, and offer the result ZIP.

    Args:
        path: The ZIP, in the job's inputs.
        name: Its name as uploaded.
        options: How to read the files.
        context: The job's context.

    Returns:
        The overview of the files.
    """
    context.report(Progress("Unpacking the archive", 0.0))
    result = service.recognize_batch(
        path, options, on_progress=context.report, cancel=context.cancel
    )
    target = context.outputs / f"{PurePosixPath(name).stem}_ocr.zip"
    target.write_bytes(result.zip_bytes)
    context.offer(
        Download(
            target.name, N_("All results"), "application/zip", path=target
        )
    )
    return ReadArchive(
        files=tuple(result.files), seconds=result.elapsed, options=options
    )


@dataclasses.dataclass(frozen=True)
class EngineRead:
    """A document read by a chosen engine: what its result shows.

    Attributes:
        run: The saved run: its pages, lines, tables and files.
        setting: The language or what was read, or "".
    """

    run: service.SavedEngineRun
    setting: str


@dataclasses.dataclass(frozen=True)
class EngineArchive:
    """A ZIP read by a chosen engine: an overview of its files.

    Attributes:
        engine: The engine's name.
        setting: The language or what was read, or "".
        files: Each file's overview.
        seconds: How long the batch took.
    """

    engine: str
    setting: str
    files: tuple[service.EngineBatchFile, ...]
    seconds: float

    @property
    def pages(self) -> int:
        """How many pages the engine returned, for all files."""
        return sum(item.pages for item in self.files)


def read_with_engine(
    path: Path,
    title: str,
    name: str,
    options: service.EngineOptions,
    context: JobContext,
) -> EngineRead:
    """Read one PDF or image with a chosen engine and offer the outputs.

    Args:
        path: The upload, in the job's inputs.
        title: Its name as uploaded.
        name: The engine's name.
        options: Its settings.
        context: The job's context.

    Returns:
        The run to show.
    """
    context.report(Progress(f"Starting {name}", 0.0))
    run = service.recognize_with_engine(
        title,
        path.read_bytes(),
        name,
        options,
        on_progress=context.report,
        cancel=context.cancel,
    )
    context.report(Progress("Saving the results", 1.0))
    saved = service.save_engine_run(run, title, context.outputs)
    for item in saved.files:
        context.offer(
            Download(
                item.name,
                item.label,
                item.media_type,
                path=item.path,
                listed=item.listed,
            )
        )
    return EngineRead(run=saved, setting=engine_setting(name, options))


def read_archive_with_engine(
    path: Path,
    title: str,
    name: str,
    options: service.EngineOptions,
    context: JobContext,
) -> EngineArchive:
    """Read every document and image in a ZIP with a chosen engine.

    Args:
        path: The ZIP, in the job's inputs.
        title: Its name as uploaded.
        name: The engine's name.
        options: Its settings.
        context: The job's context.

    Returns:
        The overview of the files.
    """
    context.report(Progress("Unpacking the archive", 0.0))
    batch = service.recognize_batch_with_engine(
        path,
        name,
        options,
        on_progress=context.report,
        cancel=context.cancel,
    )
    stem = PurePosixPath(title).stem
    target = context.outputs / f"{stem}_{engine_slug(name)}.zip"
    target.write_bytes(batch.zip_bytes)
    context.offer(
        Download(
            target.name, N_("All results"), "application/zip", path=target
        )
    )
    return EngineArchive(
        engine=name,
        setting=engine_setting(name, options),
        files=batch.files,
        seconds=batch.seconds,
    )
