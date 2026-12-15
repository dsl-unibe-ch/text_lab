"""The session's outputs: the files of every finished job, as one ZIP.

Everything a session made lives in its app and its workspace and is
deleted when the Slurm job ends. The status bar therefore offers the
outputs of all jobs at once (``templates/jobs/outputs_button.html``), and
``static/js/components/session.js`` warns in the session's last minutes
that they are about to go.

The ZIP holds one folder per finished job that lists files to download
(:attr:`jobs.Job.has_outputs`), oldest first, named after the tool and the
job's title, such as ``01 Transcription - interview.mp3``. A ``README.txt``
lists the folders and what was left out: jobs still waiting or running, and
files that could not be packed. Files the cards do not list, such as the
recording a player plays, are left out too.
"""

from __future__ import annotations

import logging
import re
import time
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from textlab.common.storage import remove_tree
from textlab.ui.web import pages
from textlab.ui.web.auth import protected_router
from textlab.ui.web.i18n import gettext as _
from textlab.ui.web.jobs import (
    Download,
    Job,
    content_disposition,
    runner_of,
)

LOGGER = logging.getLogger(__name__)

#: Workspace area where the ZIP is packed; it is deleted once sent.
WORKSPACE_AREA = "web-outputs"

#: Name of the file in the ZIP that lists its contents.
README_NAME = "README.txt"

#: Longest name of a folder or file in the ZIP, in characters.
NAME_LIMIT = 80

#: File types that are compressed already; they are stored as they are.
COMPRESSED_SUFFIXES = frozenset(
    {
        ".7z",
        ".docx",
        ".gif",
        ".gz",
        ".jpeg",
        ".jpg",
        ".m4a",
        ".mp3",
        ".mp4",
        ".ogg",
        ".png",
        ".pptx",
        ".webp",
        ".xlsx",
        ".zip",
    }
)

#: Characters that are not allowed in file names on some systems.
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')


def safe_name(text: str, *, limit: int = NAME_LIMIT) -> str:
    """Return ``text`` as a file or folder name that works everywhere.

    Characters that Windows, macOS or Linux do not allow become ``_``,
    runs of white space one space, and a name that is too long is cut,
    keeping its extension.

    Args:
        text: The name, such as a job's title.
        limit: The longest name, in characters.

    Returns:
        The name; ``"_"`` if nothing is left of it.
    """
    name = _UNSAFE.sub("_", " ".join(text.split())).strip(" .")
    if len(name) > limit:
        stem, dot, suffix = name.rpartition(".")
        if dot and stem and len(suffix) < limit // 4:
            stem = stem[: limit - len(suffix) - 1].rstrip(" .")
            name = f"{stem}.{suffix}"
        else:
            name = name[:limit].rstrip(" .")
    return name or "_"


def unique_name(name: str, taken: set[str]) -> str:
    """Return ``name``, numbered if it is taken already, and take it.

    Args:
        name: The name wanted.
        taken: The names used so far (compared without case, as on
            Windows and macOS); the returned name is added.

    Returns:
        ``name``, or ``name (2)``, ``name (3)`` and so on before its
        extension.
    """
    stem, dot, suffix = name.rpartition(".")
    if not dot or not stem:
        stem, dot, suffix = name, "", ""
    candidate, number = name, 1
    while candidate.casefold() in taken:
        number += 1
        candidate = f"{stem} ({number}){dot}{suffix}"
    taken.add(candidate.casefold())
    return candidate


def archive_name(now: float | None = None) -> str:
    """Return the name the ZIP is saved under.

    Args:
        now: The time of the download; defaults to the current time.

    Returns:
        A name such as ``text-lab-outputs-2026-12-10-1432.zip``.
    """
    stamp = time.strftime("%Y-%m-%d-%H%M", time.localtime(now))
    return f"text-lab-outputs-{stamp}.zip"


def _clock(seconds: float | None) -> str:
    """Return a time as ``2026-12-10 14:32``, or ``-`` if unknown."""
    if seconds is None:
        return "-"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


def _add(archive: zipfile.ZipFile, item: Download, arcname: str) -> None:
    """Add one download to the archive, bringing it up to date first.

    Raises:
        OSError: If its file cannot be read, for example because its job
            was removed meanwhile.
        FileNotFoundError: If it has neither a file nor data.
    """
    if item.prepare is not None:
        item.prepare()
    compression = (
        zipfile.ZIP_STORED
        if Path(arcname).suffix.lower() in COMPRESSED_SUFFIXES
        else zipfile.ZIP_DEFLATED
    )
    if item.path is not None:
        archive.write(item.path, arcname, compress_type=compression)
    elif item.data is not None:
        archive.writestr(arcname, item.data, compress_type=compression)
    else:
        raise FileNotFoundError(f"{item.name} has no content.")


def pack(
    jobs: Sequence[Job],
    target: Path,
    *,
    label: Callable[[str], str] = pages.page_label,
    now: float | None = None,
    session_end: float | None = None,
) -> int:
    """Write the outputs of ``jobs`` into a ZIP file.

    Args:
        jobs: The session's listed jobs, oldest first. Those with outputs
            get a folder; those still waiting or running are named in the
            README.
        target: The ZIP file to write.
        label: Returns the name of a job's tool from its page id.
        now: The time of the download, for the README.
        session_end: When the session ends, for the README.

    Returns:
        The number of files packed, without the README.
    """
    now = time.time() if now is None else now
    folders: list[str] = []
    left_out: list[str] = []
    packed = 0
    taken_folders: set[str] = set()
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for job in jobs:
            tool = label(job.page)
            if job.active:
                left_out.append(
                    f"- {job.title} ({tool}): still {job.state.value}. "
                    "Download its files from its page when it is done."
                )
                continue
            if not job.has_outputs:
                continue
            number = len(folders) + 1
            folder = unique_name(
                safe_name(f"{number:02d} {tool} - {job.title}"), taken_folders
            )
            lines = [folder, f"   Finished {_clock(job.finished)}"]
            taken_files: set[str] = set()
            for item in job.listed_downloads:
                name = unique_name(safe_name(item.name), taken_files)
                try:
                    _add(archive, item, f"{folder}/{name}")
                except Exception as error:  # noqa: BLE001 - keep the rest.
                    LOGGER.warning(
                        "Session outputs: %s of job %s not packed: %s",
                        item.name,
                        job.id,
                        error,
                    )
                    left_out.append(
                        f"- {item.name} of {job.title} ({tool}): could not "
                        "be packed. Try its download on the job's page."
                    )
                    continue
                packed += 1
                lines.append(f"   {name}  ({item.label})")
            folders.append("\n".join(lines))
        archive.writestr(
            README_NAME, _readme(folders, left_out, now, session_end)
        )
    return packed


def _readme(
    folders: list[str],
    left_out: list[str],
    now: float,
    session_end: float | None,
) -> str:
    """Return the text of the README that lists the ZIP's contents."""
    parts = [
        "Text Lab: outputs of the session",
        "",
        f"Downloaded {_clock(now)}."
        + (
            f" The session ends {_clock(session_end)}."
            if session_end is not None
            else ""
        ),
        "Text Lab deletes all results and files of a session when it ends.",
        "",
        "One folder per finished job, oldest first:",
        "",
        "\n\n".join(folders) if folders else "(none)",
    ]
    if left_out:
        parts += ["", "Not included:", "", *left_out]
    parts += [
        "",
        "AI models can produce inaccurate or misleading output. Please "
        "review all results before you use them in your research.",
    ]
    return "\n".join(parts) + "\n"


router = protected_router()


@router.get("/outputs")
def download_outputs(request: Request) -> FileResponse:
    """Send the outputs of the session's finished jobs as one ZIP.

    The route runs in a worker thread (it is not ``async``): packing large
    files and bringing downloads up to date may take a moment. The ZIP is
    packed in the workspace and deleted once it is sent.

    Args:
        request: The current request.

    Returns:
        The ZIP, as an attachment.

    Raises:
        HTTPException: If no job has finished with files yet (404).
    """
    runner = runner_of(request)
    jobs = runner.jobs(listed=True)
    if not any(job.has_outputs for job in jobs):
        raise HTTPException(
            status_code=404,
            detail=_("No job has finished with files to download yet."),
        )
    now = time.time()
    name = archive_name(now)
    folder = runner.workspace.make_temp_dir(WORKSPACE_AREA, prefix="zip-")
    try:
        pack(
            jobs,
            folder / name,
            now=now,
            session_end=request.app.state.settings.session_end,
        )
    except BaseException:
        remove_tree(folder)
        raise
    return FileResponse(
        folder / name,
        media_type="application/zip",
        headers={"Content-Disposition": content_disposition(name)},
        background=BackgroundTask(remove_tree, folder),
    )
