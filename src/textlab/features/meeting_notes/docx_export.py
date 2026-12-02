"""Word (.docx) copies of the downloadable Markdown documents.

The downloads are written as Markdown first (:func:`with_footnotes`,
:func:`format_summary_document`); :func:`write_docx` converts that Markdown
with pandoc, so the Word file has the same headings, lists, tables and
emphasis, and the citations become real Word footnotes.

pandoc comes with the ``pypandoc_binary`` package in the image's main
environment, so nothing else needs to be installed.
"""

from __future__ import annotations

from pathlib import Path

#: How pandoc reads the Markdown: CommonMark, as the web UI renders model
#: output, plus the footnotes the downloads use and the tables and
#: strikethrough models write.
MARKDOWN_FORMAT = "commonmark+footnotes+pipe_tables+strikeout"

#: ``--sandbox`` keeps pandoc from reading files or fetching URLs, so an
#: image link a model wrote is never downloaded; the image's text is
#: kept instead.
PANDOC_ARGS = ("--sandbox",)


def write_docx(markdown: str, target: Path) -> None:
    """Write Markdown as a Word document.

    Args:
        markdown: The document, as the Markdown downloads hold it.
        target: The ``.docx`` file to write; it is replaced if it exists.

    Raises:
        OSError: If pandoc cannot be found.
        RuntimeError: If pandoc fails to convert the document.
    """
    # Imported here: pypandoc is only in the image, not in the lint
    # environment, and only this function needs it.
    import pypandoc

    pypandoc.convert_text(
        markdown,
        "docx",
        format=MARKDOWN_FORMAT,
        outputfile=str(target),
        extra_args=list(PANDOC_ARGS),
    )
