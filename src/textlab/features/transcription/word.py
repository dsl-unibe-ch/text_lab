"""The Word (.docx) export: a transcript to read, edit and quote from.

The other exports have a line per passage, which suits tables and
subtitles. In a document that would be tiring to read, so here the passages
of one speaker are joined into paragraphs. Above each paragraph stand the
speaker, when it changes, and the paragraph's time in the recording; a long
speech gets a new paragraph, and so a new time, about every minute.

python-docx is in the image's main environment, but not in the one the
transcription worker runs in, so it is imported when a document is written.
"""

from __future__ import annotations

import dataclasses
import io
import re
from typing import TYPE_CHECKING

from textlab.features.transcription import formats
from textlab.features.transcription.models import Transcript, Turn

if TYPE_CHECKING:
    from docx.document import Document

#: Seconds after which the next passage starts a new paragraph, even if the
#: speaker stays the same.
PARAGRAPH_SECONDS = 60

#: The speaker of words diarization could not attribute, as in the player.
UNKNOWN_LABEL = "Unknown"

#: The paragraph styles, so that users can change the look of all speakers
#: or of the whole text at once in Word.
SPEAKER_STYLE = "Transcript Speaker"
TEXT_STYLE = "Transcript Text"

#: The character style of the times.
TIME_STYLE = "Transcript Time"

#: Language tags for Word's spelling check, by language code. For other
#: languages the document names none, and Word uses the user's own.
PROOFING_LANGUAGES = {
    "de": "de-DE",
    "en": "en-US",
    "es": "es-ES",
    "fr": "fr-FR",
    "it": "it-IT",
    "nl": "nl-NL",
    "pt": "pt-PT",
}

#: Characters XML cannot hold, which python-docx refuses to write.
_NOT_XML = re.compile("[^\u0009\u000a\u000d -퟿-�\U00010000-\U0010ffff]")


@dataclasses.dataclass(frozen=True)
class Paragraph:
    """Passages of one speaker, joined.

    Attributes:
        start: Where the first passage starts, in seconds.
        speaker: The speaker's name, such as ``"Speaker 1"``; empty when
            speakers were not identified.
        text: The passages' text.
    """

    start: float
    speaker: str
    text: str


def paragraphs(transcript: Transcript) -> list[Paragraph]:
    """Join a transcript's passages into paragraphs to read.

    A paragraph ends when the speaker changes, or at the first passage that
    starts :data:`PARAGRAPH_SECONDS` or more after the paragraph did.

    Args:
        transcript: The transcript.

    Returns:
        The paragraphs, in order.
    """
    found: list[Paragraph] = []
    for turn, number in _attributed(formats.turns(transcript)):
        speaker = ""
        if turn.speaker is not None:
            speaker = f"Speaker {number}" if number else UNKNOWN_LABEL
        last = found[-1] if found else None
        if (
            last is not None
            and last.speaker == speaker
            and turn.start - last.start < PARAGRAPH_SECONDS
        ):
            found[-1] = dataclasses.replace(
                last, text=f"{last.text} {turn.text}"
            )
        else:
            found.append(Paragraph(turn.start, speaker, turn.text))
    return found


def transcript_docx(transcript: Transcript, title: str) -> bytes:
    """Write a transcript as a Word document.

    Args:
        transcript: The transcript.
        title: The document's title, usually the recording's name.

    Returns:
        The ``.docx`` file's content.
    """
    import docx

    content = paragraphs(transcript)
    document = docx.Document()
    _set_up(document, transcript.language)
    document.core_properties.title = _clean(title)
    document.core_properties.author = "Text Lab"
    document.core_properties.comments = ""

    document.add_paragraph(_clean(title), style="Title")
    facts = _facts(transcript, content)
    if facts:
        document.add_paragraph(facts, style="Subtitle")

    # The styles are set by their ids on the elements: python-docx's own way
    # searches all styles for each paragraph, which takes seconds for a long
    # recording, every time the user corrects a passage.
    heading_id, time_id, text_id = (
        document.styles[name].style_id
        for name in (SPEAKER_STYLE, TIME_STYLE, TEXT_STYLE)
    )
    speaker = ""
    for paragraph in content:
        heading = document.add_paragraph()
        heading._p.style = heading_id
        if paragraph.speaker != speaker:
            speaker = paragraph.speaker
            heading.add_run(f"{speaker}  ")
        time = heading.add_run(_clock(paragraph.start))
        time._r.style = time_id
        text = document.add_paragraph(_clean(paragraph.text))
        text._p.style = text_id

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _attributed(turns: list[Turn]) -> list[tuple[Turn, int]]:
    """Pair passages with their speaker's number, 0 for an unknown one.

    The transcription cannot time some words, mostly numbers, and gives
    them no speaker. Where the same person speaks before and after such
    words, they count as that person's: they would otherwise tear a
    sentence into three paragraphs.
    """
    numbers = [turn.speaker_number for turn in turns]
    for index in range(1, len(turns) - 1):
        turn = turns[index]
        untimed = turn.end <= turn.start
        if (
            turn.speaker is not None
            and not numbers[index]
            and untimed
            and numbers[index - 1] == numbers[index + 1]
        ):
            numbers[index] = numbers[index - 1]
    return list(zip(turns, numbers, strict=True))


def _facts(transcript: Transcript, content: list[Paragraph]) -> str:
    """Return the line under the title: the length and the speakers."""
    facts = []
    if transcript.duration_seconds > 0:
        length = formats.format_duration(transcript.duration_seconds)
        facts.append(f"Recording of {length}")
    speakers = {item.speaker for item in content} - {"", UNKNOWN_LABEL}
    if speakers:
        plural = "s" if len(speakers) > 1 else ""
        facts.append(f"{len(speakers)} speaker{plural}")
    return ", ".join(facts)


def _clock(seconds: float) -> str:
    """Format a time as ``HH:MM:SS``, the start of the tables' times."""
    return formats.format_time(seconds).partition(".")[0]


def _clean(text: str) -> str:
    """Leave out the characters a Word document cannot hold."""
    return _NOT_XML.sub("", text)


def _set_up(document: Document, language: str) -> None:
    """Set the page, the styles and the language of an empty document."""
    from docx.enum.style import WD_STYLE_TYPE
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    grey = RGBColor(0x59, 0x59, 0x59)

    section = document.sections[0]
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.5)
    section.top_margin = section.bottom_margin = Cm(2.5)

    styles = document.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)

    title = styles["Title"]
    title.font.size = Pt(20)
    title.font.bold = True
    title.font.color.rgb = RGBColor(0, 0, 0)
    title.paragraph_format.space_after = Pt(4)
    # python-docx's template draws a blue line under the title.
    for border in title.element.findall(f".//{qn('w:pBdr')}"):
        border.getparent().remove(border)

    subtitle = styles["Subtitle"]
    subtitle.font.size = Pt(11)
    subtitle.font.italic = False
    subtitle.font.bold = False
    subtitle.font.color.rgb = grey
    subtitle.paragraph_format.space_after = Pt(12)

    text = styles.add_style(TEXT_STYLE, WD_STYLE_TYPE.PARAGRAPH)
    text.base_style = styles["Normal"]
    text.quick_style = True
    text.paragraph_format.space_after = Pt(6)
    text.paragraph_format.line_spacing = 1.15

    speaker = styles.add_style(SPEAKER_STYLE, WD_STYLE_TYPE.PARAGRAPH)
    speaker.base_style = styles["Normal"]
    speaker.next_paragraph_style = text
    speaker.quick_style = True
    speaker.font.bold = True
    speaker.paragraph_format.space_before = Pt(8)
    speaker.paragraph_format.space_after = Pt(0)
    speaker.paragraph_format.keep_with_next = True

    time = styles.add_style(TIME_STYLE, WD_STYLE_TYPE.CHARACTER)
    time.quick_style = True
    time.font.bold = False
    time.font.size = Pt(9)
    time.font.color.rgb = grey

    tag = PROOFING_LANGUAGES.get(language)
    for element in styles.element.findall(f".//{qn('w:lang')}"):
        if tag:
            element.set(qn("w:val"), tag)
        else:
            element.getparent().remove(element)
