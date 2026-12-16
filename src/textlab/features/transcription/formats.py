"""Transcript files: writing the exports and reading them back.

The writers turn a :class:`~textlab.features.transcription.models.Transcript`
into the files users download: a segment table, a word table, an ELAN
import table, SubRip and WebVTT subtitles and plain text (the Word document
is written by :mod:`~textlab.features.transcription.word`). Tables are
tab-separated even when named ``.csv``, as before. The readers load a
segment or word table for the review mode and for summarization.
:func:`turns` and :func:`turns_from_table` give the passages an audio
player shows next to the recording; ``editing.transcript_from_turns``
turns them back into a transcript.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import os
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from textlab.features.transcription.models import TimedWord, Transcript, Turn

#: Speaker label for words diarization could not attribute.
UNKNOWN_SPEAKER = "UNKNOWN"


# ---------------------------------------------------------------------------
# Time formatting
# ---------------------------------------------------------------------------


def format_time(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS.mmm`` for the transcript tables.

    Args:
        seconds: Time from the start of the recording.

    Returns:
        The formatted time.
    """
    hours, minutes, secs, millis = _clock(seconds)
    return f"{hours:02}:{minutes:02}:{secs:02}.{millis:03}"


def format_duration(seconds: float) -> str:
    """Format a duration for people, e.g. ``"1h 5m"``, ``"3m 12s"``.

    Args:
        seconds: The duration.

    Returns:
        The formatted duration.
    """
    total = int(round(seconds))
    hours, minutes, secs = total // 3600, (total % 3600) // 60, total % 60
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def parse_timestamp(value: Any) -> float:
    """Parse ``HH:MM:SS.mmm``, ``MM:SS.mmm`` or plain seconds.

    Args:
        value: The timestamp, as a string or number.

    Returns:
        The time in seconds; 0.0 for empty or unreadable values.
    """
    if value is None:
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip()
    if not text:
        return 0.0
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = (float(part) for part in parts)
        elif len(parts) == 2:
            hours = 0.0
            minutes, seconds = (float(part) for part in parts)
        else:
            return float(text)
    except ValueError:
        return 0.0
    return hours * 3600.0 + minutes * 60.0 + seconds


def _subtitle_time(seconds: float, separator: str) -> str:
    """Format seconds as ``HH:MM:SS,mmm`` (SRT) or ``HH:MM:SS.mmm`` (VTT)."""
    hours, minutes, secs, millis = _clock(seconds)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{millis:03}"


def _clock(seconds: float) -> tuple[int, int, int, int]:
    """Split a time into hours, minutes, seconds and milliseconds.

    The time is rounded to the nearest millisecond once, before it is
    split, so the tables and the subtitles show the same digits, and a
    time just under a full minute (59.9996 s) carries over to the next one
    instead of showing 60 seconds. Negative times count as zero.

    Args:
        seconds: Time from the start of the recording.

    Returns:
        ``(hours, minutes, seconds, milliseconds)``.
    """
    total = max(0, round(float(seconds) * 1000))
    whole_seconds, millis = divmod(total, 1000)
    whole_minutes, secs = divmod(whole_seconds, 60)
    hours, minutes = divmod(whole_minutes, 60)
    return hours, minutes, secs, millis


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def transcription_csv(transcript: Transcript) -> str:
    """Write the segment table: one row per segment or speaker turn.

    With speakers, a segment is split wherever the speaker changes.

    Args:
        transcript: The transcript.

    Returns:
        Tab-separated text with columns ``segment_id, Start, End, [Speaker,]
        Text``.
    """
    output, writer = _table()
    if transcript.has_speakers:
        writer.writerow(["segment_id", "Start", "End", "Speaker", "Text"])
        rows = _speaker_turns(transcript.segments)
    else:
        writer.writerow(["segment_id", "Start", "End", "Text"])
        rows = _plain_segments(transcript.segments)
    for segment_id, row in enumerate(rows, 1):
        writer.writerow([segment_id, *row])
    return output.getvalue()


def elan_tsv(transcript: Transcript) -> str:
    """Write the ELAN import table: the segment table without its ID column.

    Args:
        transcript: The transcript.

    Returns:
        Tab-separated text with columns ``Start, End, [Speaker,] Text``.
    """
    output, writer = _table()
    if transcript.has_speakers:
        writer.writerow(["Start", "End", "Speaker", "Text"])
        rows = _speaker_turns(transcript.segments)
    else:
        writer.writerow(["Start", "End", "Text"])
        rows = _plain_segments(transcript.segments)
    writer.writerows(rows)
    return output.getvalue()


def words_csv(transcript: Transcript) -> str:
    """Write the word table: one row per word with its timing and speaker.

    A new ``segment_id`` starts with each segment and each speaker change.

    Args:
        transcript: The transcript.

    Returns:
        Tab-separated text with columns ``segment_id, word_id, Start, End,
        Word, Speaker``.
    """
    output, writer = _table()
    writer.writerow(
        ["segment_id", "word_id", "Start", "End", "Word", "Speaker"]
    )
    segment_id = 1
    for segment in transcript.segments:
        words = segment.get("words", [])
        if not words:
            continue
        word_id = 1
        current_speaker = words[0].get("speaker") or UNKNOWN_SPEAKER
        for word in words:
            speaker = word.get("speaker") or UNKNOWN_SPEAKER
            if speaker != current_speaker:
                segment_id += 1
                word_id = 1
                current_speaker = speaker
            writer.writerow(
                [
                    segment_id,
                    word_id,
                    format_time(word.get("start", 0.0)),
                    format_time(word.get("end", 0.0)),
                    word.get("word", word.get("text", "")),
                    speaker,
                ]
            )
            word_id += 1
        segment_id += 1
    return output.getvalue()


def srt(transcript: Transcript) -> str:
    """Write SubRip subtitles, one cue per non-empty segment.

    Args:
        transcript: The transcript.

    Returns:
        The ``.srt`` file's text.
    """
    output = io.StringIO()
    cue = 1
    for start, end, text in _cues(transcript.segments):
        output.write(f"{cue}\n")
        output.write(
            f"{_subtitle_time(start, ',')} --> {_subtitle_time(end, ',')}\n"
        )
        output.write(f"{text}\n\n")
        cue += 1
    return output.getvalue()


def vtt(transcript: Transcript) -> str:
    """Write WebVTT subtitles, one cue per non-empty segment.

    Args:
        transcript: The transcript.

    Returns:
        The ``.vtt`` file's text.
    """
    output = io.StringIO()
    output.write("WEBVTT\n\n")
    for start, end, text in _cues(transcript.segments):
        output.write(
            f"{_subtitle_time(start, '.')} --> {_subtitle_time(end, '.')}\n"
        )
        output.write(f"{text}\n\n")
    return output.getvalue()


def transcript_files(transcript: Transcript, base_name: str) -> dict[str, str]:
    """Write every text export of a transcript, named after the recording.

    Args:
        transcript: The transcript.
        base_name: File name stem, usually the recording's name without
            its extension.

    Returns:
        File names mapped to their text, in download order.
    """
    segments = transcription_csv(transcript)
    return {
        f"{base_name}_transcription.csv": segments,
        f"{base_name}_ELAN_compatible.tsv": elan_tsv(transcript),
        f"{base_name}_words.csv": words_csv(transcript),
        f"{base_name}_text.txt": transcription_text_from_csv(segments),
        f"{base_name}.srt": srt(transcript),
        f"{base_name}.vtt": vtt(transcript),
    }


def batch_zip(transcripts: Iterable[Transcript]) -> bytes:
    """Pack the text exports of several transcripts, a folder for each.

    Args:
        transcripts: The transcripts.

    Returns:
        The ZIP file's bytes.
    """
    files: dict[str, str] = {}
    for transcript in transcripts:
        base = base_name(transcript.name)
        for name, text in transcript_files(transcript, base).items():
            files[f"{base}/{name}"] = text
    return zip_bytes(files)


def zip_bytes(files: Mapping[str, str | bytes]) -> bytes:
    """Pack files into a compressed ZIP archive.

    Args:
        files: Archive paths mapped to text or bytes.

    Returns:
        The ZIP file's bytes.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buffer.getvalue()


def base_name(name: str) -> str:
    """Return a recording's file name without folders and extension.

    Args:
        name: The recording's name or path.

    Returns:
        The stem, used to name its exports.
    """
    return os.path.splitext(os.path.basename(name))[0]


def _table() -> tuple[io.StringIO, Any]:
    """Return a text buffer and a tab-separated writer for it."""
    output = io.StringIO()
    return output, csv.writer(output, delimiter="\t")


def _plain_segments(segments: list[dict[str, Any]]) -> Iterator[list[Any]]:
    """Yield ``[start, end, text]`` rows, one per segment."""
    for segment in segments:
        yield [
            format_time(segment.get("start", 0)),
            format_time(segment.get("end", 0)),
            segment.get("text", "").strip(),
        ]


def _speaker_turns(segments: list[dict[str, Any]]) -> Iterator[list[Any]]:
    """Yield ``[start, end, speaker, text]`` rows, one per speaker turn.

    Turns never span segments: each segment is split at speaker changes,
    as :func:`turns` does. WhisperX leaves words it cannot align (often
    numbers) without times and without a speaker; they keep their place
    in the text. A turn starts at its first timed word and ends at its
    last; a turn with no timed word at all starts and ends where the turn
    before it in the segment ended, or at the segment's start. A segment
    without words (WhisperX could not align it) is one turn with the
    segment's times, text and speaker, as :func:`turns` shows it.
    """
    for segment in segments:
        words = segment.get("words", [])
        if not words:
            text = str(segment.get("text", "")).strip()
            if text:
                start = _time(segment.get("start")) or 0.0
                end = _time(segment.get("end"))
                yield [
                    format_time(start),
                    format_time(start if end is None else end),
                    segment.get("speaker") or UNKNOWN_SPEAKER,
                    text,
                ]
            continue
        previous_end = _time(segment.get("start")) or 0.0
        for speaker, part in _runs(
            words, lambda word: word.get("speaker") or UNKNOWN_SPEAKER
        ):
            starts = [_time(word.get("start")) for word in part]
            ends = [_time(word.get("end")) for word in part]
            timed_starts = [time for time in starts if time is not None]
            timed_ends = [time for time in ends if time is not None]
            start = timed_starts[0] if timed_starts else previous_end
            end = timed_ends[-1] if timed_ends else start
            text = " ".join(_word_text(word) for word in part)
            yield [format_time(start), format_time(end), speaker, text.strip()]
            previous_end = end


def _cues(
    segments: list[dict[str, Any]],
) -> Iterator[tuple[float, float, str]]:
    """Yield ``(start, end, text)`` for each segment with text."""
    for segment in segments:
        text = segment.get("text", "").strip()
        if text:
            yield segment.get("start", 0), segment.get("end", 0), text


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def load_tsv_rows(text: str) -> list[dict[str, str]]:
    """Read a tab-separated table with a header row.

    Args:
        text: The table's text.

    Returns:
        One dictionary per row, keyed by column name.
    """
    return list(csv.DictReader(io.StringIO(text), delimiter="\t"))


def load_transcript_items(
    text: str, mode: str
) -> tuple[list[dict[str, Any]], bool]:
    """Read a segment or word table into items for the transcript player.

    Args:
        text: A segment table (``transcription.csv``) or word table
            (``words.csv``).
        mode: ``"words"`` for one item per word, anything else for one item
            per segment.

    Returns:
        ``(items, has_speakers)``. Items have ``start`` and ``end`` in
        seconds and ``text``; segment items also have ``speaker`` when the
        table has a filled ``Speaker`` column.
    """
    rows = load_tsv_rows(text)
    has_speakers = False
    if rows and ("Speaker" in rows[0] or "speaker" in rows[0]):
        first = rows[0].get("Speaker") or rows[0].get("speaker")
        has_speakers = bool(first and first.strip())

    items = []
    for row in rows:
        start = parse_timestamp(row.get("Start"))
        end = parse_timestamp(row.get("End"))
        if mode == "words":
            word = row.get("Word") or row.get("word") or row.get("Text") or ""
            items.append({"start": start, "end": end, "text": word})
            continue
        item_text = row.get("Text") or row.get("text") or row.get("Word") or ""
        item = {"start": start, "end": end, "text": item_text}
        if has_speakers:
            item["speaker"] = (
                row.get("Speaker") or row.get("speaker") or UNKNOWN_SPEAKER
            )
        items.append(item)
    return items, has_speakers


def turns(transcript: Transcript) -> list[Turn]:
    """Return a transcript's passages with their words, for a player.

    Without speakers, each segment is a passage. With speakers, segments
    are split where the speaker changes, as in the segment table
    (:func:`transcription_csv`), so the two agree.

    Args:
        transcript: The transcript.

    Returns:
        The passages in order, without empty ones. Speakers are numbered
        in order of appearance.
    """
    found: list[Turn] = []
    for segment in transcript.segments:
        words = [
            word
            for word in segment.get("words", [])
            if _word_text(word).strip()
        ]
        if not words:
            text = str(segment.get("text", "")).strip()
            if text:
                speaker = None
                if transcript.has_speakers:
                    speaker = segment.get("speaker") or UNKNOWN_SPEAKER
                found.append(
                    _turn(
                        segment.get("start"),
                        segment.get("end"),
                        text,
                        [],
                        speaker,
                    )
                )
            continue
        if not transcript.has_speakers:
            found.append(
                _turn(
                    segment.get("start"),
                    segment.get("end"),
                    str(segment.get("text", "")).strip(),
                    words,
                )
            )
            continue
        # A run of words without times (an unaligned number) starts and
        # ends where the run before it ended, as in the segment table.
        previous_end = _time(segment.get("start")) or 0.0
        for speaker, part in _runs(
            words, lambda word: word.get("speaker") or UNKNOWN_SPEAKER
        ):
            turn = _turn(None, None, None, part, speaker)
            if all(word.start is None for word in turn.words):
                turn = dataclasses.replace(
                    turn, start=previous_end, end=previous_end
                )
            found.append(turn)
            previous_end = turn.end
    return _numbered(found)


def turns_from_table(text: str) -> list[Turn]:
    """Read a word table or a segment table into passages, for a player.

    A word table (``words.csv``) gives passages with timed words, grouped
    by its ``segment_id``. A segment table (``transcription.csv``, the
    ELAN table, or a table of ``Start``, ``End``, ``Text`` from elsewhere)
    gives passages with their times only.

    Args:
        text: The table, tab-separated with a header row. Comma-separated
            tables with the same columns are read too.

    Returns:
        The passages in order, without empty ones. Speakers are numbered
        in order of appearance; a ``Speaker`` column of ``UNKNOWN`` only
        counts as no speakers.

    Raises:
        ValueError: If the table has no ``Start`` column and no text
            column (``Text`` or ``Word``).
    """
    rows = load_tsv_rows(text)
    if rows and len(rows[0]) == 1:
        rows = list(csv.DictReader(io.StringIO(text)))
    columns = {name.strip().lower() for name in rows[0]} if rows else set()
    if "start" not in columns or not columns & {"text", "word"}:
        raise ValueError(
            "This is not a transcript table: it needs the columns Start, "
            "End and Text (or Word), as Text Lab writes them."
        )
    rows = [
        {
            key.strip().lower(): (value or "").strip()
            for key, value in row.items()
        }
        for row in rows
    ]
    speakers = {row.get("speaker", "") for row in rows} - {"", UNKNOWN_SPEAKER}

    def speaker_of(row: dict[str, str]) -> str | None:
        if not speakers:
            return None
        return row.get("speaker") or UNKNOWN_SPEAKER

    found: list[Turn] = []
    if "word" in columns:
        for key, part in _runs(
            rows, lambda row: (row.get("segment_id", ""), speaker_of(row))
        ):
            words = [
                {
                    "word": row["word"],
                    "start": parse_timestamp(row.get("start")),
                    "end": parse_timestamp(row.get("end")),
                }
                for row in part
                if row.get("word")
            ]
            if words:
                found.append(_turn(None, None, None, words, key[1]))
    else:
        for row in rows:
            if row.get("text"):
                found.append(
                    _turn(
                        parse_timestamp(row.get("start")),
                        parse_timestamp(row.get("end")),
                        row["text"],
                        [],
                        speaker_of(row),
                    )
                )
    return _numbered(found)


def _word_text(word: Mapping[str, Any]) -> str:
    """Return a WhisperX word's text."""
    return str(word.get("word", word.get("text", "")))


def _time(value: Any) -> float | None:
    """Return a time in seconds as a float, or ``None`` if there is none."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _runs(items: list[Any], key: Any) -> Iterator[tuple[Any, list[Any]]]:
    """Yield ``(key, items)`` for each run of items with the same key."""
    run: list[Any] = []
    current: Any = None
    for item in items:
        item_key = key(item)
        if run and item_key != current:
            yield current, run
            run = []
        current = item_key
        run.append(item)
    if run:
        yield current, run


def _turn(
    start: Any,
    end: Any,
    text: str | None,
    words: list[Mapping[str, Any]],
    speaker: str | None = None,
) -> Turn:
    """Build a passage; missing times and text come from its words."""
    timed = tuple(
        TimedWord(
            _word_text(word).strip(),
            _time(word.get("start")),
            _time(word.get("end")),
        )
        for word in words
    )
    starts = [word.start for word in timed if word.start is not None]
    ends = [word.end for word in timed if word.end is not None]
    first = _time(start)
    last = _time(end)
    if first is None:
        first = min(starts) if starts else 0.0
    if last is None:
        last = max(ends) if ends else first
    if text is None:
        text = " ".join(word.text for word in timed)
    return Turn(start=first, end=last, text=text, words=timed, speaker=speaker)


def _numbered(found: list[Turn]) -> list[Turn]:
    """Number the speakers of passages in order of appearance."""
    numbers: dict[str, int] = {}
    result = []
    for turn in found:
        number = 0
        if turn.speaker is not None and turn.speaker != UNKNOWN_SPEAKER:
            number = numbers.setdefault(turn.speaker, len(numbers) + 1)
        result.append(dataclasses.replace(turn, speaker_number=number))
    return result


def transcription_text_from_csv(text: str) -> str:
    """Return the plain text of a segment table, one line per segment.

    Args:
        text: A segment table.

    Returns:
        The non-empty segment texts joined by newlines.
    """
    lines = []
    for row in load_tsv_rows(text):
        line = str(row.get("Text") or row.get("text") or "").strip()
        if line:
            lines.append(line)
    return "\n".join(lines)
