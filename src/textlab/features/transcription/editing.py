"""Correcting a transcript: new text for a passage, and the exports again.

A user who listens to a recording beside its transcript can correct a
passage the model misheard. :func:`edit_turn` gives the passage its new
text and keeps the times of its words: a word that stays keeps its own
time (also when only its case or punctuation changed), and the words that
are new share the time of the words they replace, or of the pause they
fill, by their length; where there is no pause, they share the time of the
word beside them. Nothing is aligned again, so no model and no GPU is
needed; the times of changed words are estimates.

:func:`transcript_from_turns` turns the passages back into a
:class:`~textlab.features.transcription.models.Transcript`, one segment per
passage, so the exports (:func:`formats.transcript_files`) can be written
again from the corrected text.
"""

from __future__ import annotations

import dataclasses
import difflib
from collections.abc import Sequence
from typing import Any

from textlab.features.transcription.models import TimedWord, Transcript, Turn

#: Times of estimated words are rounded to this many decimals (1 ms).
TIME_DECIMALS = 3

#: Shortest pause, in seconds, that words added in it are timed within.
#: Words added in a shorter one share the time of the word beside them.
MIN_PAUSE = 0.1


def edit_turn(
    turn: Turn, text: str, *, spaced: bool = True, timed: bool = True
) -> Turn:
    """Return a passage with new text, its words timed again.

    Words are compared with the passage's old words. Words that stay keep
    their times; new words get times within the words they replace, or
    within the pause between their neighbours when they are added, shared
    by their length. Words removed lose theirs.

    Args:
        turn: The passage as it is.
        text: Its new text. Spaces and line breaks are joined to single
            spaces; empty text leaves the passage empty, without words.
        spaced: Whether the language separates its words by spaces. Text
            in a language that does not (Chinese, Japanese) is compared and
            timed character by character, as WhisperX aligns it.
        timed: Whether the transcript has word times. Without them (a
            transcript read from a segment table) the passage keeps only
            its text.

    Returns:
        The passage with the new text; its times, speaker and number stay.
    """
    tokens = _tokens(text, spaced)
    joined = (" " if spaced else "").join(tokens)
    if not tokens or not timed:
        return dataclasses.replace(turn, text=joined, words=())
    old = _units(turn.words, spaced)
    words = _retime(old, tokens, turn.start, turn.end)
    return dataclasses.replace(turn, text=joined, words=tuple(words))


def transcript_from_turns(
    turns: Sequence[Turn],
    name: str,
    *,
    language: str = "",
    duration: float = 0.0,
) -> Transcript:
    """Build a transcript from passages, one segment per passage.

    The inverse of :func:`formats.turns`, so the exports can be written
    from passages a user corrected, or from a table read back. Empty
    passages (removed by the user) are left out. Each word carries its
    passage's speaker, so a passage stays one turn in the segment table.

    Args:
        turns: The passages, in order.
        name: The recording's name, for :attr:`Transcript.name`.
        language: The language code, if known.
        duration: The recording's length, in seconds.

    Returns:
        The transcript. It has speakers if any passage has one.
    """
    segments = []
    for turn in turns:
        if not turn.text.strip():
            continue
        words = []
        for word in turn.words:
            item: dict[str, Any] = {"word": word.text}
            if word.start is not None:
                item["start"] = word.start
            if word.end is not None:
                item["end"] = word.end
            if turn.speaker is not None:
                item["speaker"] = turn.speaker
            words.append(item)
        segment: dict[str, Any] = {
            "start": turn.start,
            "end": turn.end,
            "text": turn.text,
            "words": words,
        }
        if turn.speaker is not None:
            segment["speaker"] = turn.speaker
        segments.append(segment)
    return Transcript(
        name=name,
        language=language,
        duration_seconds=duration,
        segments=segments,
        has_speakers=any(turn.speaker is not None for turn in turns),
    )


def _tokens(text: str, spaced: bool) -> list[str]:
    """Split text into the units words are timed by."""
    if spaced:
        return text.split()
    return [char for char in text if not char.isspace()]


def _units(words: Sequence[TimedWord], spaced: bool) -> list[TimedWord]:
    """Return a passage's words as the units they are compared by.

    In a language without spaces, a word of several characters is split
    into characters that share its time by their order, so they compare
    with characters typed anew.
    """
    if spaced:
        return list(words)
    units = []
    for word in words:
        chars = [char for char in word.text if not char.isspace()]
        if len(chars) <= 1:
            units.extend([word] if chars else [])
            continue
        units.extend(_spread(chars, word.start, word.end))
    return units


def _retime(
    old: list[TimedWord], new: list[str], start: float, end: float
) -> list[TimedWord]:
    """Time new words by comparing them with the old ones.

    Words are compared without case and punctuation (:func:`_key`), so a
    word that only gains a comma or a capital keeps its own time.

    Args:
        old: The passage's words as they were.
        new: The new words.
        start: Where the passage starts; the earliest a new word can.
        end: Where the passage ends; the latest a new word can.

    Returns:
        The new words with their times.
    """
    matcher = difflib.SequenceMatcher(
        None,
        [_key(word.text) for word in old],
        [_key(text) for text in new],
        autojunk=False,
    )
    words: list[TimedWord] = []
    cramped: list[bool] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2), strict=True):
                words.append(TimedWord(new[j], old[i].start, old[i].end))
                cramped.append(False)
        elif tag in ("replace", "insert"):
            low, high, own = _window(old, i1, i2, start, end)
            words.extend(_spread(new[j1:j2], low, high))
            cramped.extend([not own and high - low < MIN_PAUSE] * (j2 - j1))
    return _share(words, cramped)


def _key(text: str) -> str:
    """Return what words are compared by: their letters and digits."""
    return "".join(char for char in text.casefold() if char.isalnum()) or text


def _window(
    old: list[TimedWord], i1: int, i2: int, start: float, end: float
) -> tuple[float, float, bool]:
    """Return the time new words in place of ``old[i1:i2]`` can take.

    That is the time of the old words they replace, from the first one's
    start to the last one's end. Words added between others, or in place
    of words without times, take the pause between the timed words around
    them, or the passage's start or end where there are none.

    Returns:
        ``(start, end, own)``: ``own`` is whether the time is the replaced
        words' own, rather than a pause.
    """
    starts = [word.start for word in old[i1:i2] if word.start is not None]
    ends = [word.end for word in old[i1:i2] if word.end is not None]
    if starts and ends:
        return starts[0], max(ends[-1], starts[0]), True
    before = [word.end for word in old[:i1] if word.end is not None]
    after = [word.start for word in old[i2:] if word.start is not None]
    low = before[-1] if before else start
    high = after[0] if after else end
    return low, max(low, high), False


def _share(words: list[TimedWord], cramped: list[bool]) -> list[TimedWord]:
    """Let new words without a pause to go in share a neighbour's time.

    A word added where there is no pause (between words that touch, or at
    the end of a passage) would last no time at all. Each run of such
    words shares the time of the timed word before it, or after it if
    there is none, by their length.

    Args:
        words: The new words with their times.
        cramped: For each word, whether it was added without room.

    Returns:
        The words, the cramped ones and their neighbours timed again.
    """
    shared = list(words)
    index = 0
    while index < len(shared):
        if not cramped[index]:
            index += 1
            continue
        stop = index
        while stop < len(shared) and cramped[stop]:
            stop += 1
        if index > 0 and _has_times(shared[index - 1]):
            first, last, anchor = index - 1, stop, shared[index - 1]
        elif stop < len(shared) and _has_times(shared[stop]):
            first, last, anchor = index, stop + 1, shared[stop]
        else:
            index = stop
            continue
        shared[first:last] = _spread(
            [word.text for word in shared[first:last]],
            anchor.start,
            anchor.end,
        )
        index = last
    return shared


def _has_times(word: TimedWord) -> bool:
    """Return whether a word has a start and an end."""
    return word.start is not None and word.end is not None


def _spread(
    texts: Sequence[str], start: float | None, end: float | None
) -> list[TimedWord]:
    """Share a stretch of time among words by their length.

    Args:
        texts: The words.
        start: Where the stretch starts; ``None`` leaves the words
            without times.
        end: Where it ends.

    Returns:
        The words, each with its share of the stretch in order.
    """
    if start is None or end is None:
        return [TimedWord(text) for text in texts]
    total = sum(len(text) for text in texts) or 1
    length = max(0.0, end - start)
    words = []
    done = 0
    for text in texts:
        first = start + length * done / total
        done += len(text)
        last = start + length * done / total
        words.append(
            TimedWord(
                text,
                round(first, TIME_DECIMALS),
                round(last, TIME_DECIMALS),
            )
        )
    return words
