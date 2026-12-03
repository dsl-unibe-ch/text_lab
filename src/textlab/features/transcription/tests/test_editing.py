"""Correcting a passage keeps the times of its words; the exports follow.

The passages come from :func:`formats.turns` on transcripts shaped as
WhisperX returns them: times that are not round, a number WhisperX could
not align (no times, no speaker), a segment it could not align at all.
"""

import pytest

from textlab.features.transcription import editing, formats
from textlab.features.transcription.models import Transcript

S0, S1 = "SPEAKER_00", "SPEAKER_01"


def plain(*words, start=0.12, end=2.05, text=None):
    """One passage without speakers, from one WhisperX segment."""
    segment = {
        "start": start,
        "end": end,
        "text": text or " ".join(word["word"] for word in words),
        "words": list(words),
    }
    transcript = Transcript(
        name="a.wav", language="en", duration_seconds=3.0, segments=[segment]
    )
    [turn] = formats.turns(transcript)
    return turn


BOOK = plain(
    {"word": "I", "start": 0.12, "end": 0.31},
    {"word": "red", "start": 0.4, "end": 0.71},
    {"word": "the", "start": 0.74, "end": 0.86},
    {"word": "book", "start": 0.9, "end": 1.27},
    {"word": "in", "start": 1.52, "end": 1.63},
    {"word": "2019."},
)


def timing(turn):
    return [(word.text, word.start, word.end) for word in turn.words]


def test_the_same_text_changes_nothing():
    assert editing.edit_turn(BOOK, "I red the book in 2019.") == BOOK
    assert editing.edit_turn(BOOK, "  I red the\nbook  in 2019. ") == BOOK


def test_a_corrected_word_takes_the_time_of_the_word_it_replaces():
    turn = editing.edit_turn(BOOK, "I read the book in 2019.")
    assert turn.text == "I read the book in 2019."
    assert timing(turn) == [
        ("I", 0.12, 0.31),
        ("read", 0.4, 0.71),
        ("the", 0.74, 0.86),
        ("book", 0.9, 1.27),
        ("in", 1.52, 1.63),
        ("2019.", None, None),
    ]
    assert (turn.start, turn.end) == (BOOK.start, BOOK.end)


def test_words_in_place_of_one_share_its_time_by_their_length():
    turn = editing.edit_turn(BOOK, "I had read the book in 2019.")
    assert timing(turn)[:4] == [
        ("I", 0.12, 0.31),
        ("had", 0.4, 0.533),
        ("read", 0.533, 0.71),
        ("the", 0.74, 0.86),
    ]


def test_a_word_added_in_a_pause_takes_the_pause():
    turn = editing.edit_turn(BOOK, "I red the book again in 2019.")
    assert timing(turn)[3:6] == [
        ("book", 0.9, 1.27),
        ("again", 1.27, 1.52),
        ("in", 1.52, 1.63),
    ]


def test_a_word_added_without_a_pause_shares_its_neighbours_time():
    # At the start, the passage begins with "I": no pause before it.
    turn = editing.edit_turn(BOOK, "Well, I red the book in 2019.")
    assert timing(turn)[:3] == [
        ("Well,", 0.12, 0.278),
        ("I", 0.278, 0.31),
        ("red", 0.4, 0.71),
    ]
    # At the end of a passage whose last word ends it.
    morning = plain(
        {"word": "Good", "start": 0.0, "end": 0.38},
        {"word": "morning.", "start": 0.45, "end": 1.02},
        start=0.0,
        end=1.02,
    )
    turn = editing.edit_turn(morning, "Good morning, Anna.")
    assert timing(turn) == [
        ("Good", 0.0, 0.38),
        ("morning,", 0.45, 0.801),
        ("Anna.", 0.801, 1.02),
    ]


def test_words_that_overlap_leave_no_pause_either():
    turn = editing.edit_turn(
        plain(
            {"word": "so", "start": 0.0, "end": 0.5},
            {"word": "yes", "start": 0.45, "end": 0.9},
            start=0.0,
            end=0.9,
        ),
        "so um yes",
    )
    assert timing(turn) == [
        ("so", 0.0, 0.25),
        ("um", 0.25, 0.5),
        ("yes", 0.45, 0.9),
    ]


def test_case_and_punctuation_keep_a_words_own_time():
    turn = editing.edit_turn(BOOK, "I red the Book, in 2019")
    assert timing(turn)[3:] == [
        ("Book,", 0.9, 1.27),
        ("in", 1.52, 1.63),
        ("2019", None, None),
    ]


def test_removed_words_lose_their_times_and_the_others_keep_theirs():
    turn = editing.edit_turn(BOOK, "I the book in 2019.")
    assert timing(turn) == [
        ("I", 0.12, 0.31),
        ("the", 0.74, 0.86),
        ("book", 0.9, 1.27),
        ("in", 1.52, 1.63),
        ("2019.", None, None),
    ]


def test_a_number_without_time_is_corrected_into_the_pause_after_it():
    # WhisperX left "2019." without a time: the correction gets the time
    # between "in" and the end of the passage.
    turn = editing.edit_turn(BOOK, "I red the book in 2020.")
    assert timing(turn)[-1] == ("2020.", 1.63, 2.05)


def test_an_emptied_passage_has_no_words():
    turn = editing.edit_turn(BOOK, " \n ")
    assert (turn.text, turn.words) == ("", ())
    assert (turn.start, turn.end) == (BOOK.start, BOOK.end)


def test_a_passage_without_words_gets_them_over_its_time():
    # A segment WhisperX could not align has text but no words.
    [turn] = formats.turns(
        Transcript(
            name="a.wav",
            language="en",
            duration_seconds=4.0,
            segments=[{"start": 2.5, "end": 3.0, "text": " No words. "}],
        )
    )
    corrected = editing.edit_turn(turn, "Now with words.")
    assert timing(corrected) == [
        ("Now", 2.5, 2.615),
        ("with", 2.615, 2.769),
        ("words.", 2.769, 3.0),
    ]
    # Without word times in the transcript (a segment table), it keeps
    # only its text.
    assert editing.edit_turn(turn, "Now with words.", timed=False).words == ()


def test_languages_without_spaces_are_compared_by_character():
    turn = plain(
        {"word": "我", "start": 0.12, "end": 0.33},
        {"word": "们", "start": 0.33, "end": 0.41},
        {"word": "去", "start": 0.52, "end": 0.7},
        {"word": "北", "start": 0.81, "end": 1.0},
        {"word": "京", "start": 1.0, "end": 1.3},
        start=0.12,
        end=1.3,
        text="我们去北京",
    )
    corrected = editing.edit_turn(turn, "我们 去南京", spaced=False)
    assert corrected.text == "我们去南京"
    assert timing(corrected)[2:] == [
        ("去", 0.52, 0.7),
        ("南", 0.81, 1.0),
        ("京", 1.0, 1.3),
    ]


def test_a_word_of_several_characters_shares_its_time_among_them():
    turn = plain(
        {"word": "東京", "start": 1.0, "end": 1.4},
        {"word": "へ", "start": 1.4, "end": 1.52},
        start=1.0,
        end=1.52,
        text="東京へ",
    )
    corrected = editing.edit_turn(turn, "東京に", spaced=False)
    assert timing(corrected) == [
        ("東", 1.0, 1.2),
        ("京", 1.2, 1.4),
        ("に", 1.4, 1.52),
    ]


def talk():
    """Two speakers, a number WhisperX could not align, and a segment it
    could not align at all (no words, but a speaker)."""
    return Transcript(
        name="talk.wav",
        language="en",
        duration_seconds=10.0,
        has_speakers=True,
        segments=[
            {
                "start": 0.12,
                "end": 4.05,
                "text": "Hi there. Born in 1984 and you?",
                "words": [
                    {"word": "Hi", "start": 0.12, "end": 0.31, "speaker": S0},
                    {
                        "word": "there.",
                        "start": 0.4,
                        "end": 0.73,
                        "speaker": S0,
                    },
                    {"word": "Born", "start": 1.1, "end": 1.38, "speaker": S1},
                    {"word": "in", "start": 1.42, "end": 1.5, "speaker": S1},
                    {"word": "1984"},
                    {"word": "and", "start": 2.6, "end": 2.75, "speaker": S1},
                    {"word": "you?", "start": 2.8, "end": 3.1, "speaker": S1},
                ],
            },
            {
                "start": 5.25,
                "end": 6.9,
                "text": "Same.",
                "words": [
                    {"word": "Same.", "start": 5.25, "end": 5.6, "speaker": S0}
                ],
            },
            {"start": 7.2, "end": 9.45, "text": " Mm-hm. ", "speaker": S1},
        ],
    )


@pytest.mark.parametrize(
    "name",
    [
        "talk_transcription.csv",
        "talk_ELAN_compatible.tsv",
        "talk_words.csv",
        "talk_text.txt",
    ],
)
def test_the_tables_come_back_the_same_from_the_passages(name):
    transcript = talk()
    rebuilt = editing.transcript_from_turns(
        formats.turns(transcript), "talk", duration=10.0
    )
    assert rebuilt.has_speakers
    assert (
        formats.transcript_files(rebuilt, "talk")[name]
        == formats.transcript_files(transcript, "talk")[name]
    )


def test_subtitles_from_passages_have_one_cue_per_passage():
    turns = formats.turns(talk())
    rebuilt = editing.transcript_from_turns(turns, "talk")
    srt = formats.srt(rebuilt)
    assert srt.count(" --> ") == len(turns) == 6
    assert "00:00:01,500 --> 00:00:01,500\n1984\n" in srt


def test_a_correction_reaches_every_export():
    turns = formats.turns(talk())
    turns[1] = editing.edit_turn(turns[1], "Born in Bern")
    turns[5] = editing.edit_turn(turns[5], "")
    files = formats.transcript_files(
        editing.transcript_from_turns(turns, "talk"), "talk"
    )
    assert files["talk_text.txt"] == (
        "Hi there.\nBorn in Bern\n1984\nand you?\nSame."
    )
    # "Bern" was added after the passage's last word: they share its time.
    assert (
        "\t00:00:01.447\t00:00:01.500\tBern\tSPEAKER_01\r\n"
        in (files["talk_words.csv"])
    )
    assert "Mm-hm." not in files["talk.vtt"]
    assert "Born in Bern" in files["talk.srt"]


def test_passages_without_speakers_give_a_transcript_without():
    rebuilt = editing.transcript_from_turns([BOOK], "a")
    assert not rebuilt.has_speakers
    assert formats.transcription_csv(rebuilt) == (
        "segment_id\tStart\tEnd\tText\r\n"
        "1\t00:00:00.120\t00:00:02.050\tI red the book in 2019.\r\n"
    )
