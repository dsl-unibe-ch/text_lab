"""Transcript exports keep their exact format; readers load them back.

The expected strings pin the formats users rely on (ELAN imports, subtitle
players, scripts reading the tables), so a change to them is deliberate.
Tables are tab-separated with CRLF line ends, as Python's csv module writes.
"""

import io
import zipfile

import pytest

from textlab.features.transcription import formats
from textlab.features.transcription.models import Transcript

PLAIN = Transcript(
    name="interview.mp3",
    language="en",
    duration_seconds=3662.0,
    segments=[
        {
            "start": 0.0,
            "end": 1.5,
            "text": " Hello world. ",
            "words": [
                {"word": "Hello", "start": 0.0, "end": 0.5},
                {"word": "world.", "start": 0.6, "end": 1.5},
            ],
        },
        {"start": 2.0, "end": 3.25, "text": "", "words": []},
        {
            "start": 3661.5,
            "end": 3662.0,
            "text": "Late.",
            "words": [{"word": "Late.", "start": 3661.5, "end": 3662.0}],
        },
    ],
)

SPEAKERS = Transcript(
    name="meeting.wav",
    language="de",
    duration_seconds=6.0,
    has_speakers=True,
    segments=[
        {
            "start": 0.0,
            "end": 1.8,
            "text": "Hi there. Yes. um",
            "words": [
                {
                    "word": "Hi",
                    "start": 0.0,
                    "end": 0.4,
                    "speaker": "SPEAKER_00",
                },
                {
                    "word": "there.",
                    "start": 0.5,
                    "end": 1.0,
                    "speaker": "SPEAKER_00",
                },
                {
                    "word": "Yes.",
                    "start": 1.2,
                    "end": 1.6,
                    "speaker": "SPEAKER_01",
                },
                {"word": "um", "start": 1.7, "end": 1.8},
            ],
        },
        {
            "start": 5.0,
            "end": 5.5,
            "text": "Next.",
            "words": [
                {
                    "word": "Next.",
                    "start": 5.0,
                    "end": 5.5,
                    "speaker": "SPEAKER_01",
                }
            ],
        },
    ],
)


def rows(*lines):
    return "".join(line + "\r\n" for line in lines)


def test_segment_table_without_speakers():
    assert formats.transcription_csv(PLAIN) == rows(
        "segment_id\tStart\tEnd\tText",
        "1\t00:00:00.000\t00:00:01.500\tHello world.",
        "2\t00:00:02.000\t00:00:03.250\t",
        "3\t01:01:01.500\t01:01:02.000\tLate.",
    )


def test_segment_table_splits_speaker_turns():
    assert formats.transcription_csv(SPEAKERS) == rows(
        "segment_id\tStart\tEnd\tSpeaker\tText",
        "1\t00:00:00.000\t00:00:01.000\tSPEAKER_00\tHi there.",
        "2\t00:00:01.200\t00:00:01.600\tSPEAKER_01\tYes.",
        "3\t00:00:01.700\t00:00:01.800\tUNKNOWN\tum",
        "4\t00:00:05.000\t00:00:05.500\tSPEAKER_01\tNext.",
    )


def test_elan_table_is_the_segment_table_without_ids():
    assert formats.elan_tsv(SPEAKERS) == rows(
        "Start\tEnd\tSpeaker\tText",
        "00:00:00.000\t00:00:01.000\tSPEAKER_00\tHi there.",
        "00:00:01.200\t00:00:01.600\tSPEAKER_01\tYes.",
        "00:00:01.700\t00:00:01.800\tUNKNOWN\tum",
        "00:00:05.000\t00:00:05.500\tSPEAKER_01\tNext.",
    )
    assert formats.elan_tsv(PLAIN).startswith("Start\tEnd\tText\r\n")


def test_word_table_numbers_segments_and_speaker_changes():
    assert formats.words_csv(SPEAKERS) == rows(
        "segment_id\tword_id\tStart\tEnd\tWord\tSpeaker",
        "1\t1\t00:00:00.000\t00:00:00.400\tHi\tSPEAKER_00",
        "1\t2\t00:00:00.500\t00:00:01.000\tthere.\tSPEAKER_00",
        "2\t1\t00:00:01.200\t00:00:01.600\tYes.\tSPEAKER_01",
        "3\t1\t00:00:01.700\t00:00:01.800\tum\tUNKNOWN",
        "4\t1\t00:00:05.000\t00:00:05.500\tNext.\tSPEAKER_01",
    )


def test_word_table_skips_segments_without_words():
    assert formats.words_csv(PLAIN) == rows(
        "segment_id\tword_id\tStart\tEnd\tWord\tSpeaker",
        "1\t1\t00:00:00.000\t00:00:00.500\tHello\tUNKNOWN",
        "1\t2\t00:00:00.600\t00:00:01.500\tworld.\tUNKNOWN",
        "2\t1\t01:01:01.500\t01:01:02.000\tLate.\tUNKNOWN",
    )


def test_srt_numbers_only_cues_with_text():
    assert formats.srt(PLAIN) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHello world.\n\n"
        "2\n01:01:01,500 --> 01:01:02,000\nLate.\n\n"
    )


def test_vtt():
    assert formats.vtt(PLAIN) == (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.500\nHello world.\n\n"
        "01:01:01.500 --> 01:01:02.000\nLate.\n\n"
    )


def one_cue(start, end):
    return Transcript(
        name="a.wav",
        language="en",
        duration_seconds=end,
        segments=[{"start": start, "end": end, "text": "Hi."}],
    )


# WhisperX times are floats such as 6.693 that binary cannot hold exactly
# (6.69299999...). Every export must round them the same way; the
# subtitles used to cut them off, one millisecond short of the tables.
@pytest.mark.parametrize(
    ("seconds", "table", "srt_time"),
    [
        (2.3, "00:00:02.300", "00:00:02,300"),
        (4.35, "00:00:04.350", "00:00:04,350"),
        (1.001, "00:00:01.001", "00:00:01,001"),
        (6.693, "00:00:06.693", "00:00:06,693"),
        (256.332, "00:04:16.332", "00:04:16,332"),
        (5725.162, "01:35:25.162", "01:35:25,162"),
    ],
)
def test_subtitles_and_tables_show_the_same_times(seconds, table, srt_time):
    transcript = one_cue(seconds, seconds + 1)
    assert formats.format_time(seconds) == table
    assert f"{srt_time} -->" in formats.srt(transcript)
    assert f"{table} -->" in formats.vtt(transcript)
    assert (
        formats.transcription_csv(transcript).split("\r\n")[1].split("\t")[1]
        == table
    )


@pytest.mark.parametrize(
    ("seconds", "table", "srt_time"),
    [
        (59.9996, "00:01:00.000", "00:01:00,000"),
        (3599.9996, "01:00:00.000", "01:00:00,000"),
        (119.9999, "00:02:00.000", "00:02:00,000"),
    ],
)
def test_times_just_under_a_minute_carry_over(seconds, table, srt_time):
    assert formats.format_time(seconds) == table
    assert f"--> {srt_time}" in formats.srt(one_cue(0.0, seconds))


def test_negative_times_count_as_zero():
    assert formats.format_time(-0.0004) == "00:00:00.000"
    assert "00:00:00,000 -->" in formats.srt(one_cue(-0.2, 1.0))


def test_transcript_files_names_and_order():
    files = formats.transcript_files(PLAIN, "interview")
    assert list(files) == [
        "interview_transcription.csv",
        "interview_ELAN_compatible.tsv",
        "interview_words.csv",
        "interview_text.txt",
        "interview.srt",
        "interview.vtt",
    ]
    assert files["interview_text.txt"] == "Hello world.\nLate."


def test_batch_zip_has_one_folder_per_recording():
    archive = zipfile.ZipFile(io.BytesIO(formats.batch_zip([PLAIN, SPEAKERS])))
    names = archive.namelist()
    assert "interview/interview_transcription.csv" in names
    assert "meeting/meeting.vtt" in names
    assert len(names) == 12


@pytest.mark.parametrize(
    "seconds,expected",
    [(0.4, "0s"), (75, "1m 15s"), (3725, "1h 2m")],
)
def test_format_duration(seconds, expected):
    assert formats.format_duration(seconds) == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        ("01:01:01.500", 3661.5),
        ("02:03.5", 123.5),
        ("7.25", 7.25),
        (3, 3.0),
        ("", 0.0),
        (None, 0.0),
        ("a:b", 0.0),
    ],
)
def test_parse_timestamp(value, expected):
    assert formats.parse_timestamp(value) == expected


def test_segment_items_read_back_with_speakers():
    items, has_speakers = formats.load_transcript_items(
        formats.transcription_csv(SPEAKERS), "segments"
    )
    assert has_speakers
    assert items[0] == {
        "start": 0.0,
        "end": 1.0,
        "text": "Hi there.",
        "speaker": "SPEAKER_00",
    }


def test_word_items_read_back():
    items, _ = formats.load_transcript_items(formats.words_csv(PLAIN), "words")
    assert [item["text"] for item in items] == ["Hello", "world.", "Late."]
    assert items[2]["start"] == 3661.5


def test_plain_text_from_segment_table():
    text = formats.transcription_text_from_csv(
        formats.transcription_csv(SPEAKERS)
    )
    assert text == "Hi there.\nYes.\num\nNext."


# ---------------------------------------------------------------------------
# Passages for a player
# ---------------------------------------------------------------------------


def test_turns_without_speakers_are_the_segments_with_their_words():
    turns = formats.turns(PLAIN)
    assert [turn.text for turn in turns] == ["Hello world.", "Late."]
    first = turns[0]
    assert (first.start, first.end, first.speaker) == (0.0, 1.5, None)
    assert [(w.text, w.start, w.end) for w in first.words] == [
        ("Hello", 0.0, 0.5),
        ("world.", 0.6, 1.5),
    ]
    assert first.speaker_number == 0


def test_turns_split_where_the_speaker_changes_as_the_table_does():
    turns = formats.turns(SPEAKERS)
    assert [
        (turn.speaker, turn.speaker_number, turn.text) for turn in turns
    ] == [
        ("SPEAKER_00", 1, "Hi there."),
        ("SPEAKER_01", 2, "Yes."),
        ("UNKNOWN", 0, "um"),
        ("SPEAKER_01", 2, "Next."),
    ]
    assert (turns[1].start, turns[1].end) == (1.2, 1.6)
    table = formats.load_tsv_rows(formats.transcription_csv(SPEAKERS))
    assert [row["Text"] for row in table] == [turn.text for turn in turns]


def test_words_without_times_keep_their_place():
    transcript = Transcript(
        name="a.wav",
        language="en",
        duration_seconds=3.0,
        segments=[
            {
                "start": 0.0,
                "end": 2.0,
                "text": "In 2024 we",
                "words": [
                    {"word": "In", "start": 0.0, "end": 0.2},
                    {"word": "2024"},
                    {"word": "we", "start": 1.5, "end": 2.0},
                ],
            },
            {"start": 2.5, "end": 3.0, "text": " No words. "},
        ],
    )
    first, second = formats.turns(transcript)
    assert [(w.text, w.start) for w in first.words] == [
        ("In", 0.0),
        ("2024", None),
        ("we", 1.5),
    ]
    assert (second.text, second.start, second.words) == ("No words.", 2.5, ())


def diarized(*words, start=0.0, end=2.0):
    return Transcript(
        name="a.wav",
        language="en",
        duration_seconds=end,
        has_speakers=True,
        segments=[
            {
                "start": start,
                "end": end,
                "text": " ".join(word["word"] for word in words),
                "words": list(words),
            }
        ],
    )


IN = {"word": "In", "start": 0.0, "end": 0.2, "speaker": "SPEAKER_00"}
WE = {"word": "we", "start": 1.5, "end": 2.0, "speaker": "SPEAKER_00"}


# WhisperX cannot align some words (often numbers): they come without
# start, end and speaker, and the exports used to fail on them.
def test_unaligned_words_in_a_diarized_transcript_are_exported():
    transcript = diarized(IN, {"word": "2024"}, WE)
    assert formats.elan_tsv(transcript) == rows(
        "Start\tEnd\tSpeaker\tText",
        "00:00:00.000\t00:00:00.200\tSPEAKER_00\tIn",
        "00:00:00.200\t00:00:00.200\tUNKNOWN\t2024",
        "00:00:01.500\t00:00:02.000\tSPEAKER_00\twe",
    )
    files = formats.transcript_files(transcript, "a")
    assert files["a_text.txt"] == "In\n2024\nwe"
    table = formats.load_tsv_rows(files["a_transcription.csv"])
    turns = formats.turns(transcript)
    assert [row["Text"] for row in table] == [turn.text for turn in turns]


def test_an_unaligned_word_with_a_speaker_stays_in_its_turn():
    transcript = diarized(IN, {"word": "2024", "speaker": "SPEAKER_00"}, WE)
    assert formats.elan_tsv(transcript) == rows(
        "Start\tEnd\tSpeaker\tText",
        "00:00:00.000\t00:00:02.000\tSPEAKER_00\tIn 2024 we",
    )


def test_unaligned_words_at_the_edges_of_a_segment():
    transcript = diarized(
        {"word": "1990"},
        {"word": "was", "start": 3.4, "end": 3.6, "speaker": "SPEAKER_01"},
        {"word": "1991", "speaker": "SPEAKER_01"},
        start=3.0,
        end=4.0,
    )
    assert formats.elan_tsv(transcript) == rows(
        "Start\tEnd\tSpeaker\tText",
        "00:00:03.000\t00:00:03.000\tUNKNOWN\t1990",
        "00:00:03.400\t00:00:03.600\tSPEAKER_01\twas 1991",
    )


def test_unaligned_words_start_where_the_turn_before_ended():
    # The player puts the number where the segment table does, not at
    # 00:00, so the passages stay in order.
    turns = formats.turns(diarized(IN, {"word": "2024"}, WE))
    assert [(turn.speaker, turn.start, turn.end) for turn in turns] == [
        ("SPEAKER_00", 0.0, 0.2),
        ("UNKNOWN", 0.2, 0.2),
        ("SPEAKER_00", 1.5, 2.0),
    ]


def test_a_segment_whisperx_could_not_align_keeps_its_speaker_turn():
    # A segment that alignment failed on has text but no words; the
    # player showed it, and the speaker tables now have it too.
    transcript = diarized(IN, WE)
    transcript.segments.append(
        {
            "start": 2.35,
            "end": 4.1,
            "text": " Mm-hm, right. ",
            "words": [],
            "speaker": "SPEAKER_01",
        }
    )
    assert formats.elan_tsv(transcript) == rows(
        "Start\tEnd\tSpeaker\tText",
        "00:00:00.000\t00:00:02.000\tSPEAKER_00\tIn we",
        "00:00:02.350\t00:00:04.100\tSPEAKER_01\tMm-hm, right.",
    )
    table = formats.load_tsv_rows(formats.transcription_csv(transcript))
    turns = formats.turns(transcript)
    assert [row["Text"] for row in table] == [turn.text for turn in turns]


def test_turns_come_back_from_the_word_table():
    turns = formats.turns_from_table(formats.words_csv(SPEAKERS))
    assert [(turn.speaker_number, turn.text) for turn in turns] == [
        (1, "Hi there."),
        (2, "Yes."),
        (0, "um"),
        (2, "Next."),
    ]
    assert turns[0].words[1].start == 0.5
    assert turns[3].end == 5.5


def test_turns_come_back_from_segment_tables():
    for table in (
        formats.transcription_csv(SPEAKERS),
        formats.elan_tsv(SPEAKERS),
    ):
        turns = formats.turns_from_table(table)
        assert [(turn.speaker, turn.start) for turn in turns] == [
            ("SPEAKER_00", 0.0),
            ("SPEAKER_01", 1.2),
            ("UNKNOWN", 1.7),
            ("SPEAKER_01", 5.0),
        ]
        assert all(turn.words == () for turn in turns)


def test_a_word_table_without_speakers_has_none():
    turns = formats.turns_from_table(formats.words_csv(PLAIN))
    assert [turn.speaker for turn in turns] == [None, None]
    assert [turn.text for turn in turns] == ["Hello world.", "Late."]


def test_comma_separated_tables_are_read_too():
    turns = formats.turns_from_table(
        "Start,End,Text\n00:00:01.000,00:00:02.000,Hello\n"
    )
    assert [(turn.start, turn.end, turn.text) for turn in turns] == [
        (1.0, 2.0, "Hello")
    ]


@pytest.mark.parametrize(
    "text", ["", "name\tage\nx\t1\n", "Start\tEnd\n1\t2\n"]
)
def test_other_tables_are_not_transcripts(text):
    with pytest.raises(ValueError, match="not a transcript table"):
        formats.turns_from_table(text)
