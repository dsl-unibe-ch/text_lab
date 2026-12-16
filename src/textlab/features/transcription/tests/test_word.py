"""The Word export: paragraphs to read, with speakers and times."""

import io

import pytest

from textlab.features.transcription import editing, formats, word
from textlab.features.transcription.models import Transcript

S0, S1 = "SPEAKER_00", "SPEAKER_01"


def segment(start, end, text, speaker=None):
    """A segment whose words share its time and speaker."""
    words = [
        {"word": item, "start": start, "end": end} for item in text.split()
    ]
    if speaker:
        words = [{**item, "speaker": speaker} for item in words]
    return {"start": start, "end": end, "text": text, "words": words}


def transcript(*segments, speakers=True, language="de", duration=192.0):
    return Transcript(
        name="Interview 1.m4a",
        language=language,
        duration_seconds=duration,
        segments=list(segments),
        has_speakers=speakers,
    )


TALK = transcript(
    segment(0.0, 4.0, "Guten Morgen.", S0),
    segment(4.5, 9.0, "Wie geht es Ihnen?", S0),
    segment(65.2, 70.0, "Danke, gut.", S1),
    segment(71.0, 75.0, "Schön.", S0),
)


def opened(content):
    """Open a written document with python-docx."""
    docx = pytest.importorskip("docx")
    return docx.Document(io.BytesIO(content))


def lines(document):
    return [(item.style.name, item.text) for item in document.paragraphs]


def test_a_speakers_passages_are_joined():
    assert word.paragraphs(TALK) == [
        word.Paragraph(0.0, "Speaker 1", "Guten Morgen. Wie geht es Ihnen?"),
        word.Paragraph(65.2, "Speaker 2", "Danke, gut."),
        word.Paragraph(71.0, "Speaker 1", "Schön."),
    ]


def test_a_long_speech_gets_a_time_about_every_minute():
    speech = transcript(
        *(
            segment(start, start + 19, f"At {start}.", S0)
            for start in range(0, 140, 20)
        )
    )
    found = word.paragraphs(speech)
    assert [item.start for item in found] == [0, 60, 120]
    assert found[0].text == "At 0. At 20. At 40."


def test_without_speakers_there_are_only_times():
    found = word.paragraphs(
        transcript(
            segment(0.0, 5.0, "One."),
            segment(6.0, 9.0, "Two."),
            segment(80.0, 90.0, "Three."),
            speakers=False,
        )
    )
    assert found == [
        word.Paragraph(0.0, "", "One. Two."),
        word.Paragraph(80.0, "", "Three."),
    ]


def test_a_word_without_a_time_stays_in_its_speakers_sentence():
    # WhisperX gives numbers it cannot align no time and no speaker.
    def said(after):
        return transcript(
            {
                "start": 0.0,
                "end": 3.0,
                "text": "In 2024 we",
                "words": [
                    {"word": "In", "start": 0.0, "end": 0.5, "speaker": S0},
                    {"word": "2024"},
                    {"word": "we", "start": 2.0, "end": 3.0, "speaker": after},
                ],
            }
        )

    assert word.paragraphs(said(S0)) == [
        word.Paragraph(0.0, "Speaker 1", "In 2024 we")
    ]
    # Between two speakers, nobody knows who said it.
    assert [item.speaker for item in word.paragraphs(said(S1))] == [
        "Speaker 1",
        "Unknown",
        "Speaker 2",
    ]


def test_the_document_shows_speakers_and_times():
    document = opened(word.transcript_docx(TALK, "Interview 1"))
    assert lines(document) == [
        ("Title", "Interview 1"),
        ("Subtitle", "Recording of 3m 12s, 2 speakers"),
        (word.SPEAKER_STYLE, "Speaker 1  00:00:00"),
        (word.TEXT_STYLE, "Guten Morgen. Wie geht es Ihnen?"),
        (word.SPEAKER_STYLE, "Speaker 2  00:01:05"),
        (word.TEXT_STYLE, "Danke, gut."),
        (word.SPEAKER_STYLE, "Speaker 1  00:01:11"),
        (word.TEXT_STYLE, "Schön."),
    ]
    assert document.core_properties.title == "Interview 1"
    assert document.core_properties.author == "Text Lab"


def test_a_speaker_is_named_only_when_it_changes():
    speech = transcript(
        segment(0.0, 50.0, "First.", S0), segment(61.0, 70.0, "Second.", S0)
    )
    document = opened(word.transcript_docx(speech, "Talk"))
    assert [text for _, text in lines(document)][1:] == [
        "Recording of 3m 12s, 1 speaker",
        "Speaker 1  00:00:00",
        "First.",
        "00:01:01",
        "Second.",
    ]


@pytest.mark.parametrize(
    ("language", "tags"), [("de", ["de-DE"]), ("ja", []), ("", [])]
)
def test_the_spelling_check_knows_the_language(language, tags):
    talk = transcript(segment(0.0, 1.0, "Text."), language=language)
    document = opened(word.transcript_docx(talk, "Talk"))
    namespace = document.styles.element.nsmap["w"]
    found = document.styles.element.iter(f"{{{namespace}}}lang")
    assert [item.get(f"{{{namespace}}}val") for item in found] == tags


def test_characters_word_cannot_hold_are_left_out():
    talk = transcript(segment(0.0, 1.0, "Bad\x03 text\x00."), duration=0.0)
    document = opened(word.transcript_docx(talk, "A\x01 title"))
    texts = [text for _, text in lines(document)]
    assert texts[0] == "A title"
    assert texts[-1] == "Bad text."


def test_an_empty_transcript_is_a_document_too():
    empty = transcript(speakers=False, duration=0.0)
    assert lines(opened(word.transcript_docx(empty, "Silence"))) == [
        ("Title", "Silence")
    ]


def test_corrected_passages_give_the_same_paragraphs():
    turns = formats.turns(TALK)
    rebuilt = editing.transcript_from_turns(turns, "Interview 1")
    assert word.paragraphs(rebuilt) == word.paragraphs(TALK)
    turns[2] = editing.edit_turn(turns[2], "Danke, sehr gut.")
    corrected = editing.transcript_from_turns(turns, "Interview 1")
    assert word.paragraphs(corrected)[1].text == "Danke, sehr gut."
