"""Topic names from a language model, with the model replaced by a fake.

The fake stands in for ``chat_no_think``; it answers from a list and
records what it was asked.
"""

import dataclasses
import io
import json
import threading
import zipfile

import ollama
import pandas as pd
import pytest

from textlab.common.progress import CancelledError
from textlab.features.topic_modeling import naming, reports
from textlab.features.topic_modeling.models import (
    MIXED_LANGUAGE,
    Algorithm,
    Notice,
    TopicModelingConfig,
    TopicModelingResult,
    TopicName,
    TopicOverview,
    TopicSummary,
)

TAXES = {"name": "Local taxes", "description": "People want lower taxes."}
CUP = {"name": "Cup win", "description": "The club won."}


def config(**changes):
    values = dict(
        algorithm=Algorithm.BERTOPIC,
        language="English",
        text_column="Text",
        naming_model="llm:8b",
    )
    return TopicModelingConfig(**{**values, **changes})


def make_result(**changes):
    """Return a run of two topics; the third document is an outlier."""
    topic_df = pd.DataFrame(
        {"Topic": [1, 2], "Count": [1, 1], "Keywords": ["tax, town", "cup"]}
    )
    docs_df = pd.DataFrame(
        {
            "Dominant_Topic": [1, 2, "Outlier"],
            "Topic_Confidence": [0.9, 0.8, None],
            "Text": ['taxes, "high"\nin town', "007", "a\rb"],
            "Note": [None, "NA", "x"],
        }
    )
    values = dict(
        algorithm=Algorithm.BERTOPIC,
        enable_dtm=False,
        topic_df=topic_df,
        dashboard_assets={"bars.html": "<html>tax</html>"},
        evaluation_metrics={},
        zip_bytes=reports.build_results_zip(
            "settings", docs_df, topic_df, {"bars.html": "<html>tax</html>"}
        ),
        notices=[Notice("info", "before")],
        overview=TopicOverview(
            documents=3,
            outliers=1,
            topics=[
                TopicSummary(1, ["tax", "town"], [1.0, 0.5], 1, ["taxes"]),
                TopicSummary(2, ["cup"], [1.0], 1, ["the cup"]),
            ],
        ),
    )
    return TopicModelingResult(**{**values, **changes})


@pytest.fixture
def model(monkeypatch):
    """Fake the model: ``answers`` are given in order, errors raised."""

    class Model:
        answers = []
        requests = []
        loaded = True

        def chat(self, name, messages, **kwargs):
            self.requests.append((name, messages, kwargs))
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            if isinstance(answer, dict):
                answer = json.dumps(answer)
            return {"message": {"role": "assistant", "content": answer}}

        def asked(self, index):
            return self.requests[index][1][-1]["content"]

    fake = Model()
    fake.answers, fake.requests = [], []
    monkeypatch.setattr(naming, "chat_no_think", fake.chat)
    monkeypatch.setattr(naming, "is_model_loaded", lambda name: fake.loaded)
    return fake


def members(result):
    with zipfile.ZipFile(io.BytesIO(result.zip_bytes)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def table(data):
    return pd.read_csv(
        io.BytesIO(data),
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
        lineterminator="\n",
    )


# --- a whole run ---------------------------------------------------------


def test_every_topic_gets_a_name_in_everything_the_run_gives(model):
    model.answers = [TAXES, CUP]
    before = make_result()
    updates = []
    result = naming.name_topics(before, config(), on_progress=updates.append)

    assert [
        (topic.name, topic.description) for topic in result.overview.topics
    ] == [tuple(TAXES.values()), tuple(CUP.values())]
    assert result.topic_df.columns.tolist() == [
        "Topic",
        "Name",
        "Count",
        "Keywords",
        "Description",
    ]
    assert result.topic_df["Name"].tolist() == ["Local taxes", "Cup win"]
    assert result.notices == before.notices
    assert [(u.message, u.fraction) for u in updates] == [
        ("Naming topic 1 of 2", 0.0),
        ("Naming topic 2 of 2", 0.5),
    ]
    # The run it was given is as it was.
    assert before.overview.topics[0].name == ""
    assert "Name" not in before.topic_df


def test_the_download_gets_the_names_and_keeps_the_texts(model):
    model.answers = [TAXES, CUP]
    before = make_result()
    files = members(naming.name_topics(before, config()))
    assert list(files) == list(members(before))
    assert files["bars.html"] == b"<html>tax</html>"

    documents = table(files["document_topics.csv"])
    assert documents.columns.tolist() == [
        "Dominant_Topic",
        "Topic_Name",
        "Topic_Confidence",
        "Text",
        "Note",
    ]
    assert documents["Topic_Name"].tolist() == ["Local taxes", "Cup win", ""]
    # Line breaks, leading zeros and "NA" are kept as they were.
    rest = documents.drop(columns="Topic_Name")
    original = table(members(before)["document_topics.csv"])
    pd.testing.assert_frame_equal(rest, original)
    assert rest["Text"].tolist() == ['taxes, "high"\nin town', "007", "a\rb"]

    keywords = table(files["topic_keywords.csv"])
    assert keywords["Description"].tolist()[1] == "The club won."
    report = files["run_configuration.txt"].decode()
    assert report.startswith("settings\n")
    assert "Language Model: llm:8b" in report
    assert "Topics Named: 2 of 2" in report


def test_lda_numbers_written_as_decimals_find_their_names():
    data = reports.build_results_zip(
        "settings",
        pd.DataFrame({"Dominant_Topic": [1, None, 10], "Text": list("abc")}),
        pd.DataFrame({"Topic": [1, 10]}),
        {},
    )
    named = reports.add_topic_names(
        data, pd.DataFrame(), {"1": "One", "10": "Ten"}, ""
    )
    with zipfile.ZipFile(io.BytesIO(named)) as archive:
        documents = table(archive.read("document_topics.csv"))
    assert documents["Topic_Name"].tolist() == ["One", "", "Ten"]


def test_a_name_column_of_the_collection_gives_way():
    # For example a download that is analyzed again.
    docs = pd.DataFrame({"Dominant_Topic": [1], "Topic_Name": ["old"]})
    named = reports.add_topic_names(
        reports.build_results_zip("", docs, pd.DataFrame({"Topic": [1]}), {}),
        pd.DataFrame(),
        {"1": "new"},
        "",
    )
    with zipfile.ZipFile(io.BytesIO(named)) as archive:
        documents = table(archive.read("document_topics.csv"))
    assert documents.columns.tolist() == ["Dominant_Topic", "Topic_Name"]
    assert documents["Topic_Name"].tolist() == ["new"]


def test_without_an_overview_the_table_is_named(model):
    model.answers = [TAXES, CUP]
    result = naming.name_topics(make_result(overview=None), config())
    assert result.overview is None
    assert result.topic_df["Name"].tolist() == ["Local taxes", "Cup win"]
    assert model.asked(0).startswith("Keywords: tax, town\n\n")
    assert "Documents:" not in model.asked(0)


def test_nothing_is_asked_without_a_model_or_topics(model):
    before = make_result()
    assert naming.name_topics(before, config(naming_model=None)) is before
    empty = make_result(overview=TopicOverview(3, 3, []))
    assert naming.name_topics(empty, config()) is empty
    assert model.requests == []


# --- what the model is asked ---------------------------------------------


def test_the_model_sees_keywords_examples_and_the_names_given(model):
    model.answers = [TAXES, CUP]
    naming.name_topics(make_result(), config(language="German"))
    name, messages, options = model.requests[0]
    assert name == "llm:8b"
    assert [message["role"] for message in messages] == ["system", "user"]
    assert options["json_schema"] == naming.NAME_SCHEMA
    assert options["timeout"] == naming.REQUEST_TIMEOUT
    first, second = model.asked(0), model.asked(1)
    assert "Keywords: tax, town" in first
    assert "1. taxes" in first
    assert "in German." in first
    assert "already called" not in first
    assert "already called: Local taxes." in second


def test_a_mixed_collection_is_named_in_its_main_language():
    topic = TopicSummary(1, ["tax"], [1.0], 1, [])
    request = naming.build_request(topic, MIXED_LANGUAGE)
    assert MIXED_LANGUAGE not in request
    assert "most of these documents" in request


def test_loading_the_model_is_announced(model):
    model.loaded = False
    model.answers = [TAXES, CUP]
    updates = []
    naming.name_topics(make_result(), config(), on_progress=updates.append)
    assert updates[0].message.startswith("Loading llm:8b into GPU memory")
    assert updates[1].message == "Naming topic 2 of 2"


# --- what it answers -----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "Local taxes", "description": "Lower taxes."}',
        '<think>{"name"?}</think>{"name": "Local taxes", '
        '"description": "Lower taxes."}',
        'So {that is it.</think> {"name": "Local taxes", '
        '"description": "Lower taxes."}',
        'Here:\n```json\n{"name": "\\"Local  taxes\\"",\n'
        '"description": "Lower\ntaxes."}\n```',
    ],
)
def test_an_answer_is_read_with_whatever_is_around_it(text):
    assert naming.parse_answer(text) == TopicName(
        "Local taxes", "Lower taxes."
    )


@pytest.mark.parametrize(
    "text",
    ["", "Local taxes", "}{", '{"name": ""}', '{"name": 3}', '{"title": "x"}'],
)
def test_an_answer_without_a_name_is_refused(text):
    assert naming.parse_answer(text) is None


def test_a_name_without_a_description_is_enough():
    assert naming.parse_answer('{"name": "Taxes"}') == TopicName("Taxes", "")


def test_long_names_are_cut_at_a_word():
    answer = {"name": "word " * 40, "description": "long " * 200}
    name = naming.parse_answer(json.dumps(answer))
    assert len(name.name) <= naming.NAME_CHARACTERS + 1
    assert name.name.endswith("word…")
    assert len(name.description) <= naming.DESCRIPTION_CHARACTERS + 1


@pytest.mark.parametrize(
    "first", ["no JSON", ollama.ResponseError("format is not supported")]
)
def test_a_model_without_schemas_is_asked_again_without(model, first):
    model.answers = [first, TAXES, CUP]
    result = naming.name_topics(make_result(), config())
    assert result.topic_df["Name"].tolist() == ["Local taxes", "Cup win"]
    assert [kwargs["json_schema"] for _, _, kwargs in model.requests] == [
        naming.NAME_SCHEMA,
        None,
        naming.NAME_SCHEMA,
    ]


# --- when it goes wrong --------------------------------------------------


def test_a_topic_without_a_readable_answer_keeps_its_keywords(model):
    model.answers = ["?", "?", CUP]
    result = naming.name_topics(make_result(), config())
    assert [topic.name for topic in result.overview.topics] == ["", "Cup win"]
    notice = result.notices[-1]
    assert notice.level == "warning"
    assert notice.message.startswith(
        "1 of 2 topics have no name: the answer of llm:8b could not be read."
    )
    report = members(result)["run_configuration.txt"].decode()
    assert "Topics Named: 1 of 2" in report


def test_a_failing_server_keeps_the_run_and_the_names_so_far(model):
    model.answers = [TAXES, ConnectionError("refused")]
    result = naming.name_topics(make_result(), config())
    assert result.topic_df["Name"].tolist() == ["Local taxes", ""]
    assert "1 of 2 topics have no name: llm:8b failed (refused)" in (
        result.notices[-1].message
    )


def test_a_model_that_is_missing_leaves_the_run_as_it_is(model):
    error = ollama.ResponseError("model not found")
    model.answers = [error, error]
    before = make_result()
    result = naming.name_topics(before, config())
    assert result.zip_bytes == before.zip_bytes
    assert result.overview == before.overview
    assert result.notices[0] == Notice("info", "before")
    assert result.notices[1].message.startswith(
        "The topics have no name: llm:8b failed (model not found"
    )


def test_a_download_that_cannot_be_rewritten_keeps_the_run(model):
    model.answers = [TAXES, CUP]
    before = make_result(zip_bytes=b"not a zip")
    result = naming.name_topics(before, config())
    expected = dataclasses.replace(before, notices=result.notices)
    assert result == expected
    assert "could not be added to the results" in result.notices[-1].message


def test_cancelling_stops_before_the_next_topic(model):
    cancel = threading.Event()
    model.answers = [TAXES, CUP]
    with pytest.raises(CancelledError):
        naming.name_topics(
            make_result(),
            config(),
            on_progress=lambda update: cancel.set(),
            cancel=cancel,
        )
    assert len(model.requests) == 1
