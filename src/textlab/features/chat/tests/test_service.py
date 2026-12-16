"""The Chat service, with the Ollama model replaced by fakes."""

import io
import os
import zipfile
from types import SimpleNamespace

import fitz
import ollama
import pytest

from textlab.common.progress import CancelledError, Progress
from textlab.common.storage import Workspace
from textlab.features.chat import (
    context_window,
    documents,
    generation,
    router,
    service,
)
from textlab.features.chat.generation import Piece

# --- documents -----------------------------------------------------------


def test_documents_become_one_context_block():
    context, warnings = service.read_documents(
        [("notes.txt", b"Hello."), ("data.csv", b"a,b\n1,2\n")]
    )
    assert warnings == []
    assert "--- Start of file: notes.txt ---\nHello." in context
    assert "--- End of file: data.csv ---" in context
    assert "|---:|" in context  # the table as Markdown


def test_large_files_are_skipped_with_a_warning(monkeypatch):
    monkeypatch.setattr(documents, "MAX_FILE_MB", 0)
    context, warnings = service.read_documents([("big.txt", b"x")])
    assert context == ""
    assert warnings and "big.txt" in warnings[0]


def test_no_files_give_no_context():
    assert service.read_documents([]) == ("", [])


def pdf_bytes(text=""):
    with fitz.open() as doc:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
        return doc.tobytes()


def test_a_pdf_is_read_as_text():
    context, warnings = service.read_documents(
        [("paper.pdf", pdf_bytes("Results section"))]
    )
    assert warnings == []
    assert "Results section" in context


def test_a_scanned_pdf_is_skipped_with_a_warning():
    context, warnings = service.read_documents([("scan.pdf", pdf_bytes())])
    assert context == ""
    assert len(warnings) == 1 and "scan.pdf" in warnings[0]
    assert "OCR" in warnings[0]


def test_unreadable_files_are_skipped_with_a_warning():
    context, warnings = service.read_documents(
        [
            ("broken.pdf", b"not a pdf"),
            ("latin1.txt", "caf\xe9".encode("latin-1")),
            ("bad.json", b"{not json"),
            ("empty.txt", b"  \n"),
            ("notes.txt", b"Kept."),
        ]
    )
    assert "Kept." in context
    for name in ("broken.pdf", "latin1.txt", "bad.json", "empty.txt"):
        assert name not in context
        assert any(name in warning for warning in warnings)
    assert len(warnings) == 4


def test_unsupported_files_are_skipped_with_a_warning():
    context, warnings = service.read_documents([("image.png", b"\x89PNG")])
    assert context == ""
    assert warnings and "image.png" in warnings[0]


def test_tsv_and_json_files_are_read():
    context, warnings = service.read_documents(
        [
            ("data.tsv", b"name\tage\nAda\t36\n"),
            ("config.json", b'{"study": "pilot"}'),
        ]
    )
    assert warnings == []
    assert "| name" in context and "Ada" in context  # TSV as a table
    assert '{"study": "pilot"}' in context


def test_a_markdown_file_is_read_as_written():
    context, warnings = service.read_documents(
        [("README.md", b"# Study\n\n- one\n- two\n")]
    )
    assert warnings == []
    assert "# Study\n\n- one\n- two" in context


@pytest.fixture
def word():
    """Return an empty Word document and a function that reads it."""
    pytest.importorskip("pypandoc")
    document = pytest.importorskip("docx").Document()

    def read():
        buffer = io.BytesIO()
        document.save(buffer)
        return service.read_document("study.docx", buffer.getvalue())

    return document, read


def test_a_word_document_is_read_as_markdown(word):
    document, read = word
    document.add_heading("Study protocol", 0)
    document.add_heading("Methods", 1)
    paragraph = document.add_paragraph("We ask ")
    paragraph.add_run("open").bold = True
    paragraph.add_run(" questions.")
    document.add_paragraph("Interviews", style="List Bullet")
    found = read()
    assert (found.problem, found.kind) == ("", "Word")
    assert found.text.split("\n\n") == [
        "# Study protocol",  # pandoc alone drops the title
        "# Methods",
        "We ask **open** questions.",
        "- Interviews\n",
    ]


def test_a_word_table_with_merged_cells_keeps_its_text(word):
    # pandoc alone writes "[TABLE]" for a table Markdown cannot hold.
    document, read = word
    table = document.add_table(rows=3, cols=3)
    for row, cells in enumerate(table.rows):
        for column, cell in enumerate(cells.cells):
            cell.text = f"{row}{column}"
    table.cell(1, 0).merge(table.cell(1, 1))
    table.cell(0, 2).merge(table.cell(1, 2))
    table.cell(2, 0).paragraphs[0].style = "List Bullet"
    table.cell(2, 0).add_paragraph("more", style="List Bullet")
    table.cell(2, 1).add_paragraph("a paragraph")
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in read().text.splitlines()
        if line.startswith("|") and "---" not in line
    ]
    assert rows == [
        ["00", "01", "02 12"],
        ["10 11", "", ""],
        ["20 more", "21 a paragraph", "22"],
    ]


def test_a_word_document_without_text_is_skipped(word):
    _, read = word
    found = read()
    assert found.text == ""
    assert "study.docx" in found.problem and "OCR" in found.problem


def zip_bytes(**files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name.replace("__", "/") + ".xml", content)
    return buffer.getvalue()


def test_files_that_are_no_word_documents_are_skipped(monkeypatch):
    pytest.importorskip("pypandoc")
    # A document with a password is not a ZIP archive, like a .doc file.
    locked = service.read_document("a.docx", b"\xd0\xcf\x11\xe0")
    assert "password-protected" in locked.problem
    other = service.read_document("b.docx", zip_bytes(xl__workbook="<x/>"))
    assert "not a Word document" in other.problem
    monkeypatch.setattr(documents, "MAX_WORD_XML_MB", 0)
    large = service.read_document("c.docx", zip_bytes(word__document="<x/>"))
    assert "too long" in large.problem
    assert not locked.text + other.text + large.text


def test_long_tables_are_truncated():
    rows = "".join(f"{i}\n" for i in range(documents.MAX_TABLE_ROWS + 5))
    context, _ = service.read_documents([("n.csv", ("n\n" + rows).encode())])
    assert f"First {documents.MAX_TABLE_ROWS} of" in context


def test_every_document_type_can_be_uploaded():
    assert set(service.DOCUMENT_TYPES) == {
        "pdf",
        "docx",
        "txt",
        "md",
        "json",
        "csv",
        "tsv",
        "xls",
        "xlsx",
    }


# --- context window ------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", context_window.DEFAULT_CHAT_CONTEXT),
        ("65536", 65536),
        ("abc", context_window.DEFAULT_CHAT_CONTEXT),
        ("1024", context_window.MIN_CHAT_CONTEXT),
    ],
)
def test_the_context_window_can_be_configured(monkeypatch, value, expected):
    monkeypatch.setenv("TEXTLAB_CHAT_NUM_CTX", value)
    assert context_window.chat_context() == expected


def test_the_text_budget_leaves_room_for_the_answer(monkeypatch):
    monkeypatch.setenv("TEXTLAB_CHAT_NUM_CTX", "32768")
    budget = context_window.text_budget()
    assert 0 < budget
    assert (
        budget * context_window.ESTIMATE_MARGIN
        + context_window.RESPONSE_TOKENS
        <= 32768
    )


def test_history_keeps_the_newest_messages_that_fit():
    history = [
        {"role": "user", "content": "a" * 400},  # 100 tokens
        {"role": "assistant", "content": "b" * 400},
        {"role": "user", "content": "c" * 400},
    ]
    assert context_window.trim_history(history, 250) == history[1:]
    assert context_window.trim_history(history, 1000) == history
    assert context_window.trim_history(history, 50) == []


def usage(monkeypatch, history_tokens, document_tokens, budget=1000):
    monkeypatch.setattr(context_window, "text_budget", lambda: budget)
    history = [{"role": "user", "content": "h" * 4 * history_tokens}]
    return service.context_usage(
        history if history_tokens else [], "d" * 4 * document_tokens
    )


def test_the_usage_counts_the_conversation_and_the_documents(monkeypatch):
    result = usage(monkeypatch, 300, 200)
    assert (result.used_tokens, result.budget_tokens) == (500, 1000)
    assert result.history_tokens == 300
    assert result.fraction == 0.5
    assert result.window_tokens == context_window.chat_context()
    assert not (result.documents_split or result.history_trimmed)
    assert not result.suggest_new_chat


def test_a_nearly_full_conversation_suggests_a_new_chat(monkeypatch):
    assert usage(monkeypatch, 800, 0).suggest_new_chat
    trimmed = usage(monkeypatch, 800, 400)
    assert trimmed.history_trimmed and trimmed.suggest_new_chat


def test_long_documents_alone_do_not_suggest_a_new_chat(monkeypatch):
    # A new chat would send the documents again: it cannot help.
    assert not usage(monkeypatch, 0, 900).suggest_new_chat
    split = usage(monkeypatch, 100, 5000)
    assert split.documents_split
    assert not (split.history_trimmed or split.suggest_new_chat)
    # Read in parts, the conversation may use a quarter of the budget.
    crowded = usage(monkeypatch, 300, 5000)
    assert crowded.history_trimmed and crowded.suggest_new_chat


def test_texts_are_grouped_by_budget():
    texts = ["a" * 40, "b" * 40, "c" * 40, "d" * 400]  # 10, 10, 10, 100
    assert context_window.group_by_budget(texts, 25) == [
        texts[:2],
        [texts[2]],
        [texts[3]],
    ]


# --- answers -------------------------------------------------------------


def test_a_short_context_is_put_before_the_question(monkeypatch):
    sent = []

    def respond(model, messages, num_ctx, cancel=None):
        sent.append((model, messages, num_ctx))
        yield Piece("Let me see.", thinking=True)
        yield Piece("Hi")
        yield Piece(" there")

    monkeypatch.setattr(service, "stream_reply", respond)
    monkeypatch.setenv("TEXTLAB_CHAT_NUM_CTX", "16384")
    history = [{"role": "user", "content": "Earlier", "analysis": {}}]
    reply = "".join(service.answer("m", history, "What is it?", "### Context"))
    assert reply == "Hi there"
    model, messages, num_ctx = sent[0]
    assert (model, num_ctx) == ("m", 16384)
    assert messages == [
        {"role": "user", "content": "Earlier"},
        {
            "role": "user",
            "content": "### Context\n\nUser Question: What is it?",
        },
    ]


def test_old_turns_that_do_not_fit_are_left_out(monkeypatch):
    sent = []

    def respond(model, messages, num_ctx, cancel=None):
        sent.append(messages)
        yield Piece("ok")

    monkeypatch.setattr(service, "stream_reply", respond)
    monkeypatch.setattr(service, "text_budget", lambda: 300)
    history = [
        {"role": "user", "content": "old " * 400},  # 400 tokens
        {"role": "assistant", "content": "recent"},
    ]
    "".join(service.answer("m", history, "Q?"))
    assert sent[0] == [
        {"role": "assistant", "content": "recent"},
        {"role": "user", "content": "Q?"},
    ]


def test_a_context_that_fits_is_not_split(monkeypatch):
    sent = []

    def respond(model, messages, num_ctx, cancel=None):
        sent.append(messages)
        yield Piece("ok")

    def fail(*args, **kwargs):
        raise AssertionError("the context was split")

    monkeypatch.setattr(service, "stream_reply", respond)
    monkeypatch.setattr(service, "get_chunk_answer", fail)
    context = "x" * 40_000  # 10,000 tokens, within the default budget
    "".join(service.answer("m", [], "Summarize", context))
    assert context in sent[0][-1]["content"]


def test_a_long_context_is_answered_part_by_part(monkeypatch):
    partial = []
    windows = set()

    def chunk_answer(
        model, chunk, index, total, question, history, num_ctx, cancel=None
    ):
        partial.append((chunk, index, total))
        windows.add(num_ctx)
        return f"answer {index}"

    def synthesis(model, answers, question, history, num_ctx, cancel=None):
        windows.add(num_ctx)
        yield Piece(" + ".join(answers))

    monkeypatch.setattr(service, "text_budget", lambda: 1)
    monkeypatch.setattr(
        service, "chunk_text", lambda text, chunk_size_tokens: ["one", "two"]
    )
    monkeypatch.setattr(service, "get_chunk_answer", chunk_answer)
    monkeypatch.setattr(service, "stream_synthesis", synthesis)
    updates = []
    reply = "".join(
        service.answer(
            "m", [], "Q?", "a long context", on_progress=updates.append
        )
    )
    assert reply == "answer 1 + answer 2"
    assert partial == [("one", 1, 2), ("two", 2, 2)]
    assert [u.message for u in updates] == [
        "Analyzing document part 1 of 2 (~3 tokens total)...",
        "Analyzing document part 2 of 2 (~3 tokens total)...",
        "Synthesizing responses from 2 chunks...",
    ]
    assert updates[-1] == Progress("Synthesizing responses from 2 chunks...")
    assert windows == {context_window.chat_context()}


def test_parts_fill_the_budget(monkeypatch):
    sizes = []

    def chunk_text(text, chunk_size_tokens):
        sizes.append(chunk_size_tokens)
        return ["part"]

    monkeypatch.setattr(service, "text_budget", lambda: 1000)
    monkeypatch.setattr(service, "chunk_text", chunk_text)
    monkeypatch.setattr(
        service, "get_chunk_answer", lambda *args, **kwargs: "partial answer"
    )
    monkeypatch.setattr(
        service,
        "stream_synthesis",
        lambda model, answers, question, history, num_ctx, cancel=None: (
            Piece(answer) for answer in answers
        ),
    )
    history = [{"role": "user", "content": "h" * 400}]  # 100 tokens
    "".join(service.answer("m", history, "q" * 40, "x" * 8000))
    assert sizes == [1000 - 100 - 10]


def test_partial_answers_too_long_together_are_combined(monkeypatch):
    combined = []

    def combine(model, answers, question, history, num_ctx, cancel=None):
        combined.append(list(answers))
        return "c" * 40  # 10 tokens

    def synthesis(model, answers, question, history, num_ctx, cancel=None):
        yield Piece("|".join(answers))

    monkeypatch.setattr(service, "text_budget", lambda: 70)
    monkeypatch.setattr(
        service, "chunk_text", lambda text, chunk_size_tokens: ["1", "2", "3"]
    )
    monkeypatch.setattr(
        service, "get_chunk_answer", lambda *args, **kwargs: "a" * 120
    )
    monkeypatch.setattr(service, "get_combined_answer", combine)
    monkeypatch.setattr(service, "stream_synthesis", synthesis)
    reply = "".join(service.answer("m", [], "", "x" * 1000))
    # Three 30-token answers exceed the budget (69 tokens beside the
    # question): the first two are combined.
    assert combined == [["a" * 120, "a" * 120]]
    assert reply == "c" * 40 + "|" + "a" * 120


# --- generation ----------------------------------------------------------


def test_every_model_call_sets_the_context_window(monkeypatch):
    calls = []

    def chat(**request):
        calls.append(request)
        message = {"content": "text"}
        if request["stream"]:
            return iter([{"message": message}])
        return {"message": message}

    monkeypatch.setattr(generation.ollama, "chat", chat)
    history = [{"role": "user", "content": "h"}]
    assert list(generation.stream_reply("m", history, 4)) == [Piece("text")]
    assert generation.get_chunk_answer("m", "c", 1, 2, "q", [], 5) == "text"
    assert generation.get_combined_answer("m", ["a"], "q", [], 6) == "text"
    assert list(generation.stream_synthesis("m", ["a"], "q", [], 7))
    assert [c["options"]["num_ctx"] for c in calls] == [4, 5, 6, 7]
    assert all(c["messages"][0]["role"] == "system" for c in calls)


# --- routing -------------------------------------------------------------


def tool_call(arguments):
    function = {"name": "analyze_data", "arguments": arguments}
    return {"message": {"content": "", "tool_calls": [{"function": function}]}}


def test_a_data_question_goes_to_the_agents(monkeypatch):
    requests = []

    def chat(**request):
        requests.append(request)
        return tool_call('{"instruction": "Plot age"}')

    monkeypatch.setattr(router, "chat_no_think", chat)
    assert service.decide_tool_use("m", "plot age", "age: int") == (
        True,
        "Plot age",
    )
    # The same window as the answers, so routing does not reload the model.
    assert requests[0]["options"]["num_ctx"] == context_window.chat_context()


def test_an_empty_instruction_falls_back_to_the_message(monkeypatch):
    monkeypatch.setattr(
        router, "chat_no_think", lambda **request: tool_call({})
    )
    assert service.decide_tool_use("m", " plot it ", "") == (True, "plot it")


def test_plain_questions_and_errors_stay_in_the_chat(monkeypatch):
    monkeypatch.setattr(
        router,
        "chat_no_think",
        lambda **request: {"message": {"content": "Hello"}},
    )
    assert service.decide_tool_use("m", "hi", "") == (False, "")

    def fail(**request):
        raise RuntimeError("no tool support")

    monkeypatch.setattr(router, "chat_no_think", fail)
    assert service.decide_tool_use("m", "plot", "") == (False, "")


# --- exports -------------------------------------------------------------


def conversation():
    return [
        {"role": "user", "content": "Plot age"},
        {
            "role": "assistant",
            "content": "Done.",
            "analysis": {
                "artifacts": [
                    {
                        "filename": "hist.png",
                        "bytes": b"\x89PNG",
                        "code": "plt.hist()",
                        "tool_name": "plot_static_histogram",
                        "fig_json": None,
                    }
                ],
                "stats": [
                    {
                        "title": "t-test",
                        "result": "p = 0.1",
                        "code": "print(1)",
                    }
                ],
                "run_id": "chat-1",
            },
        },
    ]


def test_exports_include_charts_and_statistics():
    messages = conversation()
    assert service.has_analysis_plots(messages)
    markdown = service.format_chat_history(messages)
    assert "### User\nPlot age" in markdown
    assert "data:image/png;base64," in markdown
    assert "**t-test**" in markdown and "```python\nprint(1)" in markdown
    html = service.format_chat_history_html(messages)
    assert "<img src='data:image/png;base64," in html
    assert not service.has_analysis_plots(messages[:1])


# --- conversation folders and analysis -----------------------------------


def test_a_conversation_folder_is_private_and_removable(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path / "workspace")
    monkeypatch.setattr(service, "get_workspace", lambda: workspace)
    folder = service.conversation_folder()
    assert os.path.dirname(folder) == str(workspace.dir("chat"))
    service.discard_conversation_folder(folder)
    assert not os.path.exists(folder)


def test_a_data_question_starts_an_agent_run(monkeypatch):
    started = []

    def start(request, *, data_path, run_prefix):
        started.append((request, data_path, run_prefix))
        return SimpleNamespace(run_id="chat-1")

    monkeypatch.setattr(service.visualization, "start_analysis", start)
    run = service.start_data_analysis("Plot age", "/w/data.csv", "m")
    ((request, data_path, prefix),) = started
    assert (request.model, request.prompt) == ("m", "Plot age")
    assert (data_path, prefix, run.run_id) == ("/w/data.csv", "chat", "chat-1")


# --- attachments one by one ------------------------------------------------


def test_each_attachment_is_read_on_its_own():
    note = service.read_document("notes.txt", b"Hello.")
    scan = service.read_document("scan.pdf", pdf_bytes())
    assert (note.name, note.size, note.text, note.problem) == (
        "notes.txt",
        6,
        "Hello.",
        "",
    )
    assert scan.text == "" and "OCR" in scan.problem
    assert (note.kind, scan.kind) == ("Text", "PDF")
    assert service.read_document("data.xlsx", b"").kind == "Table"
    context = service.document_context([note, scan])
    assert (
        context
        == service.read_documents(
            [("notes.txt", b"Hello."), ("scan.pdf", pdf_bytes())]
        )[0]
    )
    assert "scan.pdf" not in context
    assert service.document_context([scan]) == ""


# --- streaming, thinking and stopping --------------------------------------


def test_thinking_and_answer_come_apart(monkeypatch):
    chunks = [
        {"message": {"thinking": "Hm", "content": None}},
        {"message": {"thinking": "...", "content": ""}},
        {"message": {"content": "Yes"}},
        SimpleNamespace(message=SimpleNamespace(thinking=None, content=".")),
    ]
    monkeypatch.setattr(
        generation.ollama, "chat", lambda **request: iter(chunks)
    )
    assert list(generation.stream_reply("m", [], 8)) == [
        Piece("Hm", thinking=True),
        Piece("...", thinking=True),
        Piece("Yes"),
        Piece("."),
    ]
    # Answers that are not streamed leave the thinking out.
    assert generation.get_chunk_answer("m", "c", 1, 1, "q", [], 8) == "Yes."
    assert "".join(service.answer("m", [], "q")) == "Yes."


def test_a_reply_stops_at_once_even_while_the_model_loads(monkeypatch):
    import threading

    release = threading.Event()
    closed = threading.Event()

    def chat(**request):
        def stream():
            try:
                release.wait(5)  # the model is loading
                yield {"message": {"content": "late"}}
                yield {"message": {"content": "never"}}
            finally:
                closed.set()

        return stream()

    monkeypatch.setattr(generation, "CANCEL_POLL", 0.01)
    monkeypatch.setattr(generation.ollama, "chat", chat)
    cancel = threading.Event()
    cancel.set()
    pieces = generation.stream_reply("m", [], 8, cancel)
    with pytest.raises(CancelledError):
        next(pieces)
    # The request is closed when its next piece arrives.
    release.set()
    assert closed.wait(5)


def test_errors_of_a_stream_reach_the_reader(monkeypatch):
    import threading

    def chat(**request):
        def stream():
            yield {"message": {"content": "Hel"}}
            raise generation.ollama.ResponseError("model not found", 404)

        return stream()

    monkeypatch.setattr(generation.ollama, "chat", chat)
    with pytest.raises(generation.ollama.ResponseError):
        list(generation.stream_reply("m", [], 8, threading.Event()))


# --- replying to a message --------------------------------------------------


@pytest.fixture
def model_server(monkeypatch):
    """A model server that has the model, loaded, and answers with pieces."""
    calls = []

    def stream_reply(model, messages, num_ctx, cancel=None):
        calls.append(messages)
        yield Piece("Think", thinking=True)
        yield Piece("The answer")
        yield Piece(" is 42.")

    monkeypatch.setattr(service, "model_installed", lambda model: True)
    monkeypatch.setattr(service, "is_model_loaded", lambda model: True)
    monkeypatch.setattr(service, "stream_reply", stream_reply)
    return calls


def test_a_reply_keeps_its_thinking_apart(model_server):
    drafts, updates = [], []
    reply = service.respond(
        "m",
        [{"role": "user", "content": "Hi"}],
        "What is it?",
        context="### Context",
        on_progress=updates.append,
        on_draft=drafts.append,
    )
    assert (reply.model, reply.text, reply.thinking) == (
        "m",
        "The answer is 42.",
        "Think",
    )
    assert not reply.stopped and reply.analysis is None
    assert drafts[-1] == service.Draft("Think", "The answer is 42.")
    assert drafts[0] == service.Draft("Think", "")
    assert updates == [Progress("Waiting for the model")]
    assert reply.message() == {
        "role": "assistant",
        "content": "The answer is 42.",
    }
    assert model_server[0][-1]["content"].startswith("### Context")


def test_a_stopped_reply_keeps_what_was_written(monkeypatch, model_server):
    import threading

    cancel = threading.Event()

    def stream_reply(model, messages, num_ctx, cancel=None):
        yield Piece("Half an")
        cancel.set()
        raise CancelledError("stopped")

    monkeypatch.setattr(service, "stream_reply", stream_reply)
    reply = service.respond("m", [], "Q?", cancel=cancel)
    assert reply.stopped and reply.text == "Half an"


def test_a_missing_model_is_downloaded_first(monkeypatch, model_server):
    pulled = []

    def pull(model, stream):
        pulled.append(model)
        yield {"status": "pulling", "total": 4, "completed": 1}
        yield {"status": "success"}

    monkeypatch.setattr(service, "model_installed", lambda model: False)
    monkeypatch.setattr(service, "is_model_loaded", lambda model: False)
    monkeypatch.setattr(ollama, "pull", pull)
    updates = []
    service.respond("big:1b", [], "Q?", on_progress=updates.append)
    assert pulled == ["big:1b"]
    assert updates[:2] == [
        Progress("Downloading big:1b"),
        Progress("Downloading big:1b", 0.25),
    ]
    assert updates[2].message.startswith("Loading big:1b")


class FakeRun:
    """An agents' run that ends after it was looked at twice."""

    def __init__(self, status, result=None, error=None):
        self.logs = [("info", "Planning")]
        self.final = status
        self.status = service.visualization.RUNNING
        self.result = result
        self.error = error
        self.looks = 0
        self.cancelled = False

    @property
    def running(self):
        self.looks += 1
        if self.looks > 2:
            self.status = self.final
            return False
        return True

    def cancel(self):
        self.cancelled = True


TABLE = service.DataTable("data.csv", "/w/data.csv", "age: int")


def test_a_data_question_is_answered_by_the_agents(monkeypatch, model_server):
    result = SimpleNamespace(
        summary="Age is normal.",
        to_payload=lambda: {"artifacts": [], "stats": [], "run_id": "r"},
    )
    started = []

    def start(instruction, data_path, model):
        started.append((instruction, data_path, model))
        return FakeRun(service.visualization.DONE, result)

    monkeypatch.setattr(service, "ANALYSIS_POLL", 0)
    monkeypatch.setattr(
        service, "decide_tool_use", lambda *args, **kwargs: (True, "Plot age")
    )
    monkeypatch.setattr(service, "start_data_analysis", start)
    drafts = []
    reply = service.respond(
        "m", [], "Show me age", table=TABLE, on_draft=drafts.append
    )
    assert started == [("Plot age", "/w/data.csv", "m")]
    assert reply.text == "Age is normal."
    assert reply.analysis == {"artifacts": [], "stats": [], "run_id": "r"}
    assert reply.activity == (("info", "Planning"),)
    assert drafts == [service.Draft(activity=(("info", "Planning"),))]
    assert reply.message()["analysis"]["run_id"] == "r"
    assert model_server == []  # the chat model did not answer


def test_other_questions_about_a_table_go_to_the_chat_model(
    monkeypatch, model_server
):
    monkeypatch.setattr(
        service, "decide_tool_use", lambda *args, **kwargs: (False, "")
    )
    reply = service.respond("m", [], "What is the first row?", table=TABLE)
    assert reply.text == "The answer is 42." and reply.analysis is None


@pytest.mark.parametrize(
    ("status", "message"),
    [("timeout", "took longer than 10 minutes"), ("error", "failed: boom")],
)
def test_agents_that_fail_raise_a_message(
    monkeypatch, model_server, status, message
):
    monkeypatch.setattr(service, "ANALYSIS_POLL", 0)
    monkeypatch.setattr(
        service, "decide_tool_use", lambda *args, **kwargs: (True, "")
    )
    monkeypatch.setattr(
        service,
        "start_data_analysis",
        lambda *args: FakeRun(status, error="boom"),
    )
    with pytest.raises(service.AnalysisError, match=message):
        service.respond("m", [], "Plot", table=TABLE)


def test_stopping_the_agents_waits_for_their_step(monkeypatch, model_server):
    import threading

    run = FakeRun(service.visualization.CANCELLED)
    monkeypatch.setattr(service, "ANALYSIS_POLL", 0)
    monkeypatch.setattr(
        service, "decide_tool_use", lambda *args, **kwargs: (True, "Plot")
    )
    cancel = threading.Event()

    def start(*args):
        cancel.set()
        return run

    monkeypatch.setattr(service, "start_data_analysis", start)
    reply = service.respond("m", [], "Plot", table=TABLE, cancel=cancel)
    assert run.cancelled and reply.stopped and reply.text == ""


def test_tables_are_kept_apart_and_discarded(tmp_path):
    first = service.keep_table("a.csv", b"x,y\n1,2\n", str(tmp_path))
    second = service.keep_table("b.csv", b"x,y\n3,4\n", str(tmp_path))
    assert first.path != second.path
    with open(first.path, "rb") as file:
        assert file.read() == b"x,y\n1,2\n"
    assert first.name == "a.csv" and "x" in first.schema
    service.discard_table(first)
    assert not os.path.exists(first.path)
    assert os.path.exists(second.path)
