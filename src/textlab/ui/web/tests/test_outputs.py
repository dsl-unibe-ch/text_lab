"""The session's outputs: the files of all finished jobs as one ZIP, offered
in the status bar, and the warning before the session ends."""

import io
import threading
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from textlab.ui.web import outputs
from textlab.ui.web.app import create_app
from textlab.ui.web.jobs import Download, JobState
from textlab.ui.web.settings import WebSettings
from textlab.ui.web.tests.conftest import BASE, PASSWORD, wait_for
from textlab.ui.web.tests.test_job_pages import read_events, submit_demo


def run_job(
    runner,
    title,
    page="transcription",
    files=(),
    extra=(),
    *,
    fail=False,
    gate=None,
):
    """Run a job that offers ``files`` (name, bytes) written to its outputs,
    and the downloads in ``extra``; wait until it ends unless ``gate`` holds
    it."""

    def work(context):
        if gate is not None:
            assert gate.wait(10)
        for name, content in files:
            path = context.outputs / name
            path.write_bytes(content)
            context.offer(Download(name, f"File {name}", path=path))
        for item in extra:
            context.offer(item)
        if fail:
            raise RuntimeError("The job failed on purpose.")
        return None

    job = runner.create(title=title, page=page)
    runner.submit(job, work)
    if gate is None:
        wait_for(lambda: not job.active)
    return job


def fetch_zip(client):
    response = client.get(f"{BASE}/outputs")
    assert response.status_code == 200, response.text[:300]
    assert response.headers["content-type"] == "application/zip"
    return response, zipfile.ZipFile(io.BytesIO(response.content))


def test_the_status_bar_offers_the_outputs_once_a_job_has_files(
    client, runner
):
    page = client.get(f"{BASE}/").text
    assert 'id="session-outputs" aria-disabled="true"' in page
    assert f'href="{BASE}/outputs"' not in page

    run_job(runner, "interview.mp3", files=[("interview.srt", b"1\n")])
    page = client.get(f"{BASE}/transcription").text
    assert f'id="session-outputs" href="{BASE}/outputs" download' in page
    assert "The files of 1 finished job, as one ZIP" in page


def test_jobs_without_listed_files_do_not_count_as_outputs(client, runner):
    run_job(runner, "failed.mp3", files=[("a.txt", b"a")], fail=True)
    run_job(
        runner,
        "player only",
        extra=[Download("play.mp3", "Player", data=b"ID3", listed=False)],
    )
    page = client.get(f"{BASE}/").text
    assert 'id="session-outputs" aria-disabled="true"' in page
    response = client.get(f"{BASE}/outputs")
    assert response.status_code == 404
    assert "No job has finished with files" in response.text


def test_the_zip_holds_one_folder_per_finished_job(client, runner):
    run_job(
        runner,
        "interview.mp3",
        files=[("interview.srt", b"1\n00:00 --> 00:01\nHallo\n")],
        extra=[
            Download("Grüße.txt", "Notes", data="Grüße\n".encode()),
            Download("bundle.zip", "All", data=b"PK\x05\x06" + bytes(18)),
            Download("play.mp3", "Player", data=b"ID3", listed=False),
        ],
    )
    run_job(runner, "broken.mp3", files=[("x.txt", b"x")], fail=True)
    run_job(runner, "letter: draft/2", page="demo", files=[("a.txt", b"a")])

    response, archive = fetch_zip(client)

    name = response.headers["content-disposition"]
    assert 'filename="text-lab-outputs-' in name and '.zip"' in name
    first = "01 Transcription - interview.mp3"
    second = "02 Demo - letter_ draft_2"
    assert sorted(archive.namelist()) == sorted(
        [
            f"{first}/interview.srt",
            f"{first}/Grüße.txt",
            f"{first}/bundle.zip",
            f"{second}/a.txt",
            outputs.README_NAME,
        ]
    )
    assert archive.read(f"{first}/Grüße.txt").decode() == "Grüße\n"
    assert archive.read(f"{second}/a.txt") == b"a"
    stored = archive.getinfo(f"{first}/bundle.zip").compress_type
    assert stored == zipfile.ZIP_STORED
    deflated = archive.getinfo(f"{first}/interview.srt").compress_type
    assert deflated == zipfile.ZIP_DEFLATED
    readme = archive.read(outputs.README_NAME).decode()
    assert first in readme and second in readme
    assert "interview.srt  (File interview.srt)" in readme
    assert "broken.mp3" not in readme
    assert "Not included" not in readme


def test_jobs_still_waiting_or_running_are_named_in_the_readme(client, runner):
    run_job(runner, "done.mp3", files=[("done.txt", b"done")])
    gate = threading.Event()
    running = run_job(runner, "long.mp3", gate=gate)
    try:
        wait_for(lambda: running.state is JobState.RUNNING)
        _, archive = fetch_zip(client)
        readme = archive.read(outputs.README_NAME).decode()
        assert "long.mp3 (Transcription): still running." in readme
        assert not any("long.mp3" in name for name in archive.namelist())
    finally:
        gate.set()
        wait_for(lambda: not running.active)


def test_downloads_are_brought_up_to_date_before_they_are_packed(
    client, runner
):
    holder = {}

    def prepare():
        holder["path"].write_text("corrected\n", encoding="utf-8")

    def work(context):
        path = context.outputs / "transcript.txt"
        path.write_text("first\n", encoding="utf-8")
        holder["path"] = path
        context.offer(
            Download("transcript.txt", "Text", path=path, prepare=prepare)
        )

    job = runner.create(title="talk.mp3", page="transcription")
    runner.submit(job, work)
    wait_for(lambda: not job.active)

    _, archive = fetch_zip(client)
    packed = archive.read("01 Transcription - talk.mp3/transcript.txt")
    assert packed == b"corrected\n"


def test_a_file_that_cannot_be_packed_is_named_and_the_rest_kept(
    client, runner, tmp_path
):
    run_job(
        runner,
        "scan.pdf",
        page="ocr",
        files=[("scan.txt", b"text")],
        extra=[Download("gone.md", "Markdown", path=tmp_path / "gone.md")],
    )
    _, archive = fetch_zip(client)
    assert "01 OCR - scan.pdf/scan.txt" in archive.namelist()
    readme = archive.read(outputs.README_NAME).decode()
    assert "gone.md of scan.pdf (OCR): could not be packed." in readme


def test_the_zip_is_deleted_once_sent(client, runner, workspace):
    run_job(runner, "interview.mp3", files=[("interview.srt", b"1\n")])
    fetch_zip(client)
    area = workspace.root / outputs.WORKSPACE_AREA
    assert not area.exists() or not any(area.iterdir())


def test_the_outputs_need_a_login(anonymous):
    response = anonymous.get(f"{BASE}/outputs")
    assert response.status_code == 303
    assert response.headers["location"].startswith(f"{BASE}/login")


def test_the_event_stream_makes_the_outputs_ready(client, runner):
    submit_demo(client, seconds=1)
    events = read_events(client)
    updates = "".join(data for name, data in events if name == "update")
    assert f'id="session-outputs" href="{BASE}/outputs" download' in updates


def test_the_warning_is_on_the_page_when_the_session_end_is_known(
    client, runner
):
    assert 'id="session-warning"' not in client.get(f"{BASE}/").text

    settings = WebSettings(
        token=PASSWORD, base_path=BASE, session_end=time.time() + 600
    )
    timed = TestClient(
        create_app(settings, runner=runner),
        base_url="https://testserver",
        follow_redirects=False,
    )
    timed.post(f"{BASE}/login", data={"password": PASSWORD})
    page = timed.get(f"{BASE}/").text
    assert '<template id="session-warning">' in page
    assert "data-session-warning" in page
    assert f'href="{BASE}/outputs" download' in page


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("interview.mp3", "interview.mp3"),
        ('a/b\\c:d*e?f"g<h>i|j.txt', "a_b_c_d_e_f_g_h_i_j.txt"),
        ("  two   spaces\tand tab . ", "two spaces and tab"),
        ("...", "_"),
        ("x" * 100 + ".srt", "x" * 76 + ".srt"),
        ("y" * 100, "y" * 80),
    ],
)
def test_names_in_the_zip_work_everywhere(text, name):
    assert outputs.safe_name(text) == name


def test_names_in_a_folder_are_numbered_when_taken():
    taken = set()
    assert outputs.unique_name("notes.txt", taken) == "notes.txt"
    assert outputs.unique_name("Notes.txt", taken) == "Notes (2).txt"
    assert outputs.unique_name("notes.txt", taken) == "notes (3).txt"
    assert outputs.unique_name("README", taken) == "README"
    assert outputs.unique_name("readme", taken) == "readme (2)"
