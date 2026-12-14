"""The launcher and the Open OnDemand files that start a session.

``template/script.sh.erb`` starts the web UI through the launcher
(``textlab.ui.launch``). The *Connect* button (``view.html.erb``) posts the
session password, which ``template/before.sh.erb`` makes, to the web UI's
login.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from textlab.ui import launch

REPO = Path(__file__).resolve().parents[1]
TEMPLATE = REPO / "template"


# ---------------------------------------------------------------------------
# The launcher
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["", "web", " Web "])
def test_the_web_ui_may_be_named_or_not(value):
    # The site configuration keeps TEXT_LAB_UI=web while Open OnDemand files
    # that read it are deployed.
    launch.check_interface({"TEXT_LAB_UI": value})
    launch.check_interface({})


@pytest.mark.parametrize("value", ["streamlit", "gradio"])
def test_any_other_interface_is_refused(value):
    with pytest.raises(launch.LaunchError, match="only the web UI"):
        launch.check_interface({"TEXT_LAB_UI": value})


def test_main_serves_the_web_ui(monkeypatch, tmp_path):
    import textlab.ui.web.server as server

    served, logs = [], []
    monkeypatch.setenv("TEXT_LAB_UI", "web")
    monkeypatch.setattr(launch, "redirect_output", logs.append)
    monkeypatch.setattr(
        server, "serve", lambda **options: served.append(options)
    )
    status = launch.main(
        ["--port", "4000", "--base-path", "/node/n/4000/", "--public-host",
         "portal", "--log-dir", str(tmp_path)]
    )  # fmt: skip
    assert status == 0
    assert logs == [tmp_path / "textlab.log"]
    assert served == [
        {
            "port": 4000,
            "base_path": "/node/n/4000/",
            "public_host": "portal",
            "upload_limit": 10_000_000_000,
        }
    ]


def test_main_serves_the_web_ui_without_text_lab_ui(monkeypatch):
    import textlab.ui.web.server as server

    served = []
    monkeypatch.delenv("TEXT_LAB_UI", raising=False)
    monkeypatch.setattr(
        server, "serve", lambda **options: served.append(options)
    )
    assert launch.main(["--port", "4000"]) == 0
    assert served[0]["port"] == 4000


def test_main_reports_a_request_for_streamlit(monkeypatch, capsys):
    import textlab.ui.web.server as server

    monkeypatch.setenv("TEXT_LAB_UI", "streamlit")
    monkeypatch.setattr(
        server, "serve", lambda **options: pytest.fail("must not serve")
    )
    assert launch.main(["--port", "4000"]) == 2
    error = capsys.readouterr().err
    assert "TEXT_LAB_UI" in error
    assert "Streamlit app was removed" in error


def test_the_log_takes_the_output_of_the_process(tmp_path):
    log = tmp_path / "textlab.log"
    code = (
        "import sys; from pathlib import Path; from textlab.ui import launch;"
        f"launch.redirect_output(Path({str(log)!r}));"
        "print('to the log'); print('errors too', file=sys.stderr)"
    )
    # Unbuffered, as the launch script runs it (python -u).
    subprocess.run(
        [sys.executable, "-u", "-c", code], check=True, cwd=REPO / "src"
    )
    assert log.read_text().splitlines() == ["to the log", "errors too"]
    assert log.stat().st_mode & 0o077 == 0


# ---------------------------------------------------------------------------
# The Open OnDemand files
# ---------------------------------------------------------------------------


def test_the_launch_script_starts_the_launcher():
    script = (TEMPLATE / "script.sh.erb").read_text()
    assert 'source "$SCRIPT_DIR/config.sh"' in script
    assert "-m textlab.ui.launch" in script
    for option in ("--port", "--base-path", "--public-host", "--log-dir"):
        assert option in script


def test_the_launch_script_starts_nothing_else():
    script = (TEMPLATE / "script.sh.erb").read_text().lower()
    assert "streamlit" not in script
    assert "text_lab_ui" not in script


def test_a_release_without_the_launcher_is_refused():
    script = (TEMPLATE / "script.sh.erb").read_text()
    assert re.search(
        r'if \[\[ ! -f "\$TEXT_LAB_SRC/textlab/ui/launch.py" \]\]; then\n'
        r"(.*\n)*?\s*exit 1\n",
        script,
    )
    assert script.index("textlab/ui/launch.py") < script.index(
        "apptainer exec"
    )


def test_the_connect_button_posts_the_password_to_the_login():
    view = (REPO / "view.html.erb").read_text()
    assert 'action="/node/<%= host %>/<%= port %>/login" method="post"' in view
    assert (
        '<input type="hidden" name="password" value="<%= password %>">' in view
    )
    assert "<% if" not in view
    assert "text_lab_ui" not in view


def test_no_connection_parameter_is_passed_but_the_defaults():
    submit = (REPO / "submit.yml.erb").read_text()
    assert "conn_params" not in submit
    assert "text_lab_ui" not in (TEMPLATE / "before.sh.erb").read_text()


def test_before_script_sets_the_port_path_and_password(tmp_path):
    folder = tmp_path / "job"
    folder.mkdir()
    (folder / "before.sh").write_text((TEMPLATE / "before.sh.erb").read_text())
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("TEXT_LAB_", "SERVER_", "TOKEN"))
    }
    result = subprocess.run(
        ["bash", "-c", 'find_port() { echo 4000; }; host=node; '
         'source ./before.sh; echo "$SERVER_PORT|$SERVER_BASEURLPATH|'
         '$([[ "$TOKEN" == "$password" ]] && echo same)"'],
        cwd=folder, env=environment, capture_output=True, text=True,
        check=True,
    )  # fmt: skip
    assert result.stdout.strip().splitlines()[-1] == (
        "4000|/node/node/4000/|same"
    )
