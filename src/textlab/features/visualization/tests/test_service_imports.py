"""Importing the Visualize Data and Chat services loads no agent code.

The web pages import the services when the app starts, so the agents and
the MCP server must wait until an analysis runs.
"""

import subprocess
import sys

from textlab.common.jobs import worker_environment


def test_the_services_do_not_load_the_agents():
    """Opening Visualize Data or Chat must not import the agent or MCP."""
    code = (
        "import sys\n"
        "import textlab.features.visualization.service\n"
        "import textlab.features.chat.service\n"
        "heavy = {'mcp', 'textlab.features.visualization.viz_agent'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=worker_environment(),
    ).stdout
    # Libraries may print warnings first (PyMuPDF does when imported as
    # fitz); the answer is the last line.
    assert output.strip().splitlines()[-1] == "[]"
