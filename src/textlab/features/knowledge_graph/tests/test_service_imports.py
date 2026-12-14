"""Importing the Knowledge Graph service loads nothing heavy.

The web page imports the service when the app starts, so the graph
libraries and the OpenAI client must wait until a graph is built.
"""

import subprocess
import sys

from textlab.common.jobs import worker_environment


def test_the_service_does_not_import_the_graph_libraries():
    """Opening the page must not load NetworkX, Pyvis or the OpenAI client."""
    code = (
        "import sys\n"
        "import textlab.features.knowledge_graph.service\n"
        "heavy = {'networkx', 'pyvis', 'openai'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=worker_environment(),
    ).stdout
    # Libraries may print warnings first; the answer is the last line.
    assert output.strip().splitlines()[-1] == "[]"
