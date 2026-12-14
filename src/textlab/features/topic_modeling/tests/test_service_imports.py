"""Importing the Topic Modeling service loads nothing heavy.

The web page imports the service when the app starts, so the modeling
libraries must wait until a model is trained.
"""

import subprocess
import sys

from textlab.common.jobs import worker_environment


def test_the_service_does_not_import_the_modeling_libraries():
    """Opening the page must not load BERTopic, Top2Vec, gensim or spaCy."""
    code = (
        "import sys\n"
        "import textlab.features.topic_modeling.service\n"
        "heavy = {'bertopic', 'top2vec', 'gensim', 'spacy', 'nltk', 'umap'}\n"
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
