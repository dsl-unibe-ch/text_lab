"""Texts of the tools' services that the pages show, marked for translation.

The services do not know the web UI's languages: they name their engines'
strengths, their downloads and their charts in English. The pages show
these with the filter ``translated``, which finds the translations listed
here; a text missing here is shown in English. ``test_languages.py``
compares the lists with the services.

What a tool reports while it works, its remarks and why it failed are not
listed: they stay in English.
"""

from __future__ import annotations

from textlab.ui.web.i18n import N_

#: Meeting Notes: the summary types (``SUMMARY_MODES``).
SUMMARY_TYPES = (
    N_("General Summary"),
    N_("Main topics, key points and conclusions."),
    N_("Meeting Notes"),
    N_("Decisions, action items, topics and participants."),
    N_("Interview Summary"),
    N_("Main themes, key statements and quotes."),
    N_("Academic Abstract"),
    N_("Research question, methods, findings, conclusions."),
    N_("Lecture Notes"),
    N_("Key concepts, definitions and examples."),
)

#: OCR: what the engines are good at and can be asked to read
#: (``ENGINES``).
OCR_ENGINES = (
    N_("Quick. Printed text, photos and signs; no tables."),
    N_("Printed text, also in several columns or skewed."),
    N_("Scientific papers to Markdown, mostly in English."),
    N_("Complex layouts. Reads text, tables or figures."),
    N_("Text Recognition"),
    N_("Table Recognition"),
    N_("Figure Recognition"),
)

#: OCR: the states of a check box, with a capital.
CHECK_BOX_STATES = (N_("Checked"), N_("Unchecked"), N_("Uncertain"))

#: Translation: what the engines are good at (``BACKENDS``).
TRANSLATION_ENGINES = (
    N_("Fast, for 200 languages. A good start."),
    N_("Better, but slower. Needs a GPU with much memory."),
    N_("For languages with little written text online."),
    N_("Small and fast. Not every language pair has a model."),
    N_("Good with dialects, formal or informal. Slower."),
)

#: Translation: how formal to write (``FORMALITY_CHOICES``), with a
#: capital.
FORMALITY = (N_("Default"), N_("Formal"), N_("Informal"))

#: Topic Modeling: the algorithms (``Algorithm``), Top2Vec's embeddings
#: (``TOP2VEC_BACKEND_LABELS``) and the quality scores.
TOPIC_MODELING = (
    N_("BERTopic (Transformer Embeddings)"),
    N_("Groups documents by meaning. Suits most collections."),
    N_("Top2Vec (Joint Semantic Embeddings)"),
    N_("Finds where documents gather. For larger collections."),
    N_("Latent Dirichlet Allocation (LDA)"),
    N_("The classic word count model. You set the topic number."),
    N_("Transformer (Pre-trained)"),
    N_("Doc2Vec (Train from scratch)"),
)
TOPIC_SCORES = (
    N_("Topic Diversity"),
    N_("Coherence (C_v)"),
    N_("Coherence (C_npmi)"),
    N_("Coherence (U_mass)"),
    N_("LDA Perplexity"),
    N_("Topic Stability"),
)

#: The data agents' charts and statistics (``tool_label``).
ANALYSES = (
    N_("Interactive Histogram"),
    N_("Interactive Scatter Plot"),
    N_("Interactive Box Plot"),
    N_("Interactive Line Plot"),
    N_("Interactive Bar Chart"),
    N_("Interactive Scatter Matrix"),
    N_("Interactive Correlation Heatmap"),
    N_("Custom Interactive Chart"),
    N_("Static Histogram"),
    N_("Static Scatter Plot"),
    N_("Static Box Plot"),
    N_("Static Line Plot"),
    N_("Static Bar Chart"),
    N_("Static Pair Plot"),
    N_("Static Correlation Heatmap"),
    N_("Custom Static Chart"),
    N_("Word Cloud"),
    N_("Correlation Analysis"),
    N_("Group Comparison"),
    N_("Association Test (Chi-square / Fisher)"),
    N_("Logistic Regression"),
    N_("Linear Regression (OLS)"),
    N_("Feature Correlation Ranking"),
)
NO_R_CODE = N_(
    "R code is not available for plots made from custom Python code."
)

#: Visualize Data: the kinds of column, what is said of their values and
#: of a file that cannot be read (``preview_table``), and the requests
#: suggested (``example_requests``).
COLUMN_KINDS = (
    N_("number"),
    N_("date"),
    N_("category"),
    N_("text"),
    N_("nested"),
)
COLUMN_VALUES = (
    N_("lists or objects"),
    N_("%(least)s to %(most)s, mean %(mean)s"),
    N_("%(first)s to %(last)s"),
    N_("%(count)s characters on average"),
)
PREVIEW_PROBLEMS = (
    N_(
        "%(name)s could not be read as a table. Check that it is a CSV, TSV, "
        "Excel or JSON file with the column names in its first row."
    ),
    N_(
        "%(name)s holds no data: it needs column names in its first row and "
        "at least one row of values."
    ),
)
EXAMPLE_REQUESTS = (
    N_("Plot the distribution of %(first)s."),
    N_(
        "Is %(first)s different between the groups of %(second)s? Run a test "
        "and show box plots."
    ),
    N_(
        "How are %(first)s and %(second)s related? Show a scatter plot and "
        "test the correlation."
    ),
    N_("Is %(first)s associated with %(second)s?"),
    N_("Make a word cloud of %(first)s."),
)

#: The downloads the services save (``OutputFolder.write``).
DOWNLOADS = (
    N_("Everything"),
    N_("Everything, with PAGE XML"),
    N_("Everything, with the interactive charts"),
    N_("Plain text"),
    N_("Markdown with figures"),
    N_("Searchable PDF"),
    N_("JSON with boxes"),
    N_("JSON, per page"),
    N_("JSON, with the model and prompt"),
    N_("OlmOCR's record, JSON Lines"),
    N_("Table, CSV"),
    N_("Tables, CSV"),
    N_("Documents with their topic, CSV"),
    N_("Topics and keywords, CSV"),
    N_("Settings and scores"),
    N_("Report with charts and code"),
    N_("Charts, code and report"),
)
