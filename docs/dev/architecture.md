# Architecture

Text Lab is a web app started by an Open OnDemand job inside an Apptainer
image. Its interface is a web UI built with FastAPI and htmx, which
replaced a Streamlit app on 1 December 2026; the Streamlit app remains as a fallback
(see the [Web UI Plan](web-ui-plan.md)). This
page describes how the code is organized and the rules that keep it
maintainable.

## Layers

The code is split into a backend and user interfaces:

- **Backend** (`textlab.features`, `textlab.common`): the processing logic.
  It takes plain inputs (file paths, bytes, option objects) and returns plain
  results. It never renders anything and never reads Streamlit's session
  state.
- **User interfaces** (`textlab.ui`): the web UI (`textlab.ui.web`) and
  the Streamlit app before it (`textlab.ui.streamlit`), kept as a
  fallback. The pages collect input, call the backend and display
  the result. `textlab.ui.launch` starts the one that `TEXT_LAB_UI` names.

Because the backend does not depend on Streamlit, the same functions serve
both interfaces, and later command-line tools that run as Slurm batch jobs,
without copying any logic.

## Repository layout

The layout of the repository:

```
text_lab/
├── manifest.yml  form.yml  submit.yml.erb  view.html.erb  icon.png
├── template/                  # Open OnDemand job scripts (+ dev.env.example)
├── deploy/
│   ├── site.env               # site configuration (reference copy)
│   ├── container/             # Apptainer definition (text_lab.def, locks/)
│   └── sbatch/                # batch job templates (planned)
├── scripts/                   # developer scripts (test_on_node.sbatch)
├── pyproject.toml             # tool configuration: ruff, pytest, import-linter
├── src/textlab/
│   ├── common/                # shared backend: config, storage, GPU, safety
│   ├── features/              # backend, one package per feature
│   │   ├── transcription/
│   │   ├── meeting_notes/
│   │   ├── ocr/
│   │   ├── handwriting/
│   │   ├── hf_ocr/
│   │   ├── survey/
│   │   ├── translation/
│   │   ├── topic_modeling/
│   │   ├── visualization/
│   │   ├── chat/
│   │   └── knowledge_graph/
│   ├── cli.py                 # `textlab` command (planned)
│   └── ui/
│       ├── launch.py          # starts the interface TEXT_LAB_UI names
│       ├── streamlit/         # Home.py, pages/, components/, assets/
│       └── web/               # web UI: app, auth, jobs, pages/, templates/,
│                              #   static/ (see its README.md)
├── tests/                     # cross-cutting tests only
└── docs/                      # user guide and developer guide
```

## Rules

These rules apply to all code in `src/textlab/`.

1. **The backend never imports a user interface.** Nothing in
   `textlab.features` or `textlab.common` imports `streamlit` or
   `textlab.ui`. An import-linter contract in `pyproject.toml` enforces this
   on every CI run.
2. **Plain inputs and outputs.** Backend functions take paths, bytes and
   option data classes and return result data classes. They do not touch
   session state or display anything.
3. **Progress and cancellation are parameters.** Long-running functions
   accept a progress callback and a cancel event instead of drawing progress
   widgets. Each interface passes its own callback.
4. **Settings come from one place.** Paths, hosts and other site-specific
   values come from the site configuration (`deploy/site.env`) and are read
   through `textlab.common.config`, never hardcoded in feature code. See
   [Deployment](deployment.md).
5. **Files are written through one workspace.** Temporary files go to the
   per-job workspace from `textlab.common.storage`, which is private and
   removed when the session ends, so nothing a user uploads stays behind.
   See [Data handling](data-handling.md).
6. **Heavy work runs in worker subprocesses**, started with
   `python -m <module>`, so a crash or a GPU out-of-memory error does not
   take down the app.
7. **Heavy libraries are imported lazily** (inside functions), so modules can
   be imported and tested without a GPU or the full image.
8. **Pages stay thin.** A page holds layout, widgets, session state and calls
   to the backend; anything else belongs in the backend. Every Streamlit
   page calls `check_token()` and then `render_disclaimer()`
   (`ui/streamlit/components/disclaimer.py`), which shows the disclaimer
   about AI output in the sidebar. In the web UI, the login protects every
   route and the page layout shows the disclaimer
   (`ui/web/README.md`).

Rules 1, 4 and 5 are checked automatically: rule 1 by import-linter, rules 4
and 5 by `tests/test_data_footprint.py`. Rules 3 and 6 have shared modules in
`textlab.common`: `progress` (progress updates and cancellation) and `jobs`
(worker processes). LLM features share `textlab.common.ollama`.
Requests that send long text to Ollama set its context window (`num_ctx`)
to one that holds the prompt and the answer: Ollama's default window is
small, and Ollama drops what does not fit without an error.
`features/meeting_notes/README.md` describes how Meeting Notes sizes it,
`features/chat/README.md` how Chat does.

## Feature packages

Each feature package under `src/textlab/features/` holds:

| File | Purpose |
|---|---|
| `service.py` | The public backend functions the interfaces call |
| `models.py` | Data classes for options and results |
| `worker.py` | Subprocess entry point, for features that run heavy models |
| `cli.py` | Command-line interface for batch jobs (placeholder for now) |
| `README.md` | Developer notes for the feature |
| `tests/` | Tests of this feature |

A feature may split its service into more modules when it grows (OCR has one
adapter per engine, for example), but interfaces only import from
`service.py` and `models.py`. A service re-exports the few other names its
interfaces need and lists them in `__all__`; for Translation and OCR a test
checks that the pages use nothing else.

A feature that uses another feature calls its service: Translation calls
`ocr.service` for scanned PDF pages, and the OCR batch calls
`survey.service` for questionnaires. Survey is built on OCR's result model
and image tools (`ocr.doc_ir`, `ocr.markup_detect`, `ocr.vl_session`) and
imports them directly.

The feature README covers the following; `features/transcription/README.md`
is a complete example:

- **Purpose**: what the feature does, in two or three sentences.
- **Pipeline**: the processing steps, from input to output.
- **Public API**: the functions in `service.py` and their data classes.
- **Files written**: every file or directory the feature creates, and when
  it is removed.
- **Configuration**: environment variables and settings it reads.
- **Tests**: what is covered and which markers the tests use.

## A refactored feature: transcription

Transcription was the first feature refactored and shows how the pieces fit.

```
features/transcription/
├── service.py         # run_transcription(), transcribe_files(), staging
├── models.py          # TranscriptionOptions, Transcript, TranscriptionResult
├── audio.py           # decoding, language detection, VAD
├── formats.py         # exports (CSV, ELAN, SRT, VTT) and readers
├── editing.py         # corrected passages: words timed again, exports rebuilt
├── whisper_models.py  # model choice per language
├── worker.py          # python -m textlab.features.transcription.worker
├── cli.py             # batch command (placeholder)
├── README.md
└── tests/
```

What happens when a user transcribes a recording on the Transcribe page:

1. The page builds `TranscriptionOptions` from its widgets and writes the
   upload to the job workspace with `staged_uploads()`.
2. It calls `run_transcription(files, options, on_progress=status)`, where
   `status` is a `StatusBox` from `ui/streamlit/components/progress.py`.
3. `run_transcription` hands the request to `common.jobs.run_worker`, which
   starts `python -m textlab.features.transcription.worker` with a job
   folder in the workspace, using the interpreter of the image's
   `transcription_backend` environment (WhisperX 3.8, pyannote 4).
4. The worker runs `transcribe_files()`, the WhisperX pipeline, and reports
   progress through a file the parent polls and passes to `status`.
5. The worker writes its result and exits, which releases all GPU memory.
   The page receives a `TranscriptionResult`, the staged files are deleted,
   and the page shows the transcript and the downloads from `formats`.

A batch job would call `transcribe_files()` directly, and a web frontend
would call `run_transcription()` with its own progress callback; neither
needs the Streamlit page.

An exception in a worker reaches the caller as `common.jobs.WorkerError`,
with the worker's traceback in `details` and the exception's class name and
message in `error_type` and `error_message`. A service can turn errors users
can act on back into a plain exception: Topic Modeling re-raises a worker's
`ValueError` (a collection too small to cluster, an unreadable timestamp
column) with its message, and the page shows it without a traceback.

### When a feature runs in the app process: translation

Not every feature uses a worker process. Translation keeps its model loaded
in the Streamlit process between clicks, because the text editor must
answer in a second or two and a worker would reload the model every time.
Its GPU memory is released through `common.gpu_manager` when another
feature needs the GPU. The service is the same kind of API either way:
`translation.service.translate_text()` and `translate_documents()` take
options and an `on_progress` callback, and the page imports nothing else
from the feature. Use a worker when a feature's models are only needed for
one run; keep it in-process when keeping a model loaded is the point.

Visualization is a third case: its analysis runs in a background thread
of the app (`visualization.runs.AnalysisRun`), which the page polls,
because the heavy work is already elsewhere. The models run in the Ollama
server, and the plotting and statistics tools in an MCP server process
started with `python -m` for each run. Chat reuses the same runs for data
questions.

### Workers in another environment: OCR

Some engines need dependencies that conflict with the app's, so the image
has separate conda environments for them (`common/container.py` names
them). Their workers still start with `python -m textlab.features...`, with
that environment's interpreter: `common.jobs.worker_environment(python)`
makes `textlab` importable and puts the environment's programs and
libraries first. Such a worker may use only the standard library and its
own environment's packages, since the app's packages are not installed
there; it may import a `textlab` module only if that module follows the
same limit (the PaddleOCR worker imports `ocr/engines/payloads.py`, and a
test checks both). The OCR feature has two such workers: PaddleOCR-VL for
the automatic pipeline, which stays running for a whole batch
(`ocr.vl_session.VLWorkerSession`) because loading its weights takes longer
than recognizing a short document, and PaddleOCR 2 for manual engine
selection (`ocr.engines.paddle_ocr`). Historic Handwriting runs its line
detection the same way, with kraken in the `kraken_backend` environment
(`handwriting.detect_worker`, started through `common.jobs`, which imports
only the standard library), and its recognition in a second worker in the
app's environment (`handwriting.worker`). The Hugging Face OCR models tool
runs its worker in the `hf_ocr_backend` environment (`hf_ocr.worker`), and
Transcription in `transcription_backend`.

### A large page

A page too large for one file keeps the Streamlit script in `pages/` and
moves its parts to a package of the same name in `ui/streamlit/`: the OCR
page has `ui/streamlit/ocr/` with the result tabs, the response review and
its session state. These modules are UI code like the page itself. The OCR
page also hosts two more features: expanders below the legacy engines
draw historic handwriting from `ui/streamlit/handwriting/` and the
Hugging Face OCR models tool from `ui/streamlit/hf_ocr/`, packages of
their own because they use `features/handwriting/` and `features/hf_ocr/`
rather than the OCR feature. The page helpers both tools need (PDF
rendering, ZIP in and out) are in `common/pages.py`.

## Migration status

All code now lives in `src/textlab/`; the old `src/core/`, `src/pages/` and
`src/tools/` folders are gone. "Moved" means the modules sit in their feature
package with only import and path updates: the page still holds backend
logic, and the module names are still the old ones. "Refactored" means the
feature follows the rules above. Every feature is now refactored.

| Feature | Backend | Page | Status |
|---|---|---|---|
| Transcription | `features/transcription/` | `Transcribe.py` | Refactored |
| Meeting Notes | `features/meeting_notes/` | `Meeting_Notes_Generator.py` | Refactored |
| OCR | `features/ocr/` | `OCR.py` | Refactored |
| Historic Handwriting | `features/handwriting/` | part of `OCR.py` (expander below the legacy engines; `ui/streamlit/handwriting/`) | New, follows the rules |
| Hugging Face OCR models | `features/hf_ocr/` | part of `OCR.py` (expander below historic handwriting; `ui/streamlit/hf_ocr/`) | New, follows the rules |
| Survey | `features/survey/` | part of `OCR.py` (partly hidden) | Refactored |
| Translation | `features/translation/` | `Translate.py` | Refactored |
| Topic Modeling | `features/topic_modeling/` | `Topic_Modeling.py` | Refactored |
| Visualization | `features/visualization/` | `Visualize_Data.py` | Refactored |
| Chat | `features/chat/` | `Chat.py` | Refactored |
| Knowledge Graph | `features/knowledge_graph/` | `Knowledge_Graph.py` | Refactored |

Backend paths are relative to `src/textlab/`, pages to
`src/textlab/ui/streamlit/pages/`. Shared code (settings, workspace, worker
processes, progress, Ollama, GPU management, upload and HTML safety, model
and language configuration, the files a result writes for an interface) is
in `src/textlab/common/`.

Known issues:

- The home page still names the University of Bern and UBELIX in its text
  (allow-listed in `tests/test_data_footprint.py`).
- A few emojis remain in the login check (`auth.py`), which is not
  refactored yet; functional symbols such as the checkbox glyphs in
  `markup_detect` stay.

Code not refactored yet (`Home.py`, `auth.py` and a few modules in
`common/`) is excluded from ruff (`extend-exclude` in `pyproject.toml`);
refactoring a module removes its entry.
