# Web UI migration plan

!!! note "Status"
    Done. The plan was agreed on 26 November 2026. Phases 0 to 3 (spike,
    foundation, pilot, every page) were built on one branch and each page
    tried in the sandbox by 27 November. Phase 4, the switch, ended on
    1 December 2026: users work in the web UI. Phase 5 removed the
    Streamlit app after one release as a fallback. The page records how
    the migration went.

Text Lab's user interface moved from Streamlit to a web UI built with
[FastAPI](https://fastapi.tiangolo.com/), Jinja2 templates and
[HTMX](https://htmx.org/), with a fresh, modern and responsive design. The
backend (`features/`, `common/`) stays as it is: since version 3.0.0 every
page calls only its feature's `service.py`, and the new pages do the same.

## Why

- **Long runs tie up the page.** A Streamlit page runs a transcription or
  an OCR batch inside the page script: the tab has to stay open until the
  run ends, and reloading the page loses its result.
- **Two runs can break each other.** Starting a feature releases the GPU
  for it (`gpu_manager.prepare_gpu`), which stops the GPU workers of other
  features, including a run still going in another browser tab.
- **Every click reruns the page script**, which makes pages slow and their
  state fragile (session-state keys, `st.rerun`).
- **The look is Streamlit's.** Layout, components and behaviour on small
  screens can hardly be changed beyond what Streamlit offers.
- **Pages cannot be tested.** Tests can only read the page sources; the
  routes of a web app can be called and checked with FastAPI's test client.

## Decisions

| Question | Decision | Reason |
|---|---|---|
| How users switch | **At once**, when every page exists in the new UI. Streamlit stays selectable for one release as a rollback, then it is removed | A fresh design next to Streamlit pages would feel like two apps, and keeping two UIs doubles every UI change |
| How it is built | **Page by page on one local branch** (`feat/web-ui`), committed per phase or page, merged into `main` once every page exists; then one release and one HPC redeploy | One developer, no reviewers to wait for; production is stable and `main` sees no changes meanwhile (should a fix land on `main`, merge it into the branch) |
| Design | **Fresh**: modern, responsive, easy to use, accessible | |
| Long runs | **Background jobs**, one GPU job at a time, results kept for the session | Users can leave or reload a page, and runs can no longer take the GPU from each other |
| First pages | **Home and Transcription** | Transcription has the cleanest service: a worker process, progress reports and cancelling |

Considered and rejected:

- **Both UIs in one server.** Streamlit 1.61's `st.App` can mount other
  routes, so FastAPI pages could replace Streamlit pages one at a time. That
  only helps a page-by-page switch, which mixes two designs.
- **Streamlit as a permanent second option**: two UIs to keep working for
  every change.

During the migration the Streamlit pages get bug fixes only. New behaviour
goes into the services, where both UIs use it, or into the new pages.

## Architecture

```
src/textlab/ui/
├── launch.py          # starts the web UI (until phase 5: the UI TEXT_LAB_UI named)
└── web/
    ├── app.py         # app factory: routes, middleware, static files
    ├── auth.py        # login with the session password, cookie, CSRF
    ├── jobs.py        # job queue, progress, cancelling, SSE
    ├── uploads.py     # streams uploads into the job workspace
    ├── render.py      # templates, icons, links from the base path
    ├── settings.py    # the server's settings
    ├── server.py      # uvicorn, started by the launcher
    ├── pages/         # one module per page: its routes; the navigation
    ├── templates/     # Jinja2: base layout, components, one folder per page
    ├── static/
    │   ├── css/       # tokens, layout; components/ shared, pages/ one per page
    │   ├── js/        # core/, components/, pages/ (live updates, forms), theme.js
    │   └── vendor/    # htmx, icons, later plotly.js (pinned)
    ├── tests/
    └── README.md      # how a page is built
```

### How a page works

1. `GET /transcription` returns the whole page: the base layout
   (navigation, header, job indicator) around the page's template.
   Following a link loads a whole page; the browser fetches the pages of
   the navigation ahead while the pointer rests on their links
   (speculation rules) and fades from page to page (view transitions);
   see "Moving between pages" in `ui/web/README.md`.
2. The form is sent with HTMX (`hx-post`, multipart). The route checks the
   options, streams the upload into the workspace, submits a job and returns
   a job card for the page's result area.
3. The page follows its jobs over server-sent events (SSE), in one stream
   for all of them (`/events?page=<id>`; [phase 0](#phase-0-results) shows
   why). `static/js/components/jobs.js` opens it while one of the session's jobs waits
   or runs, and closes it when the server says that none does. Each event
   carries the changed job cards and the job indicator as out-of-band
   fragments; the card of a finished job holds its result.
4. Downloads are plain links (`/jobs/<id>/files/<name>`).

Rules, checked by tests (`ui/web/tests/test_rules.py`):

- A page module imports only the features' `service` modules, and uses
  only the names they export in `__all__`. What a page needs beyond that
  goes into the service.
- No processing in routes or templates.
- No inline scripts: JavaScript lives in files under `static/`.

### Server

- uvicorn with one worker process: logins, jobs and results live in
  memory, and each Open OnDemand session has one user.
- Routes that call services are plain `def` functions, which FastAPI runs
  in a thread pool. The heavy work already runs in worker processes or in
  Ollama.

## Design

- **A design system in plain CSS**, typographic rather than boxy: ink on
  paper, structure from rules and a grid instead of cards and shadows,
  the red of the Text Lab logo as the one accent. IBM Plex Sans carries
  the text (condensed for titles) and IBM Plex Mono the labels, numbers,
  times and file names; both are vendored (SIL Open Font License), so no
  fonts are loaded from elsewhere. Custom properties for colours, type,
  spacing; light and dark themes that follow the system setting, with a
  switch. The first draft used system fonts and rounded cards, and looked
  like every other web app; the second (27 November 2026) gave the UI a
  character of its own.
- **Responsive layout**: the navigation is a numbered index of the tools,
  grouped by what they work on (audio, documents, text, data), on the
  left on wide screens and behind a menu button on narrow ones. A status
  bar on top shows when the session ends (Slurm's `SLURM_JOB_END_TIME`),
  a download of the session's outputs (the files of all finished jobs as
  one ZIP, with a warning in the session's last ten minutes), the jobs,
  the theme and signing out. Text keeps a readable width; pages
  work from a phone to a wide monitor.
- **Shared components**: page masthead, forms as sheets of numbered
  steps, file drop zone (drag and drop, the chosen files with their
  sizes), options with their explanations, job records with status and
  progress (current step, elapsed time, cancel), result tabs, file
  listings for downloads, notices (information, warning, error with
  details for support), "Models used" lists, job indicator.
- **Icons**: few, from a vendored open-source SVG set (Lucide, ISC
  licence), for arrows, downloads, playing and closing. No emojis.
- **Accessibility**: WCAG 2.1 AA contrast, everything usable with the
  keyboard, visible focus, labelled fields, progress announced to screen
  readers, reduced motion respected.
- **No build step and no CDN.** htmx 2.0.11 (the current release on npm,
  where htmx 4 is tagged `next`, not `latest`), the Lucide icons (1.71.0,
  only those used), the IBM Plex fonts (5.3.0) and later plotly.js are
  vendored in `static/vendor/`.
  Each is pinned and checked against the registry's checksum, with its
  version, source and licence in `static/vendor/README.md`. Browsers fetch
  nothing from outside the cluster. htmx's SSE extension is not used: the
  page's one stream opens and closes with the session's active jobs, which
  a few lines of `static/js/components/jobs.js` handle.
- **Mockups first.** Static mockups of Home and Transcription are agreed
  before the pilot pages are built.

## Jobs and the GPU

- **A job is one run**: a recording or a ZIP batch to transcribe, a
  document or a batch to read, a topic model to fit. A page submits it and
  shows its progress; the user can leave the page or reload it and find the
  result again.
- **One GPU job at a time.** Further jobs wait in order, and their card
  says so ("waiting, 1 job ahead"). The runner calls
  `gpu_manager.prepare_gpu(<feature>)` when a job starts, not when it is
  submitted, so a waiting job never stops a running one.
- **Short GPU requests** (a chat message, the translation editor, a meeting
  summary) also wait for a running job; the page says which job is running
  and offers to cancel it. If this proves too strict, measure whether a
  small LLM fits on the GPU next to a running job. The translation editor
  and Chat run each request as a job that is not listed (`listed=False`)
  and show it in place (their own `card_template`): a request held open
  while a model loads could pass the proxy's timeout, and a job reports
  progress and can be stopped.
- **Progress** comes from the services' `on_progress` callbacks and reaches
  the page over SSE, in the page's one event stream, which is open only
  while one of its jobs runs or waits. After a reload, the page reconnects
  to its jobs.
- **Cancelling**: a waiting job is removed; a running one gets its
  service's `cancel` event. Only Transcription and Topic Modeling take
  `cancel` today; the other services get it when their page is built
  (`common.jobs.run_worker` already stops workers).
- **Results** stay in memory in the job, as they stayed in Streamlit's
  session state, until the user removes them or the session ends.
  Uploads are staged in the workspace and removed when the job ends, so
  the privacy promises of the user guide stay true.
- **The job indicator** in the header lists running and waiting jobs and
  recent results, on every page.

## Security

- **Login** with the session password shown on the Open OnDemand dashboard
  (`TOKEN`), compared in constant time, then a signed session cookie
  (itsdangerous): `HttpOnly`, `Secure`, `SameSite=Strict`, limited to the
  session's path (`/node/<host>/<port>/`).
- **The user named by the proxy** (`X-Forwarded-User`) is checked too: a
  request naming another user is refused. The header cannot replace the
  password: the server listens on the node's network so that the proxy
  reaches it, and a direct connection can send any header.
- **Connect without copying the password** (decided in phase 1): for the
  web UI, the dashboard's *Connect* button posts the password to the login
  route; only the session's owner sees the card that holds it. While
  both UIs existed, the card needed to know the interface, which
  `before.sh.erb` read from the configuration and passed as `text_lab_ui`
  (`conn_params`), and Streamlit sessions showed the password to copy.
  A login posted from another origin than the portal is refused.
- **A CSRF token** on every request that changes something (HTMX sends it
  as a header). All Open OnDemand apps share one origin, so the browser
  alone does not keep other pages from sending requests to Text Lab.
- **A Content Security Policy**: scripts only from the app's static files,
  no inline scripts, htmx's `eval` turned off.
- **Uploads**: a size limit (10 GB, as now), safe file names
  (`common.upload_safety`), streamed to the workspace, never held in memory
  whole.
- **Output**: templates escape everything; text from models (Markdown,
  HTML) is shown as text or sanitized (`common.html_safety`).

## Deployment and the switch

- **One HPC redeploy, at the switch.** `template/script.sh.erb` starts
  `python -m textlab.ui.launch` instead of Streamlit. The launcher starts
  the UI that `TEXT_LAB_UI` names (`streamlit` by default, or `web`), with
  today's port, base path and upload limit, so production behaves as
  before, and names its log (`streamlit.log` or `textlab.log`). For
  releases without the launcher the script starts Streamlit directly, so
  rollbacks keep working. The *Connect* change goes into the same
  redeploy; [Deployment](deployment.md#the-launcher-and-the-connect-button)
  lists the files and the order.
- **Sandbox**: `TEXT_LAB_UI=web` in `template/dev.env` shows the new UI.
- **The switch**: the release with the whole UI, the HPC redeploy of its
  Open OnDemand files, then `TEXT_LAB_UI=web` in the live `site.env`.
  Rolling back means setting it back, without another redeploy.
- **Removal**: one release later, the launcher starts only the web UI, and
  Streamlit leaves the image at its next rebuild (`locks/main.txt` and
  `text_lab.def`). The Open OnDemand files lose the Streamlit fallback at
  the next redeploy the HPC team does anyway; until then `site.env` keeps
  `TEXT_LAB_UI=web` for the deployed *Connect* button
  ([Deployment](deployment.md#removing-the-streamlit-fallback-next-redeployment)).

## Phases

| Phase | Content | Done when |
|---|---|---|
| 0. Spike (done) | A minimal FastAPI app in the sandbox, behind the Open OnDemand proxy: base path, login cookie, SSE progress, a 2 GB upload streamed to the workspace, a download | All of it works, or a fallback is chosen (HTMX polling every second instead of SSE) |
| 1. Foundation (done) | The launcher and the redeployment files (deployed at the switch). In `ui/web/`: app factory, login, CSRF, CSP, layout, design system and components, job runner (queue, SSE, cancelling), upload and download helpers, error pages, test harness. Mockups of Home and Transcription | An empty app with login, navigation and a demo job runs in the sandbox, with tests, and the mockups are agreed |
| 2. Pilot (done) | Home and Transcription: a recording or a ZIP batch, language and model, voice activity detection, speaker identification with speaker counts, the audio player with word highlighting, every download | Everything the Streamlit page does works, with tests, and the UI test passes |
| 3. Pages (done) | One commit each, in this order: Meeting Notes, Translation, OCR (one page with a switcher, one commit per tool: Standard (the automatic pipeline), Choose an engine (the legacy engines), then historic handwriting and Hugging Face models together; survey extraction left out), Topic Modeling, Chat, Visualize Data, Knowledge Graph | As in phase 2, with the page's user guide drafted |
| 4. Switch (done) | The branch merged into `main`; the new user guide replaces the old one; a release, the HPC redeploy, `TEXT_LAB_UI=web` in production | Users work in the new UI; Streamlit can still be selected as a rollback |
| 5. Removal (done) | `ui/streamlit/` and its tests are removed; the launcher starts only the web UI; the Open OnDemand files lose the Streamlit fallback (deployed with the next redeploy); Streamlit leaves the image at its next rebuild | One release after the switch, without a rollback |

### What is rebuilt

The Streamlit code that was replaced, about 8,400 lines in all:

| Page | Lines | Notes |
|---|---|---|
| Home | 120 | |
| Transcription | 900 | with the audio player |
| Meeting Notes | 1,270 | transcribes first, then summarizes with citations |
| Translation | 900 | text editor with a model kept loaded, documents |
| OCR | 2,310 | automatic mode, results, review, legacy engines, historic handwriting, Hugging Face models |
| Topic Modeling | 1,060 | charts, editable tables |
| Chat | 520 | streamed answers, documents, charts |
| Visualize Data | 420 | analysis in the background, charts |
| Knowledge Graph | 710 | Grobid, graph view |
| Shared | 200 | login, disclaimer, GPU notices, progress box |



## Testing

- **Page tests** with FastAPI's test client (httpx is in the image), in
  `src/textlab/ui/web/tests/`: every route renders, forms refuse bad input,
  a job runs from submission to download with a fake service, nothing is
  reachable without logging in, and requests without the CSRF token are
  refused.
- **Import rules**: pages use only the feature services; import-linter
  already keeps the backend from importing any UI.
- **Manual checks**: each page lists in this plan what to try in the sandbox, taken
  from the features of the Streamlit page it replaces.
- Browser tests (Playwright) are not planned: the image has no browser.

## Documentation

- The developer guide and the feature READMEs change with each page's
  commit, as usual.
- The user guide describes what production runs. During the migration,
  each new page's guide was written with the page under `docs/next/`,
  which the published site left out (`exclude_docs` in `mkdocs.yml`); the
  guides replaced the user guide at the switch (1 December).

## Risks

| Risk | Mitigation |
|---|---|
| The browser opens at most 6 connections to the proxy at a time (HTTP/1.1), for all its tabs on the site together | One event stream per page, open only while jobs are active; one upload at a time |
| Features are lost on the way | A checklist per page, from the Streamlit page; the switch waits for every page |
| New widgets are needed: editable tables (OCR review, Topic Modeling), charts, streamed chat, the graph view, the audio player | HTML tables with inputs, or a vendored grid library; plotly.js vendored; SSE; pyvis output in a frame; the player's own JavaScript ported |
| Most services cannot be cancelled yet | Added with each page |
| Features change in the Streamlit pages during the migration | Streamlit pages get bug fixes only |

## Out of scope

- The command-line and batch tools (`cli.py`, `deploy/sbatch/`) stay
  placeholders.
- More than one user per server: each Open OnDemand session keeps its own
  app.
- Translating the interface: English only during the migration. German and
  French came later (see "Languages" in `src/textlab/ui/web/README.md`).

