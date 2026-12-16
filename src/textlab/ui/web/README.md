# Web UI

Text Lab's web UI: [FastAPI](https://fastapi.tiangolo.com/), Jinja2
templates and [htmx](https://htmx.org/). It replaced the Streamlit app,
which has been removed (see `docs/dev/web-ui-plan.md`).

## Running it

In a sandbox app, set in `template/dev.env`:

```bash
TEXT_LAB_SRC="$HOME/ondemand/dev/text_lab/src"
```

Launch the sandbox app and press **Connect to Text Lab**: the button posts
the session password, and you are signed in. The server's log is
`textlab.log` in the session's folder.

The launcher (`textlab/ui/launch.py`) starts the server with the session's
port, base path (`/node/<host>/<port>/`) and the portal's host name;
`server.py` runs uvicorn with one process.

## How it is built

| Module | What it does |
|---|---|
| `app.py` | Builds the app: the pages under the base path, security headers, the check of the proxy's user header, the upload limit, error pages |
| `auth.py` | Login with the session password, the session cookie, CSRF tokens; `LoggedIn`, `Checked` and `protected_router()` for routes |
| `jobs.py` | The job runner (one job at a time, GPU release at start, cancelling), job cards, downloads, the event stream |
| `outputs.py` | The session's outputs: the files of every finished job as one ZIP (`/outputs`), offered in the status bar |
| `uploads.py` | Reading forms with files, checking them, saving them into a job |
| `render.py` | Templates, icons, links from the base path, number formats, Markdown from models (`markdown()`, also a template filter: raw HTML escaped, no images) |
| `i18n.py`, `language.py`, `service_texts.py`, `locales/` | The languages of the UI, the route behind the language menu, the services' texts that pages show, the translations (see [Languages](#languages)) |
| `settings.py` | The server's settings (`TOKEN`, `USER`, `SLURM_JOB_END_TIME`) |
| `pages/` | One module per page (`home`, `transcription`, `meeting_notes`, `translation`, `ocr` with its tools `ocr_handwriting` and `ocr_huggingface` in modules of their own, `topic_modeling` with its charts in `topic_charts`, `chat`, `visualize_data`, `knowledge_graph`), and `TOOLS`, the navigation |
| `templates/` | `base.html` (layout), `components/macros.html`, `components/player.html` (the audio player) and `components/analysis.html` (the data agents' charts and statistics), `jobs/`, one folder per page (`pages/` for Home, `transcription/`, `meeting_notes/`, `translation/`, `ocr/`, `topic_modeling/`, `chat/`, `visualize_data/`, `knowledge_graph/`) |
| `static/` | `css/` (`fonts.css`, `tokens.css`, `layout.css`, `utilities.css`, `components/` shared by the pages, `pages/` one per page; see [Style sheets](#style-sheets)), `js/` (`core/`, `components/` shared by the pages, `pages/` one per page, `theme.js`; see [Scripts](#scripts)), `speculation-rules.json` (see [Moving between pages](#moving-between-pages)), `vendor/` (htmx, IBM Plex fonts, Lucide icons; see its README) |

### Links

The proxy serves the app under the session's path, and passes requests on
with the node's own host and scheme. Build every link from `root` (in
templates `{{ root }}/...`, in Python `render.root(request)`), never with
`request.url_for`. Static files go through `static('css/x.css')`, which adds
a version so browsers can cache them.

### Moving between pages

The links of the navigation load whole pages; there is no client-side
routing. Two things make that quick:

- Every page names `static/speculation-rules.json` in its
  `Speculation-Rules` header (`Renderer.response`). The rules let
  Chromium browsers fetch a page of the navigation (`.index__link`) while
  the pointer rests on its link, so the click finds it loaded. Browsers
  without speculation rules ignore the header. A page's `GET` must
  therefore change nothing the user would notice if they never open it.
  Chat's comes closest: it starts a conversation if there is none, which is
  what opening the page does anyway.
- `layout.css` turns on cross-document view transitions: the old page
  fades into the new one instead of an empty window, while the index and
  the status bar stay in place. Browsers without them, and users who ask
  for reduced motion, get a plain page load.

### Languages

The UI is written in English and shown in English, German or French.
`i18n.LanguageChoice`, around the whole app, sets the language of each
request: the one chosen in the language menu (the cookie
`textlab_language`, kept for a year and for every session), else the first
one the browser asks for, else English. Pages are rendered in that
language on the server, so no page waits for its texts.

The English text is the key of its translation in
`locales/<language>.json`; a text without one is shown in English. Mark
every text a user reads:

| Where | How |
|---|---|
| Template, text | `{% trans %}Your jobs{% endtrans %}`; with values `{% trans count=n %}{{ count }} job{% pluralize %}{{ count }} jobs{% endtrans %}` |
| Template, attribute or argument | `{{ _("Dismiss") }}`, `{{ _("Play from %(time)s", time=t) }}` |
| Python, in a request | `_("%(name)s holds no passages.", name=name)`, `ngettext(...)`; never an f-string |
| Python, constants and what a job keeps (a download's label) | `N_("Subtitles")`, shown with the filter `translated`; plurals `ngettext_noop(one, many)` |
| A service's text that a page shows (an engine's description) | the same text as `N_("...")` in `service_texts.py`, shown with the filter `translated` |
| Names of languages | the filter `language_label`; `i18n.named_languages` for a list to choose from, sorted by the translated names |
| Script | `TextLab.t("Uploading: {done} of {total}", {done: ..., total: ...})` |

Then bring the files up to date and fill in the empty entries:

```bash
python scripts/ui_messages.py --update
```

`tests/test_languages.py` fails while a text is missing or no longer used,
or a translation lost a place (`%(name)s`) or a tag. German is written
with "ss", as in Switzerland, and both languages address users formally.

- Jobs work in threads without a request, where the language is always
  English. What the tools report (progress, notes, reasons of a failure)
  stays English, and so do exports, logs and prompts.
- Do not call `_()` at the top level of a file of macros: it is worked out
  once, for the first request's language. Inside a macro it is fine.
- Services do not know the UI's languages. Their labels that a page shows
  are repeated in `service_texts.py`; a test compares the two, so a changed
  or new label is not left in English unnoticed. A service that puts values
  into a text for a page takes a function for it
  (`preview_table(..., say=_)`).
- Translated texts go into attributes as they are: no straight quotes or
  apostrophes in a translation (use „…“, « … » and ’), and no `%` but that
  of a place. Give a percentage as a value.
- An `<option>` whose text is translated needs a `value`, or the form sends
  the translation.
- The translations were made by a machine. A note says so on the first
  page shown in a language, until it is dismissed
  (`js/components/language.js`, kept in `localStorage`); the language menu
  and the login page always say it. Once a native speaker has checked a
  language, these can go.

### Login and CSRF

Every route needs a session: use `protected_router()` for a page's router.
Routes that change something take a `Checked` parameter, which also checks
the CSRF token. htmx sends the token with every request (`hx-headers` on
`<body>`); a plain form carries it in a hidden `csrf_token` field. A test
fails if any page route but the login is reachable without a session; the
language menu's route works without one, as the login page has it too.

### Jobs

A page runs a feature as a job, so users can leave the page and runs never
compete for the GPU:

```python
@router.post("/transcription")
async def submit(request: Request, session: Checked) -> HTMLResponse:
    form = await uploads.read_form(request, max_files=1)
    upload = uploads.single_file(form, "file", suffixes=AUDIO_EXTENSIONS)
    runner = runner_of(request)
    job = runner.create(
        title=uploads.display_name(upload),
        page="transcription",
        gpu=gpu_manager.TRANSCRIBE,
        result_template="transcription/result.html",
    )
    try:
        path = await run_in_threadpool(uploads.save, upload, job.inputs)
    except BaseException:
        runner.discard(job)
        raise
    runner.submit(job, partial(transcribe, path, options))
    return HTMLResponse(render_card(request, job))
```

The work gets a `JobContext`: pass `context.report` as the service's
`on_progress` and `context.cancel` as its `cancel`, write files into
`context.outputs` and offer them with `context.offer(Download(...))`. Its
return value is the job's `result`, which the result template shows.
Uploads in `job.inputs` are deleted when the job ends.

The page lists its jobs with `render_card` and sets `page_id`.
`js/components/jobs.js` opens the page's event stream while one of the session's jobs waits or runs
and swaps in the cards and the job indicator as they change (on Home also
its list of jobs). A page whose jobs are named otherwise than by its id
sets `stream_page`: Chat names each reply's job by its conversation
(`chat:<id>`), so the stream sends the cards of the conversation shown
only. A page id `<tool>:<key>` belongs to the page `<tool's path>/<key>`
(`pages.page_path`), so the job indicator and Home link a job there: a
Knowledge Graph project's update (`knowledge_graph:<id>`) links to the
project's page. Short GPU requests outside jobs can use `runner.exclusive()`; the
pages so far make them jobs instead (see below).

Work with two steps on the GPU releases it again between them with
`context.use_gpu(feature, ollama_model)` (Meeting Notes: transcribing,
then summarizing; Topic Modeling: the analysis, then naming the topics).
A job that uses an Ollama model from the start names it in
`runner.create(..., ollama_model=...)`, so the release keeps it loaded.
Output that grows while the work runs, such as a summary, is shown on the
card with `context.preview(text_so_far)`; updates reach the card at most
once a second. The preview can be any object the card template knows
(Chat's `Draft`: thinking, answer, the agents' steps), and
`context.preview(value, every=0.15)` updates more often, for a reply read
as it is written. A ledger record shows a text preview as written so far;
`runner.create(..., preview_template=...)` shows another kind (Visualize
Data's steps of the agents, with `every=0`, each step as it comes).

Every card carries `data-version`, the job's version. When an event
stream opens it sends every card of the page, and `js/components/jobs.js` leaves a card
it has in the same version as it is (`htmx:oobBeforeSwap`), so charts are
not drawn again and players not reset.

Short work without the GPU, which should not wait for an hour-long job,
starts at once beside the queue: `runner.submit(job, work, at_once=True)`
(the review of a transcript).

A short request on the GPU that a page shows in place rather than as a
record, such as a translation in Translation's editor, is a job too, so it
waits its turn and its progress reaches the page over the event stream
(a request held open for minutes could time out at the proxy). Create it
with `listed=False`, which keeps it out of the job indicator and Home, and
`card_template=` for its own card (the editor's output pane); that
template must keep the card's id, `job-<id>`, and `data-job-active` while
the job is active. A route can wait a moment for such a job and answer
with its result, so short requests come back at once. Files a result uses but the card should not
list, such as the recording a player plays, are offered with
`Download(..., listed=False)`; they are fetched from the same link. A
download that may be out of date when it is asked for brings itself up to
date first: `Download(..., prepare=...)` is called before the file is sent
(Transcription packs the ZIP of a corrected transcript again). The files a
card lists are also the job's part of the session's outputs (below), so
list what a user wants to keep and nothing else. A page that
lets the user change a finished result replaces it with
`runner.amend(job, result)`; that does not count as a change of the job,
so event streams do not send its card again (a card replaced from a stream
would stop the recording playing in it). What
the card template needs besides the job goes into
`runner.create(..., page_data={...})`, such as the conversation and the
message a chat reply belongs to (for its Again button). A job whose work
keeps something when cancelled says so on its card with
`page_data={"cancelled": "..."}` (Knowledge Graph: the papers read until
then stay in the project).

### Session outputs

Everything a session made is deleted when its Slurm job ends, so the
status bar offers it all at once: **Download outputs**
(`templates/jobs/outputs_button.html`) fetches `/outputs`
(`outputs.py`), a ZIP with one folder per finished job that lists files
(`Job.has_outputs`), oldest first, named after the tool and the job
(`01 Transcription - interview.mp3`). Each download is brought up to date
(`prepare`) before it is packed. A `README.txt` lists the folders and
what was left out: jobs still waiting or running, and files that could not
be packed (the rest is packed anyway). The ZIP is packed in the
workspace and removed once sent. Until a job has finished with files the
button is shown but cannot be used; it is part of the job indicator's
out-of-band parts, so it becomes ready when the event stream reports the
job done.

In the session's last ten minutes (`SESSION_WARNING_SECONDS` in
`js/components/session.js`, from `SLURM_JOB_END_TIME`) the button turns red
(`.statusbar.is-closing`) and a warning (the template `#session-warning` in
`base.html`) says that the session is about to end, with the download if
there is something to download. Once dismissed it stays away in that tab
(`sessionStorage`, keyed by the base path, which is new for every
session). To see it in a sandbox session, add
`export SLURM_JOB_END_TIME=$(( $(date +%s) + 12 * 60 ))` to
`template/dev.env` for one launch: the UI then counts down to a session
end 12 minutes after the start (Slurm's real limit does not change).

### Chat

Each message is answered by a job of its own (`listed=False`, its card
`chat/answer.html` being the reply in the conversation), as the
translation editor's: it waits while another job holds the GPU and says
which, and the reply reaches the page word by word over the event stream.
**Stop** cancels the job; the service stops the model within a quarter of
a second and the job ends *done*, with what was written. The session's
conversations live in `app.state.chat` (`pages/chat.py`, `ChatStore`),
with their attachments (read once, their text kept in memory) and their
exchanges (message, files, job). A reply's history is built from the
finished replies before it.

The page takes the whole width beside the index (`.main:has(> .chat)`):
the conversation in a column of its own in the middle (`--chat-width`),
the side panel the height of the window against the right edge (below
1280px it slides in behind a button).

`js/pages/chat.js` sends with Enter (Shift+Enter for a new line), grows the message
box, turns Send into Stop while a reply is active, attaches files dropped
anywhere on the page, keeps a thinking or steps box open across updates if
the reader opened it (`details[data-keep-open]`, on any page), adds Copy to
code blocks, and asks for the side panel again when a reply ends. It follows the reply being written: a
`ResizeObserver` on the conversation scrolls to its foot after every
change of its size while a reply is active (and for a few seconds after,
while its charts are drawn), so following does not depend on what changed
the page. Scrolling up (wheel, touch, keys, the scroll bar) stops it;
scrolling back to the foot or sending a message starts it again. The
browser's scroll anchoring is off on the page (`overflow-anchor: none`). When an event stream opens, it sends every card
of the conversation; the page skips cards it has in the same version
(`data-version`, `htmx:oobBeforeSwap`), so finished replies and their
charts are not drawn again. The page leaves out the layout's footer
(`{% block footer %}`) and shows the disclaimer under the message box.

The data agents' charts and statistics are drawn by the macros of
`components/analysis.html`, here and in Visualize Data. Interactive charts
are Plotly figures, offered as the job's files (`chart-<n>.json`, not
listed) and drawn by `js/components/results.js` with the vendored plotly.js (`static/vendor/plotly-3.7.0/`, the strict
bundle, loaded only on a page with such a chart). Its style rules come
from `plotly.css`, linked as `#plotly.js-style-global.no-inline-styles`,
since plotly.js's own `<style>` element would be blocked; see
`static/vendor/README.md`. The charts take the page's colours and type,
also when the theme changes. Static charts are images.

### Visualize Data

The page follows Topic Modeling's form (below, *A file chosen before the
settings*): the table is read as soon as it is chosen, with the agents'
own readers (`service.preview_table`), and its columns come back as a
table to tick, with the type the agents will give each, how full it is,
its distinct values and what they are like; the first rows are in a
second tab. *All* and *None* tick or clear the columns, and a count
follows (`data-check`, `data-check-count` in `js/components/forms.js`). Requests that name
the table's columns (`service.example_requests`) come back out of band
into the request step, as buttons that fill the request box
(`data-fill`). All columns ticked, or none, means the whole table. A new
table replaces the one the form names; a page opened again names none, so
the session keeps the newest three (`MAX_TABLES`) and drops the rest.

Each analysis is a job in the GPU queue (`gpu_manager.LLM`, the model
kept loaded): its work runs the agents in the job's thread
(`service.analyze`), shows each of their steps as it comes (the job's
preview, drawn by `visualize_data/steps.html`, the newest step in view),
and writes the report, the ZIP and the charts into the job's outputs
(`service.save_result`). The result shows what was asked, the summary,
the statistics (open), the charts with their code, and the agents' steps
(folded). Cancelling stops the agents after their current step; nothing
is kept. The model of the last analysis is offered first.

### Knowledge Graph

A project is a folder on the cluster that the steps read and write, so
the page has two levels. `/knowledge-graph` starts a project (an upload or
a folder of PDFs on the cluster, a name, where to save it, the model for
the topics) or finds saved ones in a folder (`/projects-in`) and opens
one; builds are jobs of that page. Each project of the session has a page
of its own, `/knowledge-graph/<id>`, whose jobs (adding papers, extracting
the topics again) are named `knowledge_graph:<id>`; rebuilding the paper
table is quick and runs in the request, refused while a job works on the
project. The session's projects live in `app.state.kg_projects`
(`pages/knowledge_graph.py`, `ProjectStore`): links name a project by a
random id, never by its path. A folder typed in the form is checked as it
is typed (`/papers-folder`: its PDFs counted). Paths must be absolute (or
start with `~`); the server reads and writes what the session's owner can.

A job with the session's model takes the GPU for it (`gpu_manager.LLM`,
the model kept loaded); with GPUStack's it needs no GPU. Its work stages
an upload into the job's inputs (`service.stage_papers`) and calls
`service.build_project`, which starts Grobid, reads the PDFs not read yet,
and extracts the topics; if only the topics fail, the job ends done and
its card says so, as the papers are saved.

The graph is drawn in the browser by vis-network, vendored as the version
Pyvis embeds in the graph pages it writes (`static/vendor/README.md`),
from the nodes, edges and options of `service.draw_graph`; Pyvis's own
page uses inline scripts, which the Content Security Policy blocks, and
stays the download. The graph's options post to `/<id>/graph` a moment
after a change (`hx-trigger="change delay:150ms"`: htmx handles a change
before `js/components/forms.js` enables the options the view's switch shows), which keeps
the last few views (`GRAPHS_KEPT`) under random keys and answers with the
panel; `js/pages/knowledge-graph.js` fetches the view's JSON (`/graphs/<key>.json`), draws it in
the page's type and ink (again when the theme changes), shows the layout's
progress, fits it to the view on request, and in the whole collection
brings out a clicked node's neighbours. The key's colours are those
`graphs.py` draws in, as custom properties of `.graph-key`; a test keeps
them the same.

### Errors

Raise `HTTPException` or `uploads.UploadError` with a message for the user.
For htmx requests the answer is a notice that `js/core/notices.js` puts into the page;
otherwise an error page. Unexpected exceptions are logged with an error id,
which the user sees.

## Rules

Checked by `tests/test_rules.py`:

- Pages import from the features only their `service` modules, and only the
  names those export in `__all__` (also when they read them as
  `service.name`, or under another name such as
  `from textlab.features.transcription import service as transcription`).
- No inline scripts, event handlers or styles in templates: the Content
  Security Policy blocks them. Behaviour goes into the scripts in
  `static/js/` (see [Scripts](#scripts)), wired through `data-`
  attributes; sizes and colours into the style sheets.
- No emojis. Icons come from `static/vendor/lucide/` through
  `icon("name")`; a test fails for an icon that is not vendored, or one
  vendored but unused.
- Colours, spacing and type come from the tokens in `static/css/tokens.css`,
  in light and dark.

- Text that is always in view beside the controls (`field__help`,
  `option__text`, `choice__text`, `sheet__note`) is one line of at most 90
  characters, and links to the user guide lead to a page and heading that
  exist (see [Text on the pages](#text-on-the-pages)).

Also: no processing in routes or templates (it belongs in the service), and
no files fetched from outside the cluster (no CDN).

## Design

Typographic: ink on paper, rules and a grid rather than boxes and
shadows, the logo's red as the one accent. Titles in IBM Plex Sans,
condensed; labels, numbers, times and file names in IBM Plex Mono, small
capitals for labels (the `label` class). Forms are sheets of numbered
steps, jobs are records in a ledger, downloads are file listings. Keep to
these patterns, and to the tokens in `static/css/tokens.css`, rather than
adding cards, shadows or icons.

### Text on the pages

Users found the first version crowded with small text, so a page shows
controls, not explanations. Before adding a sentence, take the first of
these that fits:

1. **Nothing**, if the label, the placeholder or the control says it
   already. Better a clearer label than a note under it.
2. **The macro `help`** (`components/macros.html`): an "i" right after a
   step's title, one per step, that shows a card when pointed at, tapped
   or clicked (`js/components/help.js`). Under a chart, where no title
   stands beside it, `label="How to read this"` puts words next to it. A
   few sentences and a link to the part of the user guide that says more:

   ```jinja
   {% call help("Options", "ocr/#options") %}
   <p><strong>Highest quality</strong> sends every page through the model.</p>
   {% endcall %}
   ```

3. **One short line in view**, only where missing it costs the user
   something: a wrong result (Swiss German is detected as German), where
   their data goes, code that runs under their account. Also the few words
   that tell choices apart (an engine's `description`).

Details, numbers and background belong in the user guide (`docs/`).

### Style sheets

`static/css/` mirrors `templates/`:

| File | What it holds | Loaded by |
|---|---|---|
| `fonts.css`, `tokens.css` | The fonts; colours, spacing and type as custom properties, light and dark | `partials/head.html`, every page |
| `layout.css` | Base element styles and the frame: index, status bar, footer, the sheet of the pages without login | `partials/head.html`, every page |
| `utilities.css` | Small layout helpers (`stack`, `cluster`, `muted`) | `partials/head.html`, every page |
| `components/*.css` | One file per shared component: `buttons.css`, `fields.css`, `records.css` (jobs), `player.css` (the audio player), `prose.css` (Markdown from models), `analysis.css` (the data agents' results) and so on | `partials/head.html`, every page |
| `pages/*.css` | One file per page (`ocr.css`, `chat.css`, ...): what only that page's templates use | that page's template, in the block `styles` |

Where a style goes:

- A class that only one page's templates use goes into that page's sheet,
  `pages/<page>.css`.
- A class that two pages use, or that a shared template uses (`base.html`,
  `components/`, `jobs/`, `partials/`), goes into a sheet in `components/`.
  A test fails otherwise, since a page's own sheet is not loaded elsewhere.
- A new component gets a file of its own, linked in `partials/head.html`;
  a new page gets one too, linked from its page template:

  ```jinja
  {% block styles %}<link rel="stylesheet" href="{{ static('css/pages/my-page.css') }}">{% endblock %}
  ```

The order of the links is the cascade order: tokens, frame, utilities,
the components in their order in `head.html`, then the page's own sheet,
so a page's rule wins over a component's of the same specificity. Each
file is linked rather than imported with `@import`, so `static()` gives it
its own version and browsers cache it until it changes.

Within a file, styles follow these rules (some checked by tests):

- Class names follow BEM: a block (`record`), its elements
  (`record__title`) and modifiers (`record--failed`); state classes that
  the scripts set begin with `is-` (`is-playing`).
- Each class is styled in one section only: a section starts with
  `/* ---- Title ---- */`, and its title is unique across the files.
- Selectors stay flat: classes, no IDs. `!important` only in the base
  rules of `layout.css` that must always win (the `hidden` attribute,
  text for screen readers only, reduced motion).
- Values come from the tokens; a raw colour or size needs a reason.
- A comment above a rule says what it is for when the name does not.

### Scripts

`static/js/` is laid out like `static/css/`: plain scripts, no build step
and no modules, each a function that runs once and wires itself through
`data-` attributes and listeners on the document.

| File | What it holds | Loaded by |
|---|---|---|
| `theme.js` | Applies the kept colour theme before the page is drawn | `partials/head.html`, without `defer` |
| `core/textlab.js` | The namespace `window.TextLab` the others share: `root`, `calm`, `t` (translated texts), `fileSize`, `duration`, `onInit`, `onStart` | `base.html`, first |
| `core/notices.js` | Notices: errors of htmx requests, `TextLab.showNotice` and `showError` | `base.html` |
| `components/*.js` | One file per shared behaviour: `jobs.js` (the event stream, running times), `session.js` (time left), `language.js` (the note about machine translation), `forms.js`, `tabs.js`, `copy.js`, `player.js` (the audio player), `regions.js`, `results.js` (the data agents' charts) and so on | `base.html` |
| `pages/*.js` | One file per page (`chat.js`, `translation.js`, ...): what only that page's templates use | that page's template, in the block `scripts` |
| `core/start.js` | Runs the `onInit` functions on the page, then the `onStart` ones, and the `onInit` ones again on what htmx puts into the page | `base.html`, last |

Where a behaviour goes:

- What only one page's templates use goes into that page's script,
  `pages/<page>.js`, linked from its page template:

  ```jinja
  {% block scripts %}<script src="{{ static('js/pages/my-page.js') }}" defer></script>{% endblock %}
  ```

- What two pages use, or a shared template (`base.html`, `components/`,
  `jobs/`), goes into a script in `components/`, linked in `base.html`.
- A script that sets up new content registers with `TextLab.onInit(fn)`:
  `fn(scope)` runs on the document, and on every element htmx puts into
  the page. One-off set-up goes into `TextLab.onStart(fn)`.
- Scripts do not call each other's functions, apart from the few that
  `TextLab` names. Where one acts on another's changes, it listens to an
  event on the document: `textlab:theme` (the colour theme changed) or
  `textlab:beforeupdate` and `textlab:update` (around an update of the
  job stream; Chat follows its reply with them).

All are loaded with `defer`, so they run in the order of their links once
the page is read. Each is linked with `static()`, which gives it its own
version, so browsers cache it until it changes. A test checks that every
script is linked where it belongs.

### The audio player

The macros in `templates/components/player.html` make a player: `controls`
(an `<audio>` element that loads the job's MP3 only when played, the time,
a waveform of levels measured on the server) and `transcript` (passages,
`.turn`, and words, `.w`, with their times in `data-s` and `data-e`). Put
both inside one element with `data-player`. `js/components/player.js` marks the passage and
word being spoken, keeps the passage in view, plays from any element with
`data-seek` inside it (a time, a word, a citation in Meeting Notes' summary)
and treats the waveform as a slider. Transcription puts the player in a
tab; Meeting Notes puts the controls above its tabs, so citations in the
summary play the recording while it shows.

Transcription passes `transcript(view, edit=...)` the address of its
corrections: each passage (`passage` macro) gets an Edit button that swaps
it for a form (`editor`), and Save or Cancel swap it back
(`templates/transcription/passage.html`; Save also sends the result's
facts and Text tab out of band). The form carries a tag of the text it was
opened with, so a save from a stale tab is refused (409) instead of undoing
a correction made elsewhere. `js/components/player.js` reads the passages and words again
after such a swap, does not scroll the transcript while a passage is being
corrected, saves on Enter and cancels on Escape.

Without a recording, Meeting Notes' citations carry `data-goto`:
`js/pages/meeting-notes.js`
selects the tab of the transcript line with that `data-line` in the same
result and marks it.

### Pages beside their text

OCR's result shows a page image with the regions outlined on it: an SVG
over the image, its `viewBox` the image's size in pixels, one `<rect>` per
region (attributes, not styles, so the Content Security Policy allows
them), coloured by type through the `rt-<type>` classes and the
`--region-*` tokens. An outline and the block of its text share a
`data-region`; `js/components/regions.js` marks both while either is pointed at, and a click
on an outline brings its text into view. Pages show one at a time in a
`data-pager`, with the bar of `ocr/macros.html`. Page images and figures
are job files (`listed=False`).

The engine tool's result is built the same way: the text lines or blocks
an engine found are `<polygon>`s (engines give corners, not boxes), each
linked to its line of text; tables an engine wrote are shown sanitized,
and Markdown (OlmOCR, GLM-OCR) through the `markdown` filter.

The OCR page holds four forms in one sheet: the tool switcher shows one,
and the engine form is a switch of its own, showing the chosen engine's
settings. Historic handwriting and Hugging Face model have page modules
of their own (`pages/ocr_handwriting.py`, `pages/ocr_huggingface.py`)
with their routes and work; the OCR page draws their forms with what their
`form_context()` gives. Handwriting outlines its lines with `<rect>`s in
the full page's pixels over a page image scaled down for display. The
Hugging Face form lists the user's downloaded models
(`ocr/hf_models.html`): *Use* fills the model field (`data-fill`), and
*Delete* sends only the model's name (`hx-vals`, `hx-params`) and swaps
the list. Switches can be nested; each re-applies the switches
inside it, so the controls of hidden parts stay disabled. Two drop zones
of the same name on one page need their own `id` (the `dropzone` macro's
`id` argument).

### Charts from data

Topic Modeling draws its charts itself, in SVG, from the numbers the run
returns (`TopicOverview`): the libraries' Plotly and pyLDAvis charts load
their code from a CDN and run inline scripts, which the Content Security
Policy does not allow; they stay in the download. Each algorithm is drawn
as its own library draws it (`templates/topic_modeling/view_<algorithm>.html`
with the parts in `parts/`): LDA as pyLDAvis (a bubble map beside the
chosen topic's terms, ranked by relevance with the lambda slider, which
`js/pages/topic-modeling.js` re-ranks), BERTopic with its keyword bar charts, topic map,
document map, hierarchy, heatmap and topics over time, Top2Vec with word
clouds and sizes. `pages/topic_charts.py` works out the geometry
(`TopicsView`), so the templates only place it; a topic's title is the
name a language model gave it, if asked to, else its first keywords. Bars
are SVG `<rect>`s of the width given, as style attributes are not allowed.

The charts use emphasis, not a colour per topic: everything in grey, the
topic pointed at or chosen in the accent. Marks of one topic share a
`data-region` across the charts and lists, which `js/components/regions.js` marks together;
`:has()` fades the rest. The muted grey for reference marks (`--ink-4`)
was checked with the data-viz validator: 3:1 on the sheet and apart from
the accent with colour-vision deficiency, in both themes.

### A file chosen before the settings

Topic Modeling needs a table's columns before the run. The drop zone sits
in a wrapper that posts the file as soon as it is chosen (`hx-trigger=
"change"`, `hx-params="file,collection"`); the page reads it, keeps it in
a draft job (`JobRunner.draft`) and answers with its columns and first
rows. The form itself posts everything but the file (`hx-params="not
file"`); each run copies the collection into a job of its own, so the
same collection can run again with other settings (`uploads.copy_into`
links it into each run's inputs). Visualize Data does the same with its
table.

## Tests

`tests/` here, run with the other tests (see `docs/dev/testing.md`):
login and CSRF (`test_auth.py`), pages, headers and errors (`test_app.py`),
the job runner (`test_jobs.py`), jobs through the web with a demo job
that only the tests serve (`demo_job.py`, `test_job_pages.py`), uploads (`test_uploads.py`), the Transcription page
and Home with a faked backend (`test_transcription_page.py`), the
languages and the files of translations (`test_languages.py`), Meeting Notes
with a faked model (`test_meeting_notes_page.py`), Translation with
faked models and the real service (`test_translation_page.py`), OCR with
the pipeline and the engines faked (`test_ocr_page.py`), historic
handwriting and Hugging Face models with their workers faked
(`test_ocr_handwriting_page.py`, `test_ocr_huggingface_page.py`), Topic
Modeling with the analysis faked (`test_topic_modeling_page.py`), Chat
with the model faked (`test_chat_page.py`), Visualize Data with the agents
faked (`test_visualize_data_page.py`), Knowledge Graph with the reading
and the model faked (`test_knowledge_graph_page.py`) and the rules (`test_rules.py`,
among them that each section of the style sheets styles classes of its
own, so a page's styles cannot reach another page, and that a page's own
sheet styles only classes of that page's templates). The fake transcription backend is the `backend` fixture
in `conftest.py`. The launcher and the Open OnDemand files are tested in
`tests/test_launch.py` at the repository root.
