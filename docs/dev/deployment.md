# Deployment

Text Lab is an Open OnDemand interactive app. A session is a Slurm job that
runs `template/script.sh.erb`, which starts Ollama and the app inside an
Apptainer image. The app's interface is the web UI (since 1 December 2026), or the
Streamlit app before it, kept as a fallback (see the
[Web UI Plan](web-ui-plan.md)): `TEXT_LAB_UI` in the site configuration
chooses.

## What lives where

| Part | Where | Who changes it |
|---|---|---|
| Open OnDemand files (`manifest.yml`, `form.yml`, `submit.yml.erb`, `view.html.erb`, `icon.png`, `template/`) | Deployed by the HPC team from the repository | Needs a redeployment by the HPC team |
| Site configuration (`site.env`) | Reference copy in `deploy/site.env`; live copy on shared storage | The maintainers, at any time |
| Application code (`src/`) | A release folder on shared storage | The maintainers, at any time |
| Apptainer image (`.sif`) | Built from `deploy/container/text_lab.def`, stored on shared storage | The maintainers, at any time |
| Models (Ollama, Whisper, Hugging Face, OCR) | Model stores on shared storage | The maintainers, at any time |

The deployed launch script contains a single site-specific value: the path of
the live site configuration (`TEXT_LAB_SITE_ENV`). Everything else is read
from that file, so changing code, the image, models or settings never needs
the HPC team.

On UBELIX, the shared folder is
`/storage/research/dsl_shared/solutions/ondemand/text_lab`
(`TEXT_LAB_BASE`):

```
text_lab/
├── site.env              # live site configuration
├── current -> releases/vX.Y.Z
├── releases/             # one checkout per released version
├── container/            # images (.sif) and the model stores (models/)
└── logs/                 # session logs of versions before 3.0.0
```

## How a session starts

1. The user fills in the launch form (`form.yml`) and Open OnDemand submits
   a Slurm job (`submit.yml.erb`).
2. On the compute node, Open OnDemand copies `template/` into the session's
   job folder in the user's home directory and runs `before.sh.erb` (port,
   session password `TOKEN`, and `text_lab_ui`, the interface the
   configuration names) and then `script.sh.erb`.
3. The launch script loads the configuration with `config.sh`: `dev.env`
   if one is next to it (sandbox apps only), then the site configuration.
   It checks that the release, the image and the model stores it names
   exist.
4. It resolves `current` to the release folder once, so the session keeps
   the version it started with even if `current` changes meanwhile.
5. It creates the private job workspace, with a trap that deletes it when
   the job ends, and picks random ports for Ollama and Grobid.
6. It starts the image with the model stores and the workspace bound, runs
   `ollama serve` and, once Ollama answers, the launcher
   (`python -m textlab.ui.launch`) from the release folder. The launcher
   starts the interface `TEXT_LAB_UI` names: the web UI (`textlab.ui.web`,
   served by uvicorn; `site.env` names it) or the Streamlit app
   (`textlab/ui/streamlit/Home.py`, the launcher's default when nothing is
   set). Releases from before the
   launcher start Streamlit directly.
7. `after.sh` waits for the app's port; the session card then shows
   **Connect** (`view.html.erb`). Both interfaces require the session
   password. For the web UI the button posts it to the app's login, so the
   user does not copy it; for Streamlit the card shows it to copy into the
   app's login form (`ui/streamlit/auth.py`). Only the session's owner sees
   the card.

The top of `output.log` in the job folder lists the site configuration,
source tree, image, workspace and ports the session used.

## What needs whom

| You want to | You change | HPC team needed? |
|---|---|---|
| Release new application code | A new release folder, then `current` | No |
| Roll back to an earlier version | `current` | No |
| Use a new image | Build it, copy it to `container/`, set `TL_CONTAINER` in `site.env` | No |
| Add or update a model | The model store (see [Model stores](#model-stores)) | No |
| Change a setting (paths, endpoints, approved models) | `site.env` | No |
| Switch between Streamlit and the web UI | `TEXT_LAB_UI` in `site.env` | No |
| Change the launch form (GPU types, partitions, QoS, time limits) | `form.yml`, `submit.yml.erb` | Yes |
| Change how a session starts (binds, ports, Ollama options) | `template/` | Yes |
| Move the site configuration | `TEXT_LAB_SITE_ENV` in `template/config.sh` | Yes |

Changes the HPC team deploys should be rare; prefer a setting in
`site.env` that the launch script reads.

## The site configuration

`deploy/site.env` is a shell file sourced by the launch script. It sets:

- **Locations** used by the launch script: the base folder on shared storage,
  the release to serve (`TEXT_LAB_SRC`), the image (`TL_CONTAINER`), the
  model stores, extra paths to bind into the image, the portal host name,
  and optionally where the job workspace goes (`TEXT_LAB_WORKDIR_BASE`).
- **App settings**, exported into the container and read by
  `textlab.common.config`: the Hugging Face token file, the Swiss German
  Whisper models, the Grobid image, the GPUStack endpoint and the Ollama
  models used for OCR enrichment and surveys.

Every assignment has the form `NAME="${NAME:-default}"`, so a value set
earlier (by `template/dev.env`) wins. `tests/test_site_config.py` checks
this, and that every setting the app reads is exported by the file.

### Changing a setting

1. Edit `deploy/site.env` in your working tree.
2. Test it in a sandbox app (see below), which uses the repository copy.
3. Commit the change.
4. Copy the file to its live location, `$TEXT_LAB_BASE/site.env`. New
   sessions use it; running sessions are not affected.

### Adding a setting

1. Add a `SettingSpec` and a field to `textlab.common.config`.
2. Export it in `deploy/site.env` with a comment saying what it is for.
3. Read it in the code with `get_settings()`, or `get_settings().require()`
   where the feature cannot work without it.

### Deploying on another cluster

1. Build the image from `deploy/container/text_lab.def` (or copy it) and
   get a Grobid image if the Knowledge Graph is wanted.
2. Create the shared folder with `container/`, `releases/` and the model
   stores, and fill the stores (see [Model stores](#model-stores)).
3. Copy `deploy/site.env`, change the locations and settings, and put it
   where the deployed launch script expects it (or change
   `TEXT_LAB_SITE_ENV` in `template/config.sh` before handing the app to
   the HPC team).
4. Adjust `form.yml` (cluster name, partitions, QoS and GPU types) for the
   cluster. If `$TMPDIR` is not set per job, or is too small, set
   `TEXT_LAB_WORKDIR_BASE`.
5. Make a release (see [Releases](#releases)) and ask the HPC team to
   deploy the Open OnDemand files.

## Running your working tree in a sandbox app

`template/dev.env` (gitignored) overrides values before the site
configuration is read. Copy `template/dev.env.example` to `template/dev.env`
in your sandbox checkout and set what you want to test:

| To test | Set in `dev.env` | Leave unset |
|---|---|---|
| Your code with the live configuration | `TEXT_LAB_SRC` (your `src/`) | `TEXT_LAB_SITE_ENV` |
| Your code and a changed `site.env` | `TEXT_LAB_SRC`, `TEXT_LAB_SITE_ENV` (the repository's `deploy/site.env`) | |
| A new image with the released code | `TL_CONTAINER` | `TEXT_LAB_SRC` |
| A new image with your code | `TEXT_LAB_SRC`, `TL_CONTAINER` | |
| The web UI | `TEXT_LAB_UI=web` | |
| Exactly what production runs (before a release goes live) | Nothing: remove `dev.env` | Everything |

Open OnDemand copies `template/` into the session's job folder, and
`config.sh` loads `dev.env` from there. Check the top of `output.log` to
confirm which source tree, configuration and image the session used.

The sandbox runs whatever is checked out in the working tree, so stay on the
branch you are testing.

## Model stores

Models are not part of the image: they live in stores on shared storage,
bound into the image at start (`HOST_*_DIR` in `site.env`). Some features
read files from outside `TEXT_LAB_BASE`, also set in `site.env`.

| Store | Holds | Used by | Where the code names the models |
|---|---|---|---|
| `models/ollama` | Ollama models | Chat, Visualize Data, Meeting Notes, Translation (LLM), OCR enrichments and GLM-OCR, surveys, Knowledge Graph (local) | `common/models.json`; `TEXTLAB_VISION_MODEL`, `TEXTLAB_APPROVED_SURVEY_MODELS`, `TEXTLAB_GLM_OCR_MODEL` in `site.env` |
| `models/whisper` | Whisper checkpoints (`large-v3-turbo.pt`, ...) | Transcription, Meeting Notes | `transcription/whisper_models.py` |
| `models/whisperx`, `models/torch` | WhisperX and PyTorch caches | Transcription | WhisperX defaults |
| `models/huggingface` | Hugging Face cache: alignment models, diarization, translation models, olmOCR, Topic Modeling embeddings, handwriting models (Qwen3-VL and dh-unibe adapters) | Transcription, Translation, OCR (olmOCR), Topic Modeling, Historic Handwriting | `transcription/service.py`, `translation/engine.py`, `topic_modeling/models.py`; `handwriting_models` in `common/models.json` |
| `models/easyocr` | EasyOCR detection and recognition models | OCR (EasyOCR) | `ocr/engines/easy_ocr.py` |
| `models/paddleocr`, `models/paddlex` | PaddleOCR and PaddleX models, including PaddleOCR-VL | OCR (automatic pipeline, PaddleOCR) | `ocr/` |
| `TEXT_LAB_CUSTOM_WHISPER_DIR` | Swiss German Whisper models | Transcription (Swiss German) | `transcription/whisper_models.py` |
| `~/.cache/textlab/hf_ocr_models` (each user's home; `TEXT_LAB_HF_OCR_DIR`) | The Hugging Face models a user chooses in the Hugging Face OCR models tool; not a shared store, nothing to fill | Hugging Face OCR models | named by the user; `hf_ocr/store.py` |
| `TEXT_LAB_HF_TOKEN_FILE` | Hugging Face token for the gated diarization model `pyannote/speaker-diarization-community-1`; its account must have accepted the model's conditions | Transcription (speakers) | `site.env`; the model in `transcription/service.py` |

### Who can write

The launch script binds the stores read-write, so a library downloads a
missing model into its store, but only for a user who may write there; for
everyone else the download fails and the feature reports an error. Normal
users can only read the stores. On UBELIX (checked in October 2026):

- `ollama` and `whisper` are writable by the maintainers' group
  (`rs_dsl_shared`);
- the other stores are writable only by the user who created them.

The stores' default ACLs give new files no permissions for other users, so
a model a maintainer downloads is unreadable for everyone else until its
permissions are opened (step 3 below).

### Adding or updating a model

1. Add the model to the code or configuration that offers it (for Ollama,
   `common/models.json` or a setting in `site.env`; for Historic
   Handwriting, `handwriting_models` in `common/models.json`).
2. As a user who can write to the store, download it:
    - Ollama: start a Text Lab session and choose the model in Chat, which
      pulls it; or run `ollama pull <model>` inside the image with
      `OLLAMA_MODELS` pointing to the store.
    - Hugging Face, Whisper, EasyOCR, PaddleOCR: use the feature once in a
      session with the model selected; the library downloads it into the
      bound store.
3. Make the new files readable by everyone, for example
   `chmod -R a+rX "$TEXT_LAB_BASE/container/models/<store>"`.
4. Release the code change as usual.

A fresh installation fills its stores the same way, one feature at a time.
A single command that downloads everything the code names is planned (see
`cli.py`); until it exists, the table above is the list to work through.

## Logs

Each session writes the app's log and `ollama.log` next to Open OnDemand's
`output.log`, in the session's job folder in the user's home directory. The
app's log is `streamlit.log` for the Streamlit app and `textlab.log` for
the web UI; the launcher names it (`textlab.ui.launch`). Users
find the folder through the **Session ID** link on their session card and
send the logs with a problem report (see the user guide,
[Reporting a Problem](../launch.md#reporting-a-problem)).

## Releases

The site configuration serves `$TEXT_LAB_BASE/current/src`. `current` is a
symbolic link to a release folder, a checkout of a tagged version, so that a
release or a rollback is a change of the link. Sessions resolve the path at
start, so running sessions keep the version they started with.

### Making a release

1. Set the new version in `pyproject.toml` (`version = "X.Y.Z"`) in the
   last pull request of the release.
2. Merge the changes into `main` and check that CI passes. Merging
   publishes the documentation site, including the user guide.
3. Run the tests on a compute node (`scripts/test_on_node.sbatch`).
4. Tag the commit (`vX.Y.Z`) and create a GitHub release with notes.
5. Check out the tag into a new release folder, readable by everyone:

    ```bash
    cd "$TEXT_LAB_BASE/releases"
    git clone --depth 1 --branch vX.Y.Z \
        https://github.com/dsl-unibe-ch/text_lab.git vX.Y.Z
    chmod -R a+rX,go-w vX.Y.Z
    ```

6. If `deploy/site.env` changed, copy it to `$TEXT_LAB_BASE/site.env`.
7. Try the release in a sandbox app with `TEXT_LAB_SRC` set to the new
   folder's `src/`.
8. Switch new sessions to it:

    ```bash
    ln -sfn releases/vX.Y.Z "$TEXT_LAB_BASE/current"
    ```

9. If the Open OnDemand files changed, ask the HPC team to deploy them from
   the tag.

### Rolling back

Point `current` back at the previous release folder
(`ln -sfn releases/vX.Y.W "$TEXT_LAB_BASE/current"`). New sessions use it
at once; running sessions keep their version. Keep at least the previous
release folder until the new one has run without problems. If the release
also changed `site.env`, restore the previous copy too.

If a release needed the HPC team (changed Open OnDemand files), rolling it
back needs them as well: they redeploy the files of the previous tag.

### A new image

1. Change `deploy/container/text_lab.def` (dependencies) or
   `deploy/container/locks/` (package versions) and build the image on a
   compute node from inside `deploy/container/` (see its README).
2. Copy it to `$TEXT_LAB_BASE/container/` under a new name (keep the old
   image: running sessions use it).
3. Run the tests with the new image (`TL_CONTAINER` in
   `scripts/test_on_node.sbatch`) and try it in a sandbox app (`TL_CONTAINER`
   in `dev.env`).
4. Set `TL_CONTAINER` in `site.env`, commit, and copy `site.env` to its live
   location. Rolling back means restoring the previous value.

## The launcher and the Connect button

The first release with the launcher (`textlab/ui/launch.py`) needs one
redeployment of the Open OnDemand files, for the web UI. Afterwards the
switch between the interfaces is `TEXT_LAB_UI` in `site.env`, without the
HPC team. The redeployment changes:

| File | Change |
|---|---|
| `template/config.sh` (new) | Loads `dev.env` and the site configuration, for both scripts below; it now holds `TEXT_LAB_SITE_ENV` |
| `template/script.sh.erb` | Starts the launcher instead of Streamlit, unless the release has none |
| `template/before.sh.erb` | Sets `text_lab_ui`, the interface the configuration names |
| `submit.yml.erb` | Passes `text_lab_ui` to the session card (`conn_params`) |
| `view.html.erb` | For the web UI, *Connect* posts the password to the app's login; for Streamlit, the card is as before |
| `form.yml`, `submit.yml.erb` | *Email on start* under the job time: Open OnDemand's `bc_email_on_started`, a Slurm mail when the session starts. Under the advanced options, the partition `teaching` (the only one that allows `job_teaching`) and an optional *Custom QoS* that replaces the listed QoS, for QoS the list lacks such as investors' `job_gpu_<group>`; it applies only while the advanced options are ticked, as Open OnDemand keeps hidden fields' values. Neither depends on the interface |

With `TEXT_LAB_UI` unset or `streamlit`, users see no difference: the same
Streamlit app with the same options, the same card, the same
`streamlit.log`. The order:

1. Release the version with the launcher and switch `current` to it, as
   usual. The deployed launch script still starts Streamlit directly, which
   that release still has.
2. Rehearse in a sandbox app without `dev.env`, then with
   `TEXT_LAB_UI=web` in `dev.env`.
3. Ask the HPC team to deploy the Open OnDemand files from the release's
   tag. The redeployed launch script falls back to starting Streamlit
   directly for releases without the launcher, so rolling `current` back
   to one keeps working.
4. Start a session on the production app and check that `output.log` names
   the interface (`Interface: streamlit`) and that Streamlit works as
   before.

For the HPC team: the session stays protected by its password, as they
require. What changes is who types it: for the web UI the dashboard posts
it, from the card only the session's owner can see. The app also refuses
requests that the proxy marks as another user's (`X-Forwarded-User`).

## First release of this layout (3.0.0)

Versions before 3.0.0 have the path of their code
(`$TEXT_LAB_BASE/src_main280526/src`) in the deployed launch script and
read no site configuration. Version 3.0.0 is the first to read `site.env`
and serve `current`, so the switch needs the HPC team once:

1. Prepare the shared folder without touching the running deployment: the
   release folder `releases/v3.0.0`, `current` pointing to it, and
   `site.env`. The old launch script reads none of them.
2. Rehearse in a sandbox app without `dev.env`: it then runs exactly what
   production will run.
3. Ask the HPC team to deploy the Open OnDemand files from tag `v3.0.0`.
   Merge to `main` close to that date, since merging publishes the new user
   guide.
4. Start a session on the production app and check `output.log` and each
   feature.
5. To roll back, the HPC team redeploys the files of `v2.2.1`, which still
   serve `src_main280526`; keep that folder until 3.0.0 has run without
   problems for a while.
6. Afterwards, remove `src_main280526` and the old versions' session logs
   (`logs/`). `ollama_tmp/` and `run_olmocr.sh` in the shared folder are
   used by no version in the repository; check with their owners before
   removing them.
