# Transcription

Transcribes recordings with WhisperX: speech to text with word-level
timestamps, optional voice activity detection (VAD), and speaker
identification (diarization). Swiss German has its own models. Used by the
Transcription and Meeting Notes pages of the web UI.

## Pipeline

One pipeline serves every caller (`service.transcribe_files`):

1. **Decode** each recording with ffmpeg to 16 kHz mono samples
   (`audio.load_audio`). Files that cannot be decoded are skipped and
   reported.
2. **Detect the language** with Whisper "tiny" if none was chosen
   (`audio.detect_language`); English if detection gives no answer.
3. **Transcribe** with WhisperX. With VAD, only the speech Silero finds is
   transcribed, and segment times are shifted back to the recording's
   timeline.
4. **Align** words to the audio. Swiss German is aligned as German; the
   alignment model is loaded once per language.
5. **Diarize** with pyannote's `speaker-diarization-community-1` pipeline
   when `TEXT_LAB_HF_TOKEN_FILE` points at a Hugging Face token; otherwise
   this step is skipped with a note. The model is gated: the token's
   account must have accepted its conditions on Hugging Face.

The Whisper and diarization models are loaded once per run, so a ZIP batch
does not reload them for every file.

Interfaces never run the pipeline in their own process. They call
`service.run_transcription`, which starts `worker.py` through
`textlab.common.jobs`; when the worker exits, all GPU memory is released for
the next feature (for example Ollama in Meeting Notes).

The worker runs in the image's `transcription_backend` environment
(WhisperX 3.8, pyannote-audio 4, numpy 2), not in the app's `text_lab_main`,
which must stay on numpy 1 for Translation. `TRANSCRIPTION_BACKEND_PYTHON`
or the `backend_python` argument points it at another interpreter.
Everything the worker imports must be installed in that environment:
WhisperX, torch, numpy, silero_vad, soundfile and ollama (through
`common.gpu_manager`).

## Public API

`service.__all__` lists what interfaces use; the web UI imports nothing
else (its rules test checks this). Names marked *service* below are also
exported there when they live in another module.

| Name | Module | Purpose |
|---|---|---|
| `run_transcription(files, options, on_progress=, cancel=, backend_python=)` | `service` | Run the pipeline in a worker process |
| `transcribe_files(...)` | `service` | The pipeline itself, in the calling process (needs the transcription environment) |
| `staged_uploads(uploads)`, `staged_zip(archive)` | `service` | Write uploads to the workspace for the worker; removed afterwards |
| `TranscriptionOptions`, `AudioFile`, `Transcript`, `TranscriptionResult` | `models` | Inputs and outputs; convert to and from JSON |
| `default_model(language)`, `alignment_language(language)`, `converted_model_missing(...)` | `whisper_models` | Model choice per language |
| `transcript_files(transcript, base_name)`, `batch_zip(...)`, `load_transcript_items(...)` | `formats` | Text exports (segment, word and ELAN tables, SRT, VTT, text) and readers |
| `transcript_docx(transcript, title)` | `word` | The Word export: passages joined into paragraphs by speaker and minute (`paragraphs`), with speakers and times; needs python-docx (main environment) |
| `convert_audio_to_wav_bytes(...)`, `detect_language_from_bytes(...)` | `audio` | Decoding and language detection of a recording held in memory |
| `LANGUAGES`, `language_name(code)`, `writes_spaces(code)` | `service` | The languages to choose from, their names, whether words are separated by spaces |
| `zip_recordings(archive)` | `service` | The recordings a ZIP holds, from its table of contents, to check an upload before queueing it |
| `save_transcript_files(transcript, folder, name, words=)`, `save_zip(files, target, stored=)` | `service` | The exports written to disk (each file written beside its place and moved there, so a download never reads half a file; `words=False` leaves out the word table of a transcript without word times), and packed from disk (`stored` names entries kept uncompressed, such as a WAV) |
| `refresh_zip(archive, files)` | `service` | Packs a ZIP again if one of its files is newer than it, copying its other entries (the WAV) as they are; for exports written again after a correction |
| `turns(transcript)`, `turns_from_table(text)` (*service*) | `formats` | The passages (`Turn`, with `TimedWord`s and numbered speakers) an audio player shows, from a transcript or from a word or segment table |
| `edit_turn(turn, text, spaced=, timed=)`, `transcript_from_turns(turns, name)` (*service*) | `editing` | A passage the user corrected, its words timed again from the old ones; and a transcript rebuilt from passages, one segment per passage, to write the exports again (see below) |
| `prepare_playback(source, folder, name, wav=)` | `service` | Decodes a recording once, writes an MP3 every browser plays (`audio.write_mp3`) and an optional WAV, and measures its waveform (`audio.waveform_levels`); returns a `Playback` |

A minimal use:

```python
from textlab.features.transcription.models import TranscriptionOptions
from textlab.features.transcription.service import (
    run_transcription,
    staged_uploads,
)

options = TranscriptionOptions(model="large-v3-turbo", language="de")
with staged_uploads([("talk.mp3", audio_bytes)]) as files:
    result = run_transcription(files, options, on_progress=print)
transcript = result.transcripts[0]
```

### Corrections

A user can correct a passage in the web UI's player. `edit_turn` compares
the new words with the old ones (`difflib`, ignoring case and
punctuation): a word that stays keeps its own time; new words share the
time of the words they replace, or of the pause they fill, by their
length; where there is no pause (a word added at the end of a passage),
they share the time of the word beside them. Nothing is aligned again, so
no model or GPU is needed, and the times of changed words are estimates.
Languages without spaces are compared character by character, as WhisperX
aligns them. An emptied passage keeps its place but is left out of the
exports.

`transcript_from_turns` is the inverse of `turns`: its segment, word and
ELAN tables and its text are the same as those of the original transcript
(the tests check this on a transcript with an unaligned number and an
unaligned segment). Its subtitles have one cue per passage, so a segment
in which two people speak becomes two cues.

The browser player (the web UI's `templates/transcription/result.html`
with `static/js/components/player.js`) and the progress shown on a job's card belong to
the user interface, not to this package.

## Files written

| What | Where | Removed |
|---|---|---|
| Uploaded recordings, extracted ZIP members | `transcription/upload-*`, `transcription/batch-*` in the job workspace | When the run ends |
| Worker request, progress and result | `transcription/job-*` in the job workspace | When the run ends |
| ffmpeg's temporary copy of hard-to-pipe formats | `$TMPDIR` (inside the workspace) | Immediately after decoding |
| The web UI's MP3 for the player, exports and their ZIP (written again after a correction) | The job's `outputs/` under `web-jobs/` in the workspace | When the user removes the job, or the session ends |

Nothing is written outside the workspace; results are returned to the page,
which offers them as downloads.

## Configuration

| Setting | Used for |
|---|---|
| `TEXT_LAB_HF_TOKEN_FILE` | Hugging Face token for diarization; optional |
| `TEXT_LAB_CUSTOM_WHISPER_DIR` | Folder with `swhisper-large-1.1` and `flurin-swiss-german-turbo-ct2`; needed only for Swiss German |

The standard Whisper, alignment and diarization models come from the model
stores the launch script mounts (`HF_HOME`, `/opt/whisper`, `/opt/torch`).
The diarization model is downloaded into the shared Hugging Face store on
first use, once for all users. (pyannote 3, before November 2026, cached
`speaker-diarization-3.1` in each user's `~/.cache/torch/pyannote`.)

## Tests

In `tests/`:

- `test_formats.py`: exact output of every export, and the readers.
- `test_editing.py`: corrected passages and their word times (replaced,
  added, removed words, unaligned numbers, languages without spaces), and
  the exports rebuilt from passages.
- `test_playback.py`: the recording prepared for the browser, the exports
  and ZIPs written to disk and packed again after a correction, the
  languages.
- `test_service.py`: the pipeline with WhisperX, torch and ffmpeg faked:
  language handling, model loading, diarization, VAD offsets, skipped
  files, progress and cancellation, and the worker's interpreter.
- `test_staging.py`: uploads and ZIP batches in the workspace.
- `test_models_and_settings.py`: JSON round trips and model choice.
- `test_integration.py` (`container`, `slow`): the real pipeline in a
  worker on generated audio, with and without diarization; skipped when
  the model store is not mounted, the diarization test also when no token
  is configured.

## Batch use (planned)

`cli.py` is a placeholder for a `textlab transcribe` command for Slurm batch
jobs. It will call `transcribe_files` directly, since a batch job already
runs in its own process; it must run with the transcription environment's
interpreter.
