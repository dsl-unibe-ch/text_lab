# Transcription

Transcription turns recordings into text with **WhisperX**: every word gets
its time in the recording, and the speakers are told apart. The page has
three uses, chosen at the top of the form:

- **One recording**: transcribe it, then listen to it beside its
  transcript and correct what the model misheard.
- **A ZIP of recordings**: transcribe many recordings with the same
  settings, and download all transcripts at once.
- **Review a transcript**: listen to a recording beside a transcript Text
  Lab made earlier, for example to check and correct names and difficult
  passages.

Transcriptions run in the background, one at a time, so they never compete
for the GPU. You can leave the page, use other tools, and come back: the
results stay until you remove them or the session ends. The status bar at
the top shows how many jobs are running.

## Formats

Recordings: WAV, MP3, FLAC, M4A, OGG, OPUS and WEBM. For a video, save its
sound as an audio file first.

A batch is a ZIP file of recordings. Folders inside it are fine; other
files in it are ignored.

## One recording

1. Choose **One recording** and drop the file on the form, or click to
   choose it.
2. Choose the **language**, or leave **Detect from the recording**. Text
   Lab then listens to the first 30 seconds and picks the language itself.
   It hears Swiss German as German: for Swiss German, choose it yourself.
3. Set the **options** if you need them (see below), and press
   **Transcribe**.

The recording is uploaded first; a bar shows how far. The job then appears
under **Your transcriptions** with its progress. When it is done, its
result opens in the same place.

### The result

- **Listen and read**: the recording with its waveform and the transcript
  beside it. The passage being spoken is marked, and so is the word.
  Click a passage's time or any word to play from there, or click the
  waveform. With the keyboard, the waveform moves 5 seconds with the arrow
  keys and 30 seconds with Page Up and Page Down; Space plays and pauses.
  **Words** shows each word with its time, to check the timing.
- **Text**: the transcript as plain text, with the speakers.
- **Models**: the models the transcript was made with, to cite them.

### Correcting the transcript

When the model misheard something, correct it while you listen:

1. Point at a passage (on a touch screen it always shows) and press
   **Edit** under its time. The passage becomes a text box; the recording
   keeps playing, and the passage's time plays it again from its start.
2. Change the text and press **Save** or Enter. **Cancel** or Esc leaves
   it as it was.

Every download is written again at once with your correction, so the
files you download afterwards hold it. A corrected passage is marked
**Corrected**, and the result counts how many you corrected.

- **Word times.** Nothing is transcribed again. A word you leave as it
  was keeps its time, also when you only change its capitals or
  punctuation. A word you change or add gets a time worked out from the
  words around it: close, but not measured. `_words.csv` shows them.
- **Removing a passage.** Empty the text box and save, for example for
  words the model heard in silence. The passage stays in the player,
  marked **Removed**, and leaves the downloads; to bring it back, edit it
  and write its text again.
- **Subtitles.** After a correction, the subtitles have one cue per
  passage, as the player shows them: where two people speak in one cue,
  it becomes two.
- **Keep your corrections.** They last as long as the job: download the
  files before you remove it or the session ends. To go on later, use
  **Review a transcript** with the recording and your corrected
  `_words.csv`.
- **Two browser tabs.** A passage changed in one tab cannot be saved from
  the other until you reload it, so neither undoes the other.

### Downloads

| File | What it is |
|---|---|
| `_text.txt` | The plain text, one line per passage |
| `_transcript.docx` | A Word document to read, edit and quote from, with the speakers and times |
| `.srt`, `.vtt` | Subtitles, for video editors, VLC or YouTube |
| `_transcription.csv` | The passages with their times and speakers |
| `_words.csv` | Every word with its time and speaker |
| `_ELAN_compatible.tsv` | The passages, for import into ELAN |
| `_outputs.zip` | All of the above, and the recording as a WAV file for ELAN |

In the **Word document**, what one speaker says in a row is joined into
paragraphs. Above each stand the speaker, when it changes, and the time in
the recording; a long speech gets a new paragraph with its time about every
minute. To use real names, replace `Speaker 1` and so on with Word's
**Find and Replace**. To change the look of all speakers or of the whole
text at once, change the styles *Transcript Speaker*, *Transcript Time* and
*Transcript Text*.

The tables are tab-separated, also those named `.csv`. Times are given
to the millisecond and are the same in every file (the Word document gives
whole seconds). After a correction, every file holds it.

Now and then the transcription cannot time a word, most often a number.
Such a word keeps its place in the text, usually with the speaker
`UNKNOWN`; in `_words.csv` its time is `00:00:00.000`. In the Word
document it counts as part of the sentence around it if the same person
speaks before and after it.

## A ZIP of recordings

Choose **A ZIP of recordings**, drop the ZIP file, and choose the language
and options as for one recording: they apply to every recording. With
**Detect from the recording**, the language is detected for each recording
on its own.

The result lists the recordings with their language, length and number of
speakers, and recordings that could not be read. Its ZIP holds a folder per
recording with the same files as for one recording (without the WAV).

## Review a transcript

Choose **Review a transcript**, and give the recording and its transcript:
the `_words.csv` file of a Text Lab transcription marks each word as it is
spoken; `_transcription.csv` or the ELAN table mark the passages. Nothing
is transcribed again, and the review does not wait for transcriptions that
are running.

You can correct the transcript as for one recording. The review offers
the same downloads, named after the recording and written from the
transcript you gave (without the WAV copy, and without `_words.csv` when
you gave a table of passages, which has no word times). Your files on the
cluster are not changed.

Instead of uploading the files, you can give their paths on the cluster
under **Use files on the cluster instead**, such as
`/storage/research/...`. They are read where they are, not copied.

## Options

**Model.** The model follows from the language: Whisper `large-v3-turbo`
for most languages. Under **Use another model** you can name another
Whisper model, or the folder of one.

**Swiss German.** Text Lab has two models for Swiss German:

- **Swiss German** uses `swhisper-large-1.1`, fine-tuned for Swiss German
  dialects, with a word error rate of about 18 %.
- **Swiss German (Flurin Turbo)** uses
  [Flurin17/whisper-large-v3-turbo-swiss-german](https://huggingface.co/Flurin17/whisper-large-v3-turbo-swiss-german).

**Skip silence first.** Voice activity detection finds the speech, and only
that is transcribed. This helps with long pauses and background noise.
Speech is joined across pauses up to the length you set (0.25 seconds by
default).

**Speakers.** Each passage is marked with who speaks (Speaker 1, Speaker 2,
...), with pyannote's *speaker-diarization-community-1* model. If you know
how many people speak, give the least and the most number: it makes the
result more reliable. For an interview with two people, give 2 and 2.

## Your data

- Everything runs on the University's computing cluster, UBELIX. Your
  recordings are never sent to outside services, and the models do not
  learn from them.
- Uploads and results are kept in your session's private folder on the
  compute node, which only your account can open. Uploads are deleted when
  their job ends; results when you remove them or the session ends.
- The player plays a copy of the recording that Text Lab makes in the same
  private folder; it is deleted with its job.
- Corrections are written into the job's files in the same folder, and are
  deleted with them.
