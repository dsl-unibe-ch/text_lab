"""Transcribing recordings with WhisperX: the transcription feature's API.

There is one pipeline for every recording, whether it comes from the
Transcribe page, a ZIP batch or the Meeting Notes Generator:

1. decode the audio with ffmpeg,
2. detect the language if none was chosen,
3. transcribe with WhisperX, optionally only the speech found by voice
   activity detection,
4. align the words to the audio,
5. identify speakers, when a Hugging Face token is configured.

Interfaces call :func:`run_transcription`, which runs the pipeline in a
worker process (see :mod:`textlab.common.jobs`) so all GPU memory is
released afterwards. The worker runs in the image's transcription
environment (WhisperX 3.8, pyannote-audio 4), not in the app's own.
:func:`transcribe_files` is the pipeline itself; the worker calls it, and
so can a batch job that already runs in that environment.

Uploaded recordings are first written to the job workspace with
:func:`staged_uploads` or :func:`staged_zip`, which remove them again.

For interfaces, this module also gathers what they need around a run:
the languages and their models, the exports (:func:`save_transcript_files`,
:func:`save_zip`, :func:`refresh_zip`), the passages for an audio player
(:func:`turns`, :func:`turns_from_table`), their correction
(:func:`edit_turn`, :func:`transcript_from_turns`) and the recording
prepared for the browser (:func:`prepare_playback`). Interfaces import only
the names in :data:`__all__`.
"""

from __future__ import annotations

import contextlib
import gc
import os
import shutil
import tempfile
import threading
import zipfile
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

import numpy as np

from textlab.common import container
from textlab.common.config import MissingSettingError, get_settings
from textlab.common.jobs import run_worker
from textlab.common.language_mappings import (
    TRANSCRIBE_LANGUAGE_CODE_TO_NAME,
    TRANSCRIBE_LANGUAGE_MAPPING,
)
from textlab.common.progress import (
    Progress,
    ProgressCallback,
    check_cancelled,
    no_progress,
)
from textlab.common.storage import get_workspace
from textlab.common.upload_safety import safe_upload_name
from textlab.features.transcription import audio, formats, word
from textlab.features.transcription.audio import AudioDecodeError
from textlab.features.transcription.editing import (
    edit_turn,
    transcript_from_turns,
)
from textlab.features.transcription.formats import (
    base_name,
    format_duration,
    turns,
    turns_from_table,
)
from textlab.features.transcription.models import (
    AudioFile,
    Playback,
    SkippedFile,
    TimedWord,
    Transcript,
    TranscriptionOptions,
    TranscriptionResult,
    Turn,
)
from textlab.features.transcription.whisper_models import (
    DEFAULT_MODEL,
    alignment_language,
    converted_model_missing,
    default_model,
    model_label,
)

__all__ = [
    # Data classes
    "AudioFile",
    "Playback",
    "SkippedFile",
    "TimedWord",
    "Transcript",
    "TranscriptionOptions",
    "TranscriptionResult",
    "Turn",
    # Errors
    "AudioDecodeError",
    "MissingSettingError",
    # Inputs
    "AUDIO_EXTENSIONS",
    "TABLE_EXTENSIONS",
    "staged_uploads",
    "staged_zip",
    "zip_recordings",
    # Languages and models
    "DEFAULT_MODEL",
    "DIARIZATION_MODEL",
    "LANGUAGES",
    "converted_model_missing",
    "default_model",
    "language_name",
    "model_label",
    "writes_spaces",
    # Running
    "run_transcription",
    # Results
    "base_name",
    "format_duration",
    "prepare_playback",
    "refresh_zip",
    "save_transcript_files",
    "save_zip",
    "turns",
    "turns_from_table",
    # Corrections
    "edit_turn",
    "transcript_from_turns",
]

#: Audio formats accepted in uploads and ZIP batches.
AUDIO_EXTENSIONS = (
    ".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm", ".oga", ".opus",
)  # fmt: skip

#: Transcript tables the review of a transcript reads.
TABLE_EXTENSIONS = (".csv", ".tsv")

#: The languages to choose from, by name, with their Text Lab codes.
LANGUAGES: dict[str, str] = dict(TRANSCRIBE_LANGUAGE_MAPPING)

#: Languages written without spaces between words; WhisperX's words are
#: their characters.
UNSPACED_LANGUAGES = frozenset({"zh", "ja", "th", "lo", "km", "my", "bo"})

#: Module run by :func:`run_transcription`.
WORKER_MODULE = "textlab.features.transcription.worker"

#: Workspace area for staged recordings and worker jobs.
WORKSPACE_AREA = "transcription"

#: Language assumed when detection gives no answer.
FALLBACK_LANGUAGE = "en"

#: Alignment model for a language WhisperX has none for by default.
EXTRA_ALIGN_MODELS = {"uk": "Yehor/w2v-xls-r-uk"}

#: pyannote pipeline that identifies the speakers. Gated on Hugging Face:
#: the account of the configured token must have accepted its conditions.
#: Named here, not left to WhisperX's default, so an upgrade cannot swap it.
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"

NO_TOKEN_NOTE = "HuggingFace token not found - skipping diarization."

#: Bytes copied at a time when a ZIP archive is packed again.
COPY_CHUNK = 1024 * 1024


# ---------------------------------------------------------------------------
# Running the pipeline
# ---------------------------------------------------------------------------


def run_transcription(
    files: Sequence[AudioFile],
    options: TranscriptionOptions,
    *,
    on_progress: ProgressCallback = no_progress,
    cancel: threading.Event | None = None,
    backend_python: str | None = None,
) -> TranscriptionResult:
    """Transcribe recordings in a worker process.

    Args:
        files: The recordings, already on disk (see :func:`staged_uploads`).
        options: How to transcribe them.
        on_progress: Receives progress updates.
        cancel: Stops the worker when set.
        backend_python: The worker's interpreter; by default the one of the
            image's transcription environment, or
            ``TRANSCRIPTION_BACKEND_PYTHON``.

    Returns:
        The transcripts, the files that could not be decoded, and notes.

    Raises:
        textlab.common.jobs.WorkerError: If the pipeline fails.
        textlab.common.progress.CancelledError: If ``cancel`` was set.
    """
    request = {
        "files": [{"path": str(f.path), "name": f.name} for f in files],
        "options": options.to_dict(),
    }
    python = backend_python or container.env_python(
        container.TRANSCRIPTION_ENV, "TRANSCRIPTION_BACKEND_PYTHON"
    )
    on_progress(Progress("Starting transcription worker..."))
    result = run_worker(
        WORKER_MODULE,
        request,
        area=WORKSPACE_AREA,
        on_progress=on_progress,
        cancel=cancel,
        python=python,
    )
    return TranscriptionResult.from_dict(result)


def transcribe_files(
    files: Sequence[AudioFile],
    options: TranscriptionOptions,
    *,
    on_progress: ProgressCallback = no_progress,
    cancel: threading.Event | None = None,
) -> TranscriptionResult:
    """Run the WhisperX pipeline on recordings in this process.

    Models are loaded once for all files: the Whisper model and the
    diarization model up front, the alignment model when the language
    changes. Use :func:`run_transcription` from an interactive app.

    Args:
        files: The recordings.
        options: How to transcribe them.
        on_progress: Receives progress updates.
        cancel: Checked between files and steps.

    Returns:
        The transcripts, the files that could not be decoded, and notes.

    Raises:
        textlab.common.progress.CancelledError: If ``cancel`` was set.
    """
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    import torch
    import whisperx
    from whisperx import alignment
    from whisperx.diarize import DiarizationPipeline

    alignment.DEFAULT_ALIGN_MODELS_HF.update(EXTRA_ALIGN_MODELS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "float32"
    result = TranscriptionResult()
    total = len(files)

    on_progress(
        Progress(
            f"Loading WhisperX model ({model_label(options.model)})...", 0.0
        )
    )
    model = whisperx.load_model(
        options.model, device=device, compute_type=compute_type
    )
    diarizer = None
    if options.diarize:
        token = _read_hf_token()
        if token:
            on_progress(Progress("Loading diarization model...", 0.0))
            diarizer = DiarizationPipeline(
                model_name=DIARIZATION_MODEL, token=token, device=device
            )
        else:
            result.notes.append(NO_TOKEN_NOTE)
    aligner = _Aligner(whisperx, device)

    try:
        for index, audio_file in enumerate(files):
            check_cancelled(cancel)
            prefix = (
                f"({index + 1}/{total}) {audio_file.name}: "
                if total > 1
                else ""
            )

            def step(
                message: str, index: int = index, prefix: str = prefix
            ) -> None:
                on_progress(Progress(prefix + message, index / total))

            step("Decoding and converting audio...")
            try:
                samples = audio.load_audio(audio_file.path)
            except audio.AudioDecodeError:
                result.skipped.append(
                    SkippedFile(audio_file.name, "could not decode audio")
                )
                continue

            language = options.language
            if language is None:
                step("Detecting language...")
                detected, _ = audio.detect_language(samples)
                language = detected or FALLBACK_LANGUAGE
            align_language = alignment_language(language)

            step("Transcribing audio...")
            check_cancelled(cancel)
            segments = _transcribe(
                model, samples, align_language, options, result
            )

            step("Aligning word-level timestamps...")
            check_cancelled(cancel)
            aligned = aligner.align(segments, align_language, samples)

            has_speakers = False
            if diarizer is not None:
                step("Running speaker diarization...")
                check_cancelled(cancel)
                turns = diarizer(
                    samples,
                    min_speakers=options.min_speakers,
                    max_speakers=options.max_speakers,
                )
                aligned = whisperx.assign_word_speakers(turns, aligned)
                has_speakers = True

            result.transcripts.append(
                Transcript(
                    name=audio_file.name,
                    language=align_language,
                    duration_seconds=len(samples) / float(audio.SAMPLE_RATE),
                    segments=_plain(aligned["segments"]),
                    has_speakers=has_speakers,
                )
            )
    finally:
        del model, diarizer
        aligner.release()
        _empty_gpu_cache(torch)

    on_progress(Progress("Transcription complete.", 1.0))
    return result


def _transcribe(
    model: Any,
    samples: Any,
    language: str,
    options: TranscriptionOptions,
    result: TranscriptionResult,
) -> list[dict[str, Any]]:
    """Transcribe a recording, or only its speech when VAD is enabled."""
    if options.vad_max_pause is None:
        output = model.transcribe(
            samples, batch_size=options.batch_size, language=language
        )
        return output["segments"]

    segments = []
    for index, speech in enumerate(
        audio.vad_segments(samples, options.vad_max_pause)
    ):
        start, end = int(speech["start"]), int(speech["end"])
        piece = samples[start:end]
        if piece.size == 0:
            result.notes.append(
                f"Skipped empty VAD segment {index} ({start}:{end})."
            )
            continue
        output = model.transcribe(
            piece, batch_size=options.batch_size, language=language
        )
        offset = start / audio.SAMPLE_RATE
        for segment in output.get("segments", []):
            segment["start"] += offset
            segment["end"] += offset
            segments.append(segment)
    return segments


class _Aligner:
    """Aligns words to audio, keeping one alignment model in memory.

    WhisperX has one alignment model per language; it is swapped only when
    the language changes, so a batch in one language loads it once.
    """

    def __init__(self, whisperx: Any, device: str):
        self._whisperx = whisperx
        self._device = device
        self._language: str | None = None
        self._model: Any = None
        self._metadata: Any = None

    def align(
        self, segments: list[dict[str, Any]], language: str, samples: Any
    ) -> dict[str, Any]:
        """Return the segments with word-level timestamps."""
        if language != self._language:
            self.release()
            self._model, self._metadata = self._whisperx.load_align_model(
                language_code=language, device=self._device
            )
            self._language = language
        return self._whisperx.align(
            segments,
            self._model,
            self._metadata,
            samples,
            self._device,
            return_char_alignments=False,
        )

    def release(self) -> None:
        """Drop the loaded alignment model."""
        self._model = self._metadata = self._language = None
        gc.collect()


def _read_hf_token() -> str | None:
    """Return the Hugging Face token from the configured file, if any."""
    token_file = get_settings().hf_token_file
    if token_file is None or not token_file.is_file():
        return None
    try:
        token = token_file.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return token or None


def _empty_gpu_cache(torch: Any) -> None:
    """Release memory held by PyTorch's GPU allocator."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _plain(value: Any) -> Any:
    """Convert NumPy numbers in nested lists and dicts to Python numbers."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Languages
# ---------------------------------------------------------------------------


def language_name(code: str | None) -> str:
    """Return a language's name for people.

    Args:
        code: A Text Lab language code, or a code Whisper detected.

    Returns:
        The name, such as ``"German"``; the code itself for languages that
        are not in :data:`LANGUAGES`; ``""`` for ``None``.
    """
    if not code:
        return ""
    return TRANSCRIBE_LANGUAGE_CODE_TO_NAME.get(code, code)


def writes_spaces(code: str | None) -> bool:
    """Return whether a language puts spaces between its words.

    Args:
        code: The language a transcript was aligned as (e.g. ``"de"``).

    Returns:
        False for Chinese, Japanese, Thai and other languages written
        without spaces, whose words are joined directly.
    """
    return code not in UNSPACED_LANGUAGES


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


def save_transcript_files(
    transcript: Transcript,
    folder: Path,
    name: str | None = None,
    *,
    words: bool = True,
) -> dict[str, Path]:
    """Write every export of a transcript into a folder.

    Each file is written beside its place and then moved there, so a
    download that reads it while it is written again (after a correction)
    gets the old file or the new one, never part of one.

    Args:
        transcript: The transcript.
        folder: Where to write the files.
        name: Stem of the file names; by default the recording's name
            without its extension.
        words: Whether to write the word table. A transcript read from a
            segment table has no word times, so its word table would be
            empty.

    Returns:
        The files by name, in download order: the plain text, the Word
        document, the subtitles, the segment and word tables and the ELAN
        table.
    """
    stem = name or base_name(transcript.name)
    contents = {
        file_name: text.encode("utf-8")
        for file_name, text in formats.transcript_files(
            transcript, stem
        ).items()
    }
    contents[f"{stem}_transcript.docx"] = word.transcript_docx(
        transcript, stem
    )
    if not words:
        del contents[f"{stem}_words.csv"]
    order = [
        f"{stem}_text.txt",
        f"{stem}_transcript.docx",
        f"{stem}.srt",
        f"{stem}.vtt",
        f"{stem}_transcription.csv",
        f"{stem}_words.csv",
        f"{stem}_ELAN_compatible.tsv",
    ]
    saved = {}
    for file_name in [key for key in order if key in contents] + [
        key for key in contents if key not in order
    ]:
        path = folder / file_name
        _replace_file(path, contents[file_name])
        saved[file_name] = path
    return saved


def save_zip(
    files: Mapping[str, Path], target: Path, *, stored: Collection[str] = ()
) -> Path:
    """Pack files into a compressed ZIP archive on disk.

    Files are read from disk one at a time, so large recordings never sit
    in memory whole.

    Args:
        files: Paths inside the archive mapped to the files on disk.
        target: The archive to write.
        stored: Paths inside the archive to store without compressing
            them, such as a WAV recording: it barely compresses, and
            :func:`refresh_zip` copies a stored file without packing it
            again.

    Returns:
        ``target``.
    """
    with zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        for name, path in files.items():
            archive.write(
                path,
                name,
                compress_type=zipfile.ZIP_STORED if name in stored else None,
            )
    return target


def refresh_zip(archive: Path, files: Mapping[str, Path]) -> Path:
    """Bring a ZIP archive up to date with files that changed since.

    When the user corrects a transcript, its exports are written again
    (:func:`save_transcript_files`) but the archive that packs them is
    not, since it may hold a long recording. This packs it again when it
    is asked for, and only if one of the files is newer than the
    archive. Its other entries, such as the recording, are copied from the
    old archive as they are.

    The new archive is written beside the old one and then moved over it,
    so a download of the old one is not cut short.

    Args:
        archive: The ZIP archive. If it does not exist, it is written
            with ``files`` only.
        files: Paths inside the archive mapped to the files on disk that
            replace them.

    Returns:
        ``archive``.
    """
    if archive.exists():
        packed = archive.stat().st_mtime_ns
        # A file changed in the same tick as the archive counts as newer,
        # on file systems with coarse times.
        if all(path.stat().st_mtime_ns < packed for path in files.values()):
            return archive
    handle, name = tempfile.mkstemp(
        prefix=f".{archive.name}.", suffix=".part", dir=archive.parent
    )
    os.close(handle)
    partial = Path(name)
    try:
        with zipfile.ZipFile(
            partial, "w", compression=zipfile.ZIP_DEFLATED
        ) as packing:
            for entry, path in files.items():
                packing.write(path, entry)
            if archive.exists():
                with zipfile.ZipFile(archive) as old:
                    for info in old.infolist():
                        if info.filename not in files:
                            _copy_entry(old, info, packing)
        os.replace(partial, archive)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return archive


def _copy_entry(
    source: zipfile.ZipFile, info: zipfile.ZipInfo, target: zipfile.ZipFile
) -> None:
    """Copy an entry between archives, compressed as it was, in pieces."""
    copy = zipfile.ZipInfo(info.filename, info.date_time)
    copy.compress_type = info.compress_type
    copy.external_attr = info.external_attr
    # The size decides whether the entry needs ZIP64 fields.
    copy.file_size = info.file_size
    with source.open(info) as reading, target.open(copy, "w") as writing:
        shutil.copyfileobj(reading, writing, COPY_CHUNK)


def _replace_file(path: Path, data: bytes) -> None:
    """Write a file beside its place, then move it there in one step."""
    handle, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".part", dir=path.parent
    )
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def prepare_playback(
    source: Path,
    folder: Path,
    name: str,
    *,
    wav: bool = False,
    cancel: threading.Event | None = None,
) -> Playback:
    """Prepare a recording for an audio player in the browser.

    The recording is decoded once, written as an MP3 that every browser
    plays (:func:`audio.write_mp3`) and measured for a waveform. Runs in
    the app's own environment: it needs ffmpeg, not WhisperX.

    Args:
        source: The recording, in any format ffmpeg reads.
        folder: Where to write the MP3 (and the WAV).
        name: Stem of the files' names.
        wav: Also write a 16 kHz WAV copy, for ELAN.
        cancel: Checked between the steps.

    Returns:
        The MP3, the recording's length, its waveform and the WAV copy.

    Raises:
        AudioDecodeError: If the recording cannot be decoded or encoded.
        textlab.common.progress.CancelledError: If ``cancel`` was set.
    """
    samples = audio.load_audio(source)
    check_cancelled(cancel)
    mp3 = folder / f"{name}.mp3"
    audio.write_mp3(samples, mp3)
    wav_path = None
    if wav:
        check_cancelled(cancel)
        wav_path = folder / f"{name}.wav"
        audio.write_wav(samples, wav_path)
    return Playback(
        path=mp3,
        duration_seconds=len(samples) / float(audio.SAMPLE_RATE),
        levels=audio.waveform_levels(samples),
        wav=wav_path,
    )


# ---------------------------------------------------------------------------
# Staging uploads in the workspace
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def staged_uploads(
    uploads: Iterable[tuple[str, bytes]],
) -> Iterator[list[AudioFile]]:
    """Write uploaded recordings to the workspace for the worker.

    Args:
        uploads: ``(file name, content)`` pairs as received from the
            browser.

    Yields:
        The staged recordings. They are deleted when the block ends.
    """
    with get_workspace().temp_dir(WORKSPACE_AREA, prefix="upload-") as folder:
        used: set[str] = set()
        files = []
        for name, content in uploads:
            path = _unique_path(folder, safe_upload_name(name, "audio"), used)
            path.write_bytes(content)
            files.append(AudioFile(path, name))
        yield files


@contextlib.contextmanager
def staged_zip(archive: BinaryIO | Path) -> Iterator[list[AudioFile]]:
    """Extract the recordings in a ZIP archive to the workspace.

    Only files with an :data:`AUDIO_EXTENSIONS` extension are extracted;
    folders inside the archive are flattened and macOS metadata files
    (``._*``) are ignored. Files with the same name get a numbered suffix.

    Args:
        archive: The ZIP file, as a path or a binary file object.

    Yields:
        The recordings, named after their file names in the archive. They
        are deleted when the block ends.
    """
    with get_workspace().temp_dir(WORKSPACE_AREA, prefix="batch-") as folder:
        used: set[str] = set()
        files = []
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = PurePosixPath(info.filename.replace("\\", "/")).name
                if info.is_dir() or name.startswith("._"):
                    continue
                if not name.lower().endswith(AUDIO_EXTENSIONS):
                    continue
                path = _unique_path(
                    folder, safe_upload_name(name, "audio"), used
                )
                with zf.open(info) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target, length=1024 * 1024)
                files.append(AudioFile(path, path.name))
        yield files


def zip_recordings(archive: Path) -> list[str]:
    """Return the names of the recordings a ZIP archive holds.

    Reads only the archive's table of contents, so it is quick; use it to
    check an upload before queueing it. :func:`staged_zip` extracts the
    same files.

    Args:
        archive: The ZIP file.

    Returns:
        The recordings' file names, without folders, in archive order.

    Raises:
        ValueError: If the file is not a ZIP archive.
    """
    try:
        with zipfile.ZipFile(archive) as zf:
            infos = zf.infolist()
    except zipfile.BadZipFile as error:
        raise ValueError(f"{archive.name} is not a ZIP file.") from error
    names = []
    for info in infos:
        name = PurePosixPath(info.filename.replace("\\", "/")).name
        if info.is_dir() or name.startswith("._"):
            continue
        if name.lower().endswith(AUDIO_EXTENSIONS):
            names.append(name)
    return names


def _unique_path(folder: Path, name: str, used: set[str]) -> Path:
    """Return ``folder / name``, numbered if the name is already taken."""
    stem, suffix = os.path.splitext(name)
    candidate, counter = name, 1
    while candidate.casefold() in used:
        counter += 1
        candidate = f"{stem}_{counter}{suffix}"
    used.add(candidate.casefold())
    return folder / candidate
