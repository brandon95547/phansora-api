# src/phansora/shared/utils/ffmpeg.py

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Sequence

# A ceiling on any one ffmpeg run, so a hung ffmpeg (a stalled disk, an input it loops on)
# ends with an error instead of holding its thread and its job forever. Generous on
# purpose: a full audiobook is many hours of audio, and encoding it with loudnorm runs at
# a few hundred times real time, minutes rather than seconds. An hour is far past any
# real render and still finite.
FFMPEG_TIMEOUT_S = 3600


def require_ffmpeg_if_needed(required: bool) -> None:
    if not required:
        return
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg not found. Install it system-wide "
            "(macOS: brew install ffmpeg | Ubuntu/Pop!_OS: sudo apt install ffmpeg)."
        )


def concat_audio_files_ffmpeg(files: Sequence[Path], final_path: Path) -> None:
    """
    Concatenate audio using ffmpeg concat demuxer.
    Works best when all chunk files share the same codec/settings.
    """
    final_path.parent.mkdir(parents=True, exist_ok=True)
    list_file = final_path.parent / f".concat_{final_path.stem}.txt"

    with list_file.open("w", encoding="utf-8") as f:
        for audio in files:
            f.write(f"file '{audio.resolve()}'\n")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(final_path),
    ]

    try:
        subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S)
    finally:
        list_file.unlink(missing_ok=True)


def transcode_audio_ffmpeg(src_path: Path, dst_path: Path) -> None:
    """Transcode a single audio file to target format inferred by extension."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ext = dst_path.suffix.lower()
    if ext == ".mp3":
        codec_args = ["-codec:a", "libmp3lame", "-q:a", "2"]
    elif ext == ".wav":
        codec_args = ["-codec:a", "pcm_s16le"]
    else:
        raise ValueError(f"Unsupported target extension for transcode: {ext}")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        *codec_args,
        str(dst_path),
    ]
    subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S)


def change_tempo_wav(path: Path, speed: float) -> None:
    """Speed a WAV up or down in place without changing its pitch (ffmpeg ``atempo``).

    ``speed`` is the playback rate: 1.5 is half again as fast, 0.75 is slower. atempo
    takes 0.5-2.0 in one pass, which is the range the voice settings allow.
    """
    if not 0.5 <= speed <= 2.0:
        raise ValueError(f"speed must be between 0.5 and 2.0, got {speed}")
    tmp = path.with_name(f"{path.stem}.tempo{path.suffix}")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-filter:a", f"atempo={speed:.3f}", "-codec:a", "pcm_s16le", str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


# EBU R128 loudness target applied to ALL synthesized TTS/voice output, so every clip
# sits at the same professional loudness regardless of the source voice. -16 LUFS is
# the podcast/audiobook spoken-word standard (clear and present on phones/laptops).
LOUDNESS_I = -16.0    # integrated loudness, LUFS
LOUDNESS_TP = -1.0    # true-peak ceiling, dBTP
LOUDNESS_LRA = 11.0   # target loudness range, LU


def loudnorm_audio(
    src_path: Path,
    dst_path: Path,
    *,
    i: float = LOUDNESS_I,
    tp: float = LOUDNESS_TP,
    lra: float = LOUDNESS_LRA,
    sample_rate: int = 24000,
) -> None:
    """Loudness-normalize ``src`` to an EBU R128 target (single-pass ``loudnorm``) and
    encode to ``dst`` (format inferred by extension). Forcing ``-ar`` keeps loudnorm from
    resampling to 192 kHz. Used as the final pass on every rendered TTS file."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    ext = dst_path.suffix.lower()
    if ext == ".mp3":
        codec_args = ["-codec:a", "libmp3lame", "-q:a", "2"]
    elif ext == ".wav":
        codec_args = ["-codec:a", "pcm_s16le"]
    else:
        raise ValueError(f"Unsupported target extension for loudnorm: {ext}")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-af",
        f"loudnorm=I={i}:TP={tp}:LRA={lra}",
        "-ar",
        str(sample_rate),
        *codec_args,
        str(dst_path),
    ]
    subprocess.run(cmd, check=True, timeout=FFMPEG_TIMEOUT_S)
